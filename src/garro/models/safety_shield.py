"""Deterministic Gray-Box Safety Shield (<1ms Capacity, Blackhole & Flap Guardrail)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from garro.config import SafetyShieldConfig


@dataclass(frozen=True)
class ShieldDecision:
    """Immutable audit record of the post-shield safe multi-path split allocation."""

    weights: np.ndarray
    intervened: bool
    reason: str
    projected_mlu: float


class GrayBoxSafetyShield:
    """Enforces hard capacity bounds, dead-link pruning, and route-flap hysteresis."""

    def __init__(self, cfg: SafetyShieldConfig) -> None:
        self.cfg = cfg

    def enforce(
        self,
        proposed_weights: np.ndarray,
        path_edge_indices: list[list[int]],
        link_load_mbps: np.ndarray,
        link_capacity_mbps: np.ndarray,
        link_up_mask: np.ndarray,
        demand_mbps: float,
        prev_weights: np.ndarray | None = None,
        steps_since_last_change: int = 999,
    ) -> ShieldDecision:
        """Project proposed split weights onto safe, non-flapping feasible simplex."""
        k_total = len(proposed_weights)
        n_cand = min(len(path_edge_indices), k_total)
        w = np.zeros(k_total, dtype=np.float32)
        if n_cand == 0:
            w[0] = 1.0
            return ShieldDecision(w, False, "no_candidates", 0.0)

        w[:n_cand] = np.maximum(proposed_weights[:n_cand], 0.0)
        intervened = False
        reasons: list[str] = []

        # 1. Dead-link / blackhole pruning (OFPGT_FF Fast-Failover)
        alive_mask = np.zeros(k_total, dtype=bool)
        for k in range(n_cand):
            e_list = path_edge_indices[k]
            alive_mask[k] = bool(e_list) and all(bool(link_up_mask[e]) for e in e_list)

        if np.any(alive_mask):
            had_dead_weight = bool(np.any((~alive_mask) & (w > 1e-5)))
            if had_dead_weight:
                w = np.where(alive_mask, w, 0.0)
                intervened = True
                reasons.append("pruned_down_link")
            if float(w.sum()) <= 1e-7:
                w = alive_mask.astype(np.float32)
                intervened = True
                reasons.append("emergency_failover")
        else:
            w[0] = 1.0
            return ShieldDecision(w, True, "all_paths_cut", 1.5)

        w /= max(float(w.sum()), 1e-9)

        # 2. Hard link-capacity guardrail: cap paths exceeding max_safe_utilization
        safe_cap = np.maximum(link_capacity_mbps, 1.0)
        base_util = link_load_mbps / safe_cap
        path_base_mlu = np.ones(k_total, dtype=np.float32) * 2.0
        path_headroom_mbps = np.zeros(k_total, dtype=np.float32)

        for k in range(n_cand):
            if not alive_mask[k]:
                continue
            e_list = path_edge_indices[k]
            p_utils = [float(base_util[e]) for e in e_list]
            path_base_mlu[k] = max(p_utils) if p_utils else 0.0
            rem = [
                max(0.0, float(self.cfg.max_safe_utilization * safe_cap[e] - link_load_mbps[e]))
                for e in e_list
            ]
            path_headroom_mbps[k] = min(rem) if rem else 0.0

        overloaded_used = (
            alive_mask
            & (w > 1e-4)
            & ((path_base_mlu > self.cfg.max_safe_utilization) | (w * demand_mbps > path_headroom_mbps + 1e-3))
        )
        underloaded = alive_mask & (path_headroom_mbps > 1e-3)

        if np.any(overloaded_used) and np.any(underloaded):
            capped_w = np.zeros(k_total, dtype=np.float32)
            for k in range(n_cand):
                if not alive_mask[k]:
                    continue
                max_w_k = float(path_headroom_mbps[k] / max(demand_mbps, 1.0))
                capped_w[k] = min(float(w[k]), max_w_k)

            deficit = 1.0 - float(capped_w.sum())
            if deficit > 1e-5:
                spare = np.maximum(path_headroom_mbps - capped_w * max(demand_mbps, 1.0), 0.0)
                spare = np.where(alive_mask, spare, 0.0)
                if float(spare.sum()) > 1e-5:
                    capped_w += deficit * (spare / float(spare.sum()))
                else:
                    # Distribute inversely proportional to current bottleneck utilization
                    inv_u = np.where(alive_mask, 1.0 / np.maximum(path_base_mlu, 0.05), 0.0)
                    capped_w += deficit * (inv_u / max(float(inv_u.sum()), 1e-9))

            capped_w /= max(float(capped_w.sum()), 1e-9)
            if not np.allclose(capped_w, w, atol=1e-3):
                w = capped_w
                intervened = True
                reasons.append("capacity_cap_projection")

        # 3. Route-flap hold-down & hysteresis damping when previous split is alive
        if prev_weights is not None and len(prev_weights) == k_total:
            prev_alive = not np.any((~alive_mask) & (prev_weights > 1e-4))
            prev_proj_mlu = self._projected_mlu(
                prev_weights, path_edge_indices, link_load_mbps, safe_cap, demand_mbps, n_cand
            )
            new_proj_mlu = self._projected_mlu(
                w, path_edge_indices, link_load_mbps, safe_cap, demand_mbps, n_cand
            )
            prev_safe = prev_alive and (prev_proj_mlu <= self.cfg.max_safe_utilization)

            if prev_alive and not np.allclose(w, prev_weights, atol=1e-3):
                gain = prev_proj_mlu - new_proj_mlu
                if prev_safe and steps_since_last_change < self.cfg.min_hold_ticks:
                    w = prev_weights.astype(np.float32).copy()
                    intervened = True
                    reasons.append("min_hold_flap_damping")
                elif gain < self.cfg.flap_hysteresis_gain:
                    # Do not churn an alive allocation unless the new split delivers a
                    # meaningful congestion reduction (>= flap_hysteresis_gain).
                    w = prev_weights.astype(np.float32).copy()
                    intervened = True
                    reasons.append("hysteresis_flap_damping")

        final_mlu = self._projected_mlu(
            w, path_edge_indices, link_load_mbps, safe_cap, demand_mbps, n_cand
        )
        reason_str = "+".join(reasons) if reasons else "nominal"
        return ShieldDecision(
            weights=w.astype(np.float32),
            intervened=intervened,
            reason=reason_str,
            projected_mlu=float(final_mlu),
        )

    @staticmethod
    def _projected_mlu(
        weights: np.ndarray,
        path_edge_indices: list[list[int]],
        link_load_mbps: np.ndarray,
        safe_cap: np.ndarray,
        demand_mbps: float,
        n_cand: int,
    ) -> float:
        proj = link_load_mbps.copy()
        for k in range(n_cand):
            wk = float(weights[k])
            if wk <= 1e-6:
                continue
            for e in path_edge_indices[k]:
                proj[e] += wk * demand_mbps
        used_edges = {
            e for k in range(n_cand) if weights[k] > 1e-6 for e in path_edge_indices[k]
        }
        if not used_edges:
            return 0.0
        return max(float(proj[e] / safe_cap[e]) for e in used_edges)
