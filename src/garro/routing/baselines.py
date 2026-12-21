"""Industry and 2026 Research Baselines for SDN & Data Center Traffic Engineering.

Implements 5 standardized policies matching GARRO's select_weights(twin) protocol:
1. OSPFStaticPolicy        — Shortest propagation-delay path (with link-cut reconvergence).
2. HardwareECMPPolicy      — Equal-cost multi-path hashing across minimum-hop paths.
3. HederaGreedyPolicy      — Instantaneous greedy min-observed-utilization single-path steering
                             (Al-Fares et al., NSDI; exposes route flapping under telemetry lag).
4. SSDOBalancedSplitPolicy — Solver-free Balanced Binary Search split-ratio optimizer
                             (Mao et al., USENIX NSDI 2026, arXiv:2504.04027v3).
5. LPMinMLUOraclePolicy    — Omniscient Linear Programming Min-MLU Oracle solved via HiGHS
                             on ground-truth (unstaled) link loads & capacities.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.optimize import linprog

from garro.twin.env import StatefulRoutingTwin


class RoutingPolicy(Protocol):
    """Protocol implemented by GARRO v2 and all benchmark routing baselines."""

    name: str

    def select_weights(self, twin: StatefulRoutingTwin) -> np.ndarray:
        """Return a simplex split-weight vector of shape (K,) for twin's active demand."""


class OSPFStaticPolicy:
    """Traditional shortest base-delay single-path routing (BGP/OSPF baseline)."""

    name = "OSPF"

    def select_weights(self, twin: StatefulRoutingTwin) -> np.ndarray:
        w = np.zeros(twin.K, dtype=np.float32)
        valid = twin.current_valid_action_mask()
        alive_indices = np.where(valid)[0]
        pick = int(alive_indices[0]) if len(alive_indices) > 0 else 0
        w[pick] = 1.0
        return w


class HardwareECMPPolicy:
    """Hardware Equal-Cost Multi-Path splitting across minimum-hop surviving paths."""

    name = "ECMP"

    def select_weights(self, twin: StatefulRoutingTwin) -> np.ndarray:
        pair = (twin.current_src, twin.current_dst)
        base_w = twin.ecmp_weights_map.get(pair, np.ones(twin.K, dtype=np.float32))
        valid = twin.current_valid_action_mask()
        w = np.where(valid, base_w, 0.0).astype(np.float32)
        if float(w.sum()) <= 1e-7:
            alive = np.where(valid)[0]
            if len(alive) > 0:
                w[alive] = 1.0 / len(alive)
            else:
                w[0] = 1.0
        else:
            w /= float(w.sum())
        return w


class HederaGreedyPolicy:
    """Greedy congestion-aware single-path placement using observed controller telemetry.

    Under realistic telemetry lag (telemetry_lag_ticks >= 2), shifting 100% of an
    elephant demand onto the lowest-observed-utilization path causes severe route
    oscillation (herd behavior).
    """

    name = "Hedera"

    def select_weights(self, twin: StatefulRoutingTwin) -> np.ndarray:
        pair = (twin.current_src, twin.current_dst)
        paths_e = twin.path_edge_indices.get(pair, [])
        valid = twin.current_valid_action_mask()
        w = np.zeros(twin.K, dtype=np.float32)

        best_k = 0
        best_bottleneck = float("inf")
        for k_idx, e_list in enumerate(paths_e[: twin.K]):
            if not valid[k_idx] or not e_list:
                continue
            b_util = max(float(twin.observed_utilization[e]) for e in e_list)
            if b_util < best_bottleneck:
                best_bottleneck = b_util
                best_k = k_idx

        w[best_k] = 1.0
        return w


class SSDOBalancedSplitPolicy:
    """Solver-free Sequential SD Balanced Binary Search Split Optimizer (USENIX NSDI '26).

    Finds the minimum achievable bottleneck link utilization U* across the K candidate
    paths using observed telemetry, then balances split ratios across paths proportionally
    to remaining capacity headroom below U*.
    """

    name = "SSDO-NSDI26"

    def select_weights(self, twin: StatefulRoutingTwin) -> np.ndarray:
        pair = (twin.current_src, twin.current_dst)
        paths_e = twin.path_edge_indices.get(pair, [])
        valid = twin.current_valid_action_mask()
        w = np.zeros(twin.K, dtype=np.float32)
        n_cand = min(len(paths_e), twin.K)
        if n_cand == 0:
            w[0] = 1.0
            return w

        cap = np.maximum(twin.effective_capacity_mbps, 1.0)
        obs_load = twin.observed_utilization * cap
        # Remove previous active allocation for this pair so we re-solve cleanly
        prev_w = twin.active_splits.get(pair, twin.ecmp_weights_map[pair])
        demand = max(float(twin.current_demand_mbps), 1.0)
        bg_load = obs_load.copy()
        for k in range(n_cand):
            for e in paths_e[k]:
                bg_load[e] = max(0.0, bg_load[e] - float(prev_w[k]) * demand)

        alive_k = [k for k in range(n_cand) if valid[k] and paths_e[k]]
        if not alive_k:
            w[0] = 1.0
            return w

        # Binary search for minimum target MLU U_target that can carry `demand`
        low_u = max(
            float(bg_load[e] / cap[e]) for k in alive_k for e in paths_e[k]
        )
        high_u = low_u + (demand / max(min(float(cap[e]) for k in alive_k for e in paths_e[k]), 1.0)) + 0.05

        for _ in range(18):
            mid_u = 0.5 * (low_u + high_u)
            admissible = 0.0
            for k in alive_k:
                cap_k = min(max(0.0, mid_u * float(cap[e]) - float(bg_load[e])) for e in paths_e[k])
                admissible += cap_k
            if admissible >= demand:
                high_u = mid_u
            else:
                low_u = mid_u

        headrooms = np.zeros(twin.K, dtype=np.float32)
        for k in alive_k:
            headrooms[k] = min(
                max(0.0, (high_u + 0.01) * float(cap[e]) - float(bg_load[e]))
                for e in paths_e[k]
            )

        if float(headrooms.sum()) <= 1e-6:
            for k in alive_k:
                w[k] = 1.0 / len(alive_k)
        else:
            w = headrooms / float(headrooms.sum())
        return w.astype(np.float32)


class LPMinMLUOraclePolicy:
    """Omniscient Linear Programming Min-MLU + Delay-Regularized Oracle (HiGHS solver).

    Accesses ground-truth (zero-lag) link loads & capacities to compute the exact
    LP-optimal split vector for the active commodity:
        minimize   U + 1e-3 * sum_k (delay_k * w_k)
        subject to bg_load_e + demand * sum_{k: e in p_k} w_k <= U * cap_e  for all up edges e
                   sum_k w_k = 1,  w_k >= 0
    """

    name = "LP-Oracle"

    def select_weights(self, twin: StatefulRoutingTwin) -> np.ndarray:
        pair = (twin.current_src, twin.current_dst)
        paths_e = twin.path_edge_indices.get(pair, [])
        valid = twin.current_valid_action_mask()
        w = np.zeros(twin.K, dtype=np.float32)
        n_cand = min(len(paths_e), twin.K)
        alive_k = [k for k in range(n_cand) if valid[k] and paths_e[k]]
        if not alive_k:
            w[0] = 1.0
            return w
        if len(alive_k) == 1:
            w[alive_k[0]] = 1.0
            return w

        cap = np.maximum(twin.effective_capacity_mbps, 1.0)
        prev_w = twin.active_splits.get(pair, twin.ecmp_weights_map[pair])
        demand = max(float(twin.current_demand_mbps), 1.0)

        bg_load = twin.true_link_load_mbps.copy()
        for k in range(n_cand):
            for e in paths_e[k]:
                bg_load[e] = max(0.0, bg_load[e] - float(prev_w[k]) * demand)

        # Decision variables x = [w_{alive_0}, ..., w_{alive_{m-1}}, U]
        m = len(alive_k)
        c = np.zeros(m + 1, dtype=np.float64)
        c[-1] = 1.0
        for idx, k in enumerate(alive_k):
            p_del = sum(float(twin.effective_delay_ms[e]) for e in paths_e[k])
            c[idx] = 1e-4 * (p_del / 100.0)

        touched_edges = sorted({e for k in alive_k for e in paths_e[k]})
        A_ub = np.zeros((len(touched_edges), m + 1), dtype=np.float64)
        b_ub = np.zeros(len(touched_edges), dtype=np.float64)

        for row, e in enumerate(touched_edges):
            ce = float(cap[e])
            for col, k in enumerate(alive_k):
                if e in paths_e[k]:
                    A_ub[row, col] = demand / ce
            A_ub[row, -1] = -1.0
            b_ub[row] = -float(bg_load[e]) / ce

        A_eq = np.zeros((1, m + 1), dtype=np.float64)
        A_eq[0, :m] = 1.0
        b_eq = np.array([1.0], dtype=np.float64)
        bounds = [(0.0, 1.0) for _ in range(m)] + [(0.0, None)]

        res = linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        if res.success and res.x is not None:
            for col, k in enumerate(alive_k):
                w[k] = float(max(0.0, res.x[col]))
            if float(w.sum()) > 1e-7:
                w /= float(w.sum())
                return w.astype(np.float32)

        for k in alive_k:
            w[k] = 1.0 / len(alive_k)
        return w.astype(np.float32)
