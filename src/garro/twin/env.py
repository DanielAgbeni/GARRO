"""Stateful Multi-Flow & Split-Weight Digital Twin Environment for GARRO v2.

Upgrades v1's stateless single-flow M/M/1/K twin with:
1. Persistent multi-step split-weight allocations and queue carry-over.
2. Two-Tier Hybrid SDN forwarding (Tier-1 Hardware ECMP + Fast-Failover for mice;
   Tier-2 Split-Weight / Ingress TE for heavy elephant & critical SLA commodities).
3. Configurable control-plane telemetry lag & sensor noise (exposing greedy route-flapping).
4. Subsea cable cut & partial brownout fault injection + IXPN peering vs transit cost KPIs.
5. Rolling demand burst-volatility features (MATE, arXiv:2611.01831v1).
"""

from __future__ import annotations

from collections import deque
from itertools import islice
from typing import Any

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces

from garro.config import GarroConfig, SLAPreference
from garro.topologies import FaultScenario, build_topology, get_fault_scenarios
from garro.twin.queueing import compute_mm1k_link_metrics
from garro.twin.workloads import WorkloadGenerator, WorkloadSnapshot

_TOPOLOGY_PATH_CACHE: dict[
    tuple[str, int, int, int],
    tuple[
        dict[tuple[int, int], list[list[int]]],
        dict[tuple[int, int], list[list[int]]],
        dict[tuple[int, int], np.ndarray],
    ],
] = {}


class StatefulRoutingTwin(gym.Env[np.ndarray, int | np.ndarray]):
    """Production-realistic stateful SDN traffic engineering digital twin."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: GarroConfig | None = None,
        graph: nx.Graph | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or GarroConfig()
        self.preference: SLAPreference = self.cfg.preference.normalized()
        self.G_base = (
            graph.copy()
            if graph is not None
            else build_topology(
                self.cfg.twin.topology,
                leaf_spine_k=self.cfg.twin.leaf_spine_k,
            )
        )
        self.G = self.G_base.copy()

        self.nodes = sorted(self.G.nodes())
        self.num_nodes = len(self.nodes)
        self.node_to_idx = {nid: i for i, nid in enumerate(self.nodes)}

        self.edges_list: list[tuple[int, int]] = [
            (min(u, v), max(u, v)) for u, v in self.G.edges()
        ]
        self.num_edges = len(self.edges_list)
        self.edge_to_idx: dict[tuple[int, int], int] = {}
        for idx, (u, v) in enumerate(self.edges_list):
            self.edge_to_idx[(u, v)] = idx
            self.edge_to_idx[(v, u)] = idx

        self.K = self.cfg.twin.k_paths
        self.base_capacity_mbps = np.array(
            [float(self.G.edges[u, v]["base_bandwidth"]) for u, v in self.edges_list],
            dtype=np.float32,
        )
        self.base_delay_ms = np.array(
            [float(self.G.edges[u, v]["base_delay"]) for u, v in self.edges_list],
            dtype=np.float32,
        )
        self.transit_cost_per_gbps = np.array(
            [float(self.G.edges[u, v].get("transit_cost", 0.0)) for u, v in self.edges_list],
            dtype=np.float32,
        )
        self.is_ixpn_edge = np.array(
            [
                self.G.edges[u, v].get("link_type") == "ixpn_peering"
                for u, v in self.edges_list
            ],
            dtype=bool,
        )

        # Precompute K diverse candidate paths for all demand-node pairs
        self.demand_nodes = [
            nid for nid in self.nodes if bool(self.G.nodes[nid].get("is_edge_demand_node", True))
        ]
        if len(self.demand_nodes) < 2:
            self.demand_nodes = list(self.nodes)

        self.all_paths: dict[tuple[int, int], list[list[int]]] = {}
        self.path_edge_indices: dict[tuple[int, int], list[list[int]]] = {}
        self.ecmp_weights_map: dict[tuple[int, int], np.ndarray] = {}
        self._precompute_diverse_paths()

        self.workload = WorkloadGenerator(
            graph=self.G_base,
            topology_name=self.cfg.twin.topology,
            elephant_prob=self.cfg.twin.elephant_prob,
            elephant_threshold_mbps=self.cfg.twin.elephant_threshold_mbps,
            load_scale=self.cfg.twin.load_scale,
            seed=self.cfg.seed,
        )

        # Mutable runtime physics arrays (reset cleanly on every episode)
        self.effective_capacity_mbps = self.base_capacity_mbps.copy()
        self.effective_delay_ms = self.base_delay_ms.copy()
        self.extra_loss_pct = np.zeros(self.num_edges, dtype=np.float32)
        self.link_up_mask = np.ones(self.num_edges, dtype=bool)
        self._active_fault_multiplier = 1.0
        self.active_fault_name: str | None = None

        self.true_link_load_mbps = np.zeros(self.num_edges, dtype=np.float32)
        self.true_utilization = np.zeros(self.num_edges, dtype=np.float32)
        self.true_packet_loss = np.zeros(self.num_edges, dtype=np.float32)
        self.true_queuing_delay_ms = np.zeros(self.num_edges, dtype=np.float32)
        self.true_buffer_occ = np.zeros(self.num_edges, dtype=np.float32)

        self.observed_utilization = np.zeros(self.num_edges, dtype=np.float32)
        self.observed_packet_loss = np.zeros(self.num_edges, dtype=np.float32)
        self.observed_queuing_delay_ms = np.zeros(self.num_edges, dtype=np.float32)
        self.edge_burst_volatility = np.zeros(self.num_edges, dtype=np.float32)

        self._telemetry_fifo: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque()
        self._load_history: deque[np.ndarray] = deque(
            maxlen=self.cfg.twin.burst_volatility_window
        )

        # Persistent split weights per (src, dst) commodity & hold timers
        self.active_splits: dict[tuple[int, int], np.ndarray] = {}
        self.last_change_step: dict[tuple[int, int], int] = {}

        self.current_src: int = self.demand_nodes[0]
        self.current_dst: int = self.demand_nodes[-1]
        self.current_demand_mbps: float = 0.0
        self.candidate_paths: list[list[int]] = []
        self._latest_snapshot: WorkloadSnapshot | None = None
        self.step_count: int = 0
        self.rng = np.random.default_rng(self.cfg.seed)

        obs_dim = (
            self.num_nodes * self.cfg.model.node_feat_dim
            + self.num_edges * self.cfg.model.edge_feat_dim
            + self.cfg.model.pref_dim
        )
        self.observation_space = spaces.Box(
            low=0.0, high=2.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.K)

    def _precompute_diverse_paths(self) -> None:
        """Compute and cache up to K diverse simple paths per demand pair (<50ms even on k=8 Clos)."""
        cache_key = (
            str(self.G_base.graph.get("name", self.cfg.twin.topology)),
            self.num_nodes,
            self.num_edges,
            self.K,
        )
        cached = _TOPOLOGY_PATH_CACHE.get(cache_key)
        if cached is not None:
            self.all_paths, self.path_edge_indices, self.ecmp_weights_map = cached
            return

        is_uniform_delay = float(np.ptp(self.base_delay_ms)) < 1e-5

        for src in self.demand_nodes:
            for dst in self.demand_nodes:
                if src == dst:
                    continue
                pool: list[list[int]] = []
                try:
                    if is_uniform_delay:
                        # O(V + E) BFS enumerates equal-cost Clos/Fat-Tree paths ~1500x faster than Yen's
                        pool = list(islice(nx.all_shortest_paths(self.G_base, src, dst), self.K * 3))
                        if len(pool) < self.K:
                            extra = list(islice(nx.shortest_simple_paths(self.G_base, src, dst), self.K + 2))
                            for p in extra:
                                if p not in pool:
                                    pool.append(p)
                    else:
                        raw_gen = nx.shortest_simple_paths(
                            self.G_base, src, dst, weight="base_delay"
                        )
                        pool = list(islice(raw_gen, self.K + 3))
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    pool = []

                selected: list[list[int]] = []
                used_edges: set[int] = set()
                for candidate in pool:
                    if len(selected) == 0:
                        selected.append(candidate)
                        used_edges.update(
                            self.edge_to_idx[(u, v)]
                            for u, v in zip(candidate[:-1], candidate[1:], strict=False)
                        )
                    elif len(selected) < self.K:
                        cand_e = {
                            self.edge_to_idx[(u, v)]
                            for u, v in zip(candidate[:-1], candidate[1:], strict=False)
                        }
                        if not cand_e.issubset(used_edges) or len(pool) <= self.K:
                            selected.append(candidate)
                            used_edges.update(cand_e)
                while len(selected) < min(self.K, len(pool)):
                    for candidate in pool:
                        if candidate not in selected:
                            selected.append(candidate)
                            if len(selected) >= self.K:
                                break

                self.all_paths[(src, dst)] = selected
                e_lists = [
                    [
                        self.edge_to_idx[(u, v)]
                        for u, v in zip(p[:-1], p[1:], strict=False)
                    ]
                    for p in selected
                ]
                self.path_edge_indices[(src, dst)] = e_lists

                w = np.zeros(self.K, dtype=np.float32)
                if selected:
                    hops = [len(p) - 1 for p in selected]
                    min_h = min(hops)
                    eq = [i for i, h in enumerate(hops) if h == min_h]
                    for idx in eq:
                        w[idx] = 1.0 / len(eq)
                else:
                    w[0] = 1.0
                w.flags.writeable = False
                self.ecmp_weights_map[(src, dst)] = w

        _TOPOLOGY_PATH_CACHE[cache_key] = (
            self.all_paths,
            self.path_edge_indices,
            self.ecmp_weights_map,
        )

    def set_preference(self, preference: SLAPreference) -> None:
        """Update the active operator SLA/cost preference immutably at runtime."""
        self.preference = preference.normalized()

    def clear_faults(self) -> None:
        """Restore all physical links to nominal capacity and zero brownout loss."""
        self.effective_capacity_mbps = self.base_capacity_mbps.copy()
        self.effective_delay_ms = self.base_delay_ms.copy()
        self.extra_loss_pct.fill(0.0)
        self.link_up_mask.fill(True)
        self._active_fault_multiplier = 1.0
        self.active_fault_name = None
        self._sync_graph_attributes()

    def toggle_link_cut(self, u: int, v: int) -> bool:
        """Toggle a hard fiber/subsea cut on link (u, v); returns new up status."""
        e_idx = self.edge_to_idx.get((u, v))
        if e_idx is None:
            raise KeyError(f"Link ({u}, {v}) does not exist in topology")
        new_up = not bool(self.link_up_mask[e_idx])
        self.link_up_mask[e_idx] = new_up
        self.effective_capacity_mbps[e_idx] = (
            self.base_capacity_mbps[e_idx] if new_up else 0.0
        )
        self.extra_loss_pct[e_idx] = 0.0 if new_up else 100.0
        self._sync_graph_attributes()
        return new_up

    def apply_fault_scenario(self, scenario: str | FaultScenario) -> FaultScenario:
        """Apply a named or custom FaultScenario (cuts, brownouts, and surge load)."""
        self.clear_faults()
        if isinstance(scenario, str):
            catalog = get_fault_scenarios(
                self.cfg.twin.topology, leaf_spine_k=self.cfg.twin.leaf_spine_k
            )
            if scenario not in catalog:
                valid = ", ".join(sorted(catalog))
                raise ValueError(f"Unknown fault scenario '{scenario}'. Available: {valid}")
            spec = catalog[scenario]
        else:
            spec = scenario

        for deg in spec.degradations:
            e_idx = self.edge_to_idx.get((deg.u, deg.v))
            if e_idx is None:
                continue
            if deg.capacity_factor <= 1e-6:
                self.link_up_mask[e_idx] = False
                self.effective_capacity_mbps[e_idx] = 0.0
                self.extra_loss_pct[e_idx] = 100.0
            else:
                self.link_up_mask[e_idx] = True
                self.effective_capacity_mbps[e_idx] = (
                    self.base_capacity_mbps[e_idx] * float(deg.capacity_factor)
                )
                self.extra_loss_pct[e_idx] = float(deg.extra_loss_pct)
                self.effective_delay_ms[e_idx] = self.base_delay_ms[e_idx] + float(
                    deg.extra_delay_ms
                )

        self._active_fault_multiplier = float(spec.load_multiplier)
        self.active_fault_name = spec.name
        self._sync_graph_attributes()
        return spec

    def _valid_path_mask(self, pair: tuple[int, int]) -> np.ndarray:
        """Return boolean mask of shape (K,) indicating candidate paths with all links UP."""
        mask = np.zeros(self.K, dtype=bool)
        paths_e = self.path_edge_indices.get(pair, [])
        for k_idx, e_list in enumerate(paths_e):
            if e_list and all(bool(self.link_up_mask[e]) for e in e_list):
                mask[k_idx] = True
        if not np.any(mask) and paths_e:
            # All candidate paths hit a cut; keep index 0 unmasked so loss is accounted
            mask[0] = True
        return mask

    def current_valid_action_mask(self) -> np.ndarray:
        """Action mask [K] for the currently scheduled elephant commodity."""
        return self._valid_path_mask((self.current_src, self.current_dst))

    def _normalize_split_action(
        self, action: int | np.ndarray | list[float], pair: tuple[int, int]
    ) -> np.ndarray:
        """Convert discrete path index OR continuous split vector into a valid simplex vector."""
        paths_e = self.path_edge_indices.get(pair, [])
        n_cand = len(paths_e)
        weights = np.zeros(self.K, dtype=np.float32)
        if n_cand == 0:
            weights[0] = 1.0
            return weights

        if isinstance(action, (int, np.integer)):
            idx = int(action) if 0 <= int(action) < n_cand else 0
            weights[idx] = 1.0
        else:
            arr = np.asarray(action, dtype=np.float32).flatten()
            upto = min(len(arr), n_cand)
            weights[:upto] = np.maximum(arr[:upto], 0.0)

        # Hardware fast-failover (OFPGT_FF): zero out dead buckets when healthy buckets exist
        if self.cfg.shield.enable_fast_failover:
            valid = self._valid_path_mask(pair)
            if np.any(valid & (weights > 1e-6)):
                weights = np.where(valid, weights, 0.0)
            elif np.any(valid):
                weights = valid.astype(np.float32)

        total = float(weights[:n_cand].sum())
        if total <= 1e-7:
            weights[0] = 1.0
        else:
            weights[:n_cand] /= total
        return weights

    def _route_snapshot_and_advance_physics(
        self, snapshot: WorkloadSnapshot
    ) -> dict[str, float]:
        """Project Two-Tier mice + persistent elephant split weights onto links."""
        instant_load = np.zeros(self.num_edges, dtype=np.float32)
        total_demand = 0.0
        mice_demand = 0.0
        local_ng_demand = 0.0
        ixpn_localized_demand = 0.0

        for s_i in self.workload.demand_indices:
            src = self.nodes[s_i]
            src_country = self.G.nodes[src].get("country", "")
            for d_i in self.workload.demand_indices:
                if s_i == d_i:
                    continue
                dem = float(snapshot.demand_mbps[s_i, d_i])
                if dem <= 1e-6:
                    continue
                dst = self.nodes[d_i]
                pair = (src, dst)
                paths_e = self.path_edge_indices.get(pair, [])
                if not paths_e:
                    continue

                total_demand += dem
                is_ele = bool(snapshot.is_elephant[s_i, d_i])
                if not is_ele:
                    mice_demand += dem
                    w = self._normalize_split_action(self.ecmp_weights_map[pair], pair)
                else:
                    raw_w = self.active_splits.get(pair, self.ecmp_weights_map[pair])
                    w = self._normalize_split_action(raw_w, pair)

                is_domestic_ng = (
                    src_country == "NG" and self.G.nodes[dst].get("country", "") == "NG"
                )
                if is_domestic_ng:
                    local_ng_demand += dem

                for k_idx, e_list in enumerate(paths_e):
                    wk = float(w[k_idx])
                    if wk <= 1e-6:
                        continue
                    flow_part = dem * wk
                    uses_ixpn = False
                    uses_subsea = False
                    for e_idx in e_list:
                        instant_load[e_idx] += flow_part
                        if self.is_ixpn_edge[e_idx]:
                            uses_ixpn = True
                        if self.transit_cost_per_gbps[e_idx] >= 4.0:
                            uses_subsea = True
                    if is_domestic_ng and (uses_ixpn or not uses_subsea):
                        ixpn_localized_demand += flow_part

        # Stateful multi-step temporal flow & queue persistence
        beta = float(self.cfg.twin.flow_persistence)
        if self.step_count == 0:
            self.true_link_load_mbps = instant_load
        else:
            self.true_link_load_mbps = (
                beta * self.true_link_load_mbps + (1.0 - beta) * instant_load
            ).astype(np.float32)

        self._load_history.append(self.true_link_load_mbps.copy())
        if len(self._load_history) >= 2:
            hist_stack = np.stack(list(self._load_history), axis=0)
            self.edge_burst_volatility = np.clip(
                np.std(hist_stack, axis=0) / np.maximum(self.base_capacity_mbps, 1.0),
                0.0,
                1.0,
            ).astype(np.float32)
        else:
            self.edge_burst_volatility.fill(0.0)

        (
            self.true_utilization,
            self.true_packet_loss,
            self.true_queuing_delay_ms,
            self.true_buffer_occ,
        ) = compute_mm1k_link_metrics(
            load_mbps=self.true_link_load_mbps,
            capacity_mbps=self.effective_capacity_mbps,
            buffer_pkts=self.cfg.twin.buffer_capacity_pkts,
            base_delay_ms=self.effective_delay_ms,
            extra_loss_pct=self.extra_loss_pct,
            up_mask=self.link_up_mask,
        )

        # Control-plane telemetry lag queue + noisy counter measurement
        self._telemetry_fifo.append(
            (
                self.true_utilization.copy(),
                self.true_packet_loss.copy(),
                self.true_queuing_delay_ms.copy(),
            )
        )
        if len(self._telemetry_fifo) > self.cfg.twin.telemetry_lag_ticks:
            obs_u, obs_l, obs_q = self._telemetry_fifo.popleft()
        else:
            obs_u, obs_l, obs_q = self._telemetry_fifo[0]

        noise_std = float(self.cfg.twin.telemetry_noise_std)
        if noise_std > 0.0:
            jitter = self.rng.normal(0.0, noise_std, size=self.num_edges).astype(np.float32)
            obs_u = np.clip(obs_u + jitter, 0.0, 1.5)

        self.observed_utilization = obs_u.copy()
        self.observed_packet_loss = obs_l.copy()
        self.observed_queuing_delay_ms = obs_q.copy()
        self._sync_graph_attributes()

        return {
            "total_demand_mbps": total_demand,
            "tier1_mice_offload_pct": (mice_demand / max(total_demand, 1e-6)) * 100.0,
            "ixpn_localization_pct": (
                (ixpn_localized_demand / max(local_ng_demand, 1e-6)) * 100.0
                if local_ng_demand > 0.0
                else 100.0
            ),
        }

    def _sync_graph_attributes(self) -> None:
        """Write observed telemetry onto self.G so policies only see realistic SDN telemetry."""
        node_load_acc = np.zeros(self.num_nodes, dtype=np.float32)
        node_deg = np.ones(self.num_nodes, dtype=np.float32)

        for idx, (u, v) in enumerate(self.edges_list):
            edata = self.G.edges[u, v]
            edata["bandwidth"] = float(self.effective_capacity_mbps[idx])
            edata["delay"] = float(self.effective_delay_ms[idx])
            edata["utilization"] = float(self.observed_utilization[idx])
            edata["packet_loss"] = float(self.observed_packet_loss[idx])
            edata["queuing_delay"] = float(self.observed_queuing_delay_ms[idx])
            edata["burst_volatility"] = float(self.edge_burst_volatility[idx])
            edata["up"] = bool(self.link_up_mask[idx])

            ui, vi = self.node_to_idx[u], self.node_to_idx[v]
            node_load_acc[ui] += self.observed_utilization[idx]
            node_load_acc[vi] += self.observed_utilization[idx]
            node_deg[ui] += 1.0
            node_deg[vi] += 1.0

        avg_u = np.clip(node_load_acc / node_deg, 0.0, 1.0)
        for i, nid in enumerate(self.nodes):
            ndata = self.G.nodes[nid]
            ndata["cpu"] = float(np.clip(0.2 + 0.65 * avg_u[i], 0.0, 1.0))
            ndata["buffer_occ"] = float(avg_u[i])
            ndata["ingress_rate"] = float(avg_u[i])
            ndata["egress_rate"] = float(avg_u[i])
            ndata["is_src"] = 1.0 if nid == self.current_src else 0.0
            ndata["is_dst"] = 1.0 if nid == self.current_dst else 0.0

    def _select_next_elephant_commodity(self, snapshot: WorkloadSnapshot) -> None:
        """Pick the highest-impact active elephant demand (or top demand) for Tier-2 control."""
        candidates: list[tuple[float, int, int]] = []
        for s_i in self.workload.demand_indices:
            for d_i in self.workload.demand_indices:
                if s_i == d_i:
                    continue
                src, dst = self.nodes[s_i], self.nodes[d_i]
                if not self.all_paths.get((src, dst)):
                    continue
                dem = float(snapshot.demand_mbps[s_i, d_i])
                boost = 2.0 if snapshot.is_elephant[s_i, d_i] else 1.0
                candidates.append((dem * boost, src, dst))

        if not candidates:
            self.current_src, self.current_dst = self.demand_nodes[0], self.demand_nodes[-1]
            self.current_demand_mbps = 100.0
        else:
            candidates.sort(key=lambda item: item[0], reverse=True)
            top_pool = candidates[: min(self.cfg.twin.active_commodities_per_tick, len(candidates))]
            pick = top_pool[int(self.rng.integers(0, len(top_pool)))]
            _, self.current_src, self.current_dst = pick
            self.current_demand_mbps = float(
                snapshot.demand_mbps[
                    self.node_to_idx[self.current_src], self.node_to_idx[self.current_dst]
                ]
            )
        self.candidate_paths = self.all_paths.get((self.current_src, self.current_dst), [])
        self._sync_graph_attributes()

    def _build_obs(self) -> np.ndarray:
        """Construct flat normalized observation vector including SLA preference vector."""
        node_feats = np.zeros((self.num_nodes, self.cfg.model.node_feat_dim), dtype=np.float32)
        for i, nid in enumerate(self.nodes):
            nd = self.G.nodes[nid]
            role = nd.get("role", "backbone")
            node_feats[i, 0] = float(nd.get("cpu", 0.3))
            node_feats[i, 1] = float(nd.get("buffer_occ", 0.2))
            node_feats[i, 2] = float(nd.get("ingress_rate", 0.3))
            node_feats[i, 3] = float(nd.get("egress_rate", 0.3))
            node_feats[i, 4] = 1.0 if nid == self.current_src else 0.0
            node_feats[i, 5] = 1.0 if nid == self.current_dst else 0.0
            node_feats[i, 6] = 1.0 if role == "ixp" else 0.0
            node_feats[i, 7] = float(
                np.clip(self.current_demand_mbps / 10_000.0, 0.0, 1.5)
                if nid in (self.current_src, self.current_dst)
                else 0.0
            )

        edge_feats = np.zeros((self.num_edges, self.cfg.model.edge_feat_dim), dtype=np.float32)
        edge_feats[:, 0] = np.clip(self.effective_capacity_mbps / 40_000.0, 0.0, 1.5)
        edge_feats[:, 1] = np.clip(self.observed_utilization, 0.0, 1.5)
        edge_feats[:, 2] = np.clip(
            (self.effective_delay_ms + self.observed_queuing_delay_ms) / 200.0, 0.0, 1.5
        )
        edge_feats[:, 3] = np.clip(self.observed_packet_loss, 0.0, 1.0)
        edge_feats[:, 4] = np.clip(self.edge_burst_volatility * 4.0, 0.0, 1.5)
        edge_feats[:, 5] = np.clip(self.transit_cost_per_gbps / 15.0, 0.0, 1.0)
        edge_feats[:, 6] = self.link_up_mask.astype(np.float32)

        return np.concatenate(
            [node_feats.ravel(), edge_feats.ravel(), self.preference.to_array()]
        )

    def _evaluate_kpis_and_reward(
        self,
        pair: tuple[int, int],
        applied_weights: np.ndarray,
        route_flapped: bool,
        flow_stats: dict[str, float],
    ) -> tuple[float, dict[str, float]]:
        """Evaluate demand-weighted ground-truth NOC KPIs and preference-conditioned reward."""
        edge_total_delay = self.effective_delay_ms + self.true_queuing_delay_ms
        snap = self._latest_snapshot

        # Collect traffic-weighted delays & packet loss using the exact post-failover
        # split weights actually forwarded on the data plane.
        pair_delays: list[float] = []
        pair_losses: list[float] = []
        pair_weights: list[float] = []
        for s_i in self.workload.demand_indices:
            for d_i in self.workload.demand_indices:
                if s_i == d_i:
                    continue
                p_key = (self.nodes[s_i], self.nodes[d_i])
                p_edges_list = self.path_edge_indices.get(p_key, [])
                if not p_edges_list:
                    continue
                dem = float(snap.demand_mbps[s_i, d_i]) if snap is not None else 1.0
                if dem <= 1e-6:
                    continue
                is_ele = bool(snap.is_elephant[s_i, d_i]) if snap is not None else True
                raw_w = (
                    self.active_splits.get(p_key, self.ecmp_weights_map[p_key])
                    if is_ele
                    else self.ecmp_weights_map[p_key]
                )
                w = self._normalize_split_action(raw_w, p_key)
                d_acc = 0.0
                l_acc = 0.0
                for k_idx, e_list in enumerate(p_edges_list):
                    wk = float(w[k_idx])
                    if wk <= 1e-6:
                        continue
                    p_del = sum(float(edge_total_delay[e]) for e in e_list)
                    p_surv = 1.0
                    for e in e_list:
                        p_surv *= 1.0 - float(self.true_packet_loss[e])
                    d_acc += wk * p_del
                    l_acc += wk * (1.0 - p_surv)
                pair_delays.append(d_acc)
                pair_losses.append(l_acc * 100.0)
                pair_weights.append(dem)

        delays_arr = np.array(pair_delays or [1.0], dtype=np.float64)
        losses_arr = np.array(pair_losses or [0.0], dtype=np.float64)
        w_arr = np.array(pair_weights or [1.0], dtype=np.float64)
        w_sum = max(float(w_arr.sum()), 1e-9)

        # Demand-weighted mean latency & total dropped-byte loss ratio + weighted P95/P99
        mean_lat_ms = float(np.sum(delays_arr * w_arr) / w_sum)
        mean_loss_pct = float(np.sum(losses_arr * w_arr) / w_sum)
        sort_idx = np.argsort(delays_arr)
        cum_w = np.cumsum(w_arr[sort_idx]) / w_sum
        p95_lat_ms = float(delays_arr[sort_idx[min(int(np.searchsorted(cum_w, 0.95)), len(sort_idx) - 1)]])
        p99_lat_ms = float(delays_arr[sort_idx[min(int(np.searchsorted(cum_w, 0.99)), len(sort_idx) - 1)]])

        up_utils = self.true_utilization[self.link_up_mask]
        mlu_ratio = float(np.max(up_utils)) if len(up_utils) > 0 else 1.5
        mlu_pct = mlu_ratio * 100.0

        # Active routed commodity metrics for crisp local credit assignment
        active_edges = self.path_edge_indices.get(pair, [])
        active_delay_ms = mean_lat_ms
        active_loss_pct = mean_loss_pct
        active_mlu_ratio = mlu_ratio
        active_cost_norm = 0.0
        if active_edges:
            active_delay_ms = 0.0
            active_loss_pct = 0.0
            active_mlu_ratio = 0.0
            for k_idx, e_list in enumerate(active_edges):
                wk = float(applied_weights[k_idx])
                if wk <= 1e-6:
                    continue
                active_delay_ms += wk * sum(float(edge_total_delay[e]) for e in e_list)
                surv = 1.0
                c_sum = 0.0
                p_max_u = 0.0
                for e in e_list:
                    surv *= 1.0 - float(self.true_packet_loss[e])
                    c_sum += float(self.transit_cost_per_gbps[e])
                    p_max_u = max(p_max_u, float(self.true_utilization[e]))
                active_loss_pct += wk * (1.0 - surv) * 100.0
                active_mlu_ratio += wk * p_max_u
                active_cost_norm += wk * min(c_sum / 20.0, 1.5)

        # Total transit expenditure rate ($/hr equivalent scaled)
        transit_cost_usd = float(
            np.sum((self.true_link_load_mbps / 1000.0) * self.transit_cost_per_gbps)
        )

        sla_violated = float(
            (mean_loss_pct > self.cfg.ppo.sla_max_loss_pct)
            or (p99_lat_ms > self.cfg.ppo.sla_max_p99_ms)
            or (mlu_ratio > 0.98)
        )

        # Normalized multi-objective costs centered on controllable active-flow outcomes
        lat_scale = 110.0 if self.cfg.twin.topology != "cloud_leaf_spine" else 10.0
        c_lat = 0.80 * (active_delay_ms / lat_scale) + 0.20 * (p99_lat_ms / lat_scale)
        c_loss = min((0.80 * active_loss_pct + 0.20 * mean_loss_pct) / 4.0, 2.5)
        c_mlu = (
            0.75 * active_mlu_ratio
            + 0.25 * mlu_ratio
            + max(0.0, active_mlu_ratio - 0.85) * 2.5
        )
        c_cost = 0.85 * active_cost_norm + 0.15 * min(transit_cost_usd / 250.0, 1.5)
        c_flap = 1.0 if route_flapped else 0.0

        pref = self.preference
        weighted_penalty = (
            pref.alpha_latency * c_lat
            + pref.alpha_loss * c_loss
            + pref.alpha_mlu * c_mlu
            + pref.alpha_cost * c_cost
            + pref.alpha_flap * c_flap
        )
        reward = float((1.25 - weighted_penalty) * 10.0)

        kpis = {
            "mean_latency_ms": mean_lat_ms,
            "p95_latency_ms": p95_lat_ms,
            "p99_latency_ms": p99_lat_ms,
            "active_flow_latency_ms": float(active_delay_ms),
            "mlu_pct": mlu_pct,
            "packet_loss_pct": mean_loss_pct,
            "active_flow_loss_pct": float(active_loss_pct),
            "sla_violation": sla_violated,
            "route_flap": 1.0 if route_flapped else 0.0,
            "transit_cost_usd": transit_cost_usd,
            "ixpn_localization_pct": float(flow_stats["ixpn_localization_pct"]),
            "tier1_mice_offload_pct": float(flow_stats["tier1_mice_offload_pct"]),
        }
        return reward, kpis

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        eff_seed = seed if seed is not None else self.cfg.seed
        self.rng = np.random.default_rng(eff_seed)
        self.workload.reset(seed=eff_seed)
        self.step_count = 0

        if options and isinstance(options.get("preference"), SLAPreference):
            self.preference = options["preference"].normalized()

        if not (options and options.get("keep_faults", False)):
            self.clear_faults()

        self.active_splits = {
            pair: w.copy() for pair, w in self.ecmp_weights_map.items()
        }
        self.last_change_step.clear()
        self._telemetry_fifo.clear()
        self._load_history.clear()

        snapshot = self.workload.next_snapshot(self._active_fault_multiplier)
        self._latest_snapshot = snapshot
        self._route_snapshot_and_advance_physics(snapshot)
        self._select_next_elephant_commodity(snapshot)

        obs = self._build_obs()
        info: dict[str, Any] = {
            "src": self.current_src,
            "dst": self.current_dst,
            "demand_mbps": self.current_demand_mbps,
            "valid_action_mask": self.current_valid_action_mask(),
            "fault_scenario": self.active_fault_name,
        }
        return obs, info

    def step(
        self, action: int | np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.step_count += 1
        routed_pair = (self.current_src, self.current_dst)

        # Optional stochastic mid-episode fault injection during training
        if (
            self.cfg.twin.enable_fault_events
            and self.step_count == (self.cfg.twin.max_steps // 3)
            and self.active_fault_name is None
            and self.rng.random() < 0.45
        ):
            scenarios = list(
                get_fault_scenarios(
                    self.cfg.twin.topology, leaf_spine_k=self.cfg.twin.leaf_spine_k
                ).values()
            )
            if scenarios:
                chosen = scenarios[int(self.rng.integers(0, len(scenarios)))]
                self.apply_fault_scenario(chosen)

        new_weights = self._normalize_split_action(action, routed_pair)
        prev_weights = self.active_splits.get(
            routed_pair, self.ecmp_weights_map[routed_pair]
        )
        l1_delta = float(np.sum(np.abs(new_weights - prev_weights)))
        route_flapped = l1_delta > 0.15
        if route_flapped:
            self.last_change_step[routed_pair] = self.step_count

        self.active_splits[routed_pair] = new_weights

        snapshot = self.workload.next_snapshot(self._active_fault_multiplier)
        self._latest_snapshot = snapshot
        flow_stats = self._route_snapshot_and_advance_physics(snapshot)
        reward, kpis = self._evaluate_kpis_and_reward(
            pair=routed_pair,
            applied_weights=new_weights,
            route_flapped=route_flapped,
            flow_stats=flow_stats,
        )

        self._select_next_elephant_commodity(snapshot)
        terminated = self.step_count >= self.cfg.twin.max_steps
        truncated = False
        obs = self._build_obs()
        info: dict[str, Any] = {
            "routed_pair": routed_pair,
            "applied_weights": new_weights.copy(),
            "src": self.current_src,
            "dst": self.current_dst,
            "demand_mbps": self.current_demand_mbps,
            "valid_action_mask": self.current_valid_action_mask(),
            "fault_scenario": self.active_fault_name,
            "kpis": kpis,
        }
        return obs, reward, terminated, truncated, info
