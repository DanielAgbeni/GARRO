"""Spatio-temporal workload generator for Interconnection WAN/IXP and Cloud Leaf-Spine DCN."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class WorkloadSnapshot:
    """Immutable traffic demand snapshot at simulation tick t."""

    demand_mbps: np.ndarray  # [N, N] matrix of total offered Mbps
    is_elephant: np.ndarray  # [N, N] boolean matrix marking Tier-2 elephant/critical demands
    hour_of_day: float


class WorkloadGenerator:
    """Generates bimodal mice/elephant, diurnal, AllReduce, and incast demand matrices."""

    def __init__(
        self,
        graph: nx.Graph,
        topology_name: str,
        elephant_prob: float = 0.18,
        elephant_threshold_mbps: float = 500.0,
        load_scale: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.topology_name = topology_name
        self.nodes = sorted(graph.nodes())
        self.n = len(self.nodes)
        self.node_to_idx = {nid: idx for idx, nid in enumerate(self.nodes)}
        self.elephant_prob = elephant_prob
        self.elephant_threshold_mbps = elephant_threshold_mbps
        self.load_scale = load_scale
        self.rng = np.random.default_rng(seed)

        self.demand_indices = [
            idx
            for idx, nid in enumerate(self.nodes)
            if bool(graph.nodes[nid].get("is_edge_demand_node", True))
        ]
        if len(self.demand_indices) < 2:
            self.demand_indices = list(range(self.n))

        total_bw = sum(float(d.get("bandwidth", 10_000.0)) for _, _, d in graph.edges(data=True))
        n_pairs = max(1, len(self.demand_indices) * (len(self.demand_indices) - 1))
        # Compute demand-node-only average hop length so leaf-to-leaf k=4/k=8 and PoP-to-PoP
        # fabrics calibrate identically regardless of core/spine node count.
        hop_samples: list[int] = []
        for s_i in self.demand_indices[: min(16, len(self.demand_indices))]:
            lengths = nx.single_source_shortest_path_length(graph, self.nodes[s_i])
            for d_i in self.demand_indices:
                if s_i != d_i and self.nodes[d_i] in lengths:
                    hop_samples.append(lengths[self.nodes[d_i]])
        avg_hops = max(float(np.mean(hop_samples)) if hop_samples else 3.0, 1.5)

        # Keep background mice light (~8-10% fabric load) so concentrated Tier-2 elephant
        # flows drive bottlenecks while surviving capacity remains physically solvable under faults.
        target_mice_util = 0.08 if topology_name == "cloud_leaf_spine" else 0.07
        self.pair_base_mbps = (total_bw * target_mice_util) / (n_pairs * avg_hops)
        # Scale heavy elephant bursts relative to single-link capacity (~10-18% of a trunk)
        median_link_bw = float(
            np.median([float(d.get("bandwidth", 10_000.0)) for _, _, d in graph.edges(data=True)])
        )
        self.elephant_burst_base_mbps = median_link_bw * (
            0.14 if topology_name == "cloud_leaf_spine" else 0.10
        )
        self._gravity = self._build_gravity_weights(graph)
        self._ar_state = np.ones((self.n, self.n), dtype=np.float64)
        self._tick = 0

    def _build_gravity_weights(self, graph: nx.Graph) -> np.ndarray:
        weights = np.zeros((self.n, self.n), dtype=np.float64)
        roles = [str(graph.nodes[nid].get("role", "backbone")) for nid in self.nodes]
        mass = np.ones(self.n, dtype=np.float64)
        for i, role in enumerate(roles):
            if role in ("colocation_dc", "europe_hub"):
                mass[i] = 2.4
            elif role in ("ixp", "leaf"):
                mass[i] = 1.8
            elif role == "metro_pop":
                mass[i] = 1.3
            else:
                mass[i] = 0.2

        for i in self.demand_indices:
            for j in self.demand_indices:
                if i == j:
                    continue
                weights[i, j] = mass[i] * mass[j]

        mean_w = weights[weights > 0].mean() if np.any(weights > 0) else 1.0
        return weights / max(mean_w, 1e-9)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._ar_state = np.ones((self.n, self.n), dtype=np.float64)
        self._tick = 0

    def next_snapshot(self, extra_multiplier: float = 1.0) -> WorkloadSnapshot:
        """Advance one tick and emit an immutable WorkloadSnapshot."""
        hour = float((8.0 + self._tick * 0.25) % 24.0)
        diurnal = (
            1.0
            + 0.28 * np.sin(2.0 * np.pi * (hour - 9.0) / 24.0)
            + 0.14 * np.sin(4.0 * np.pi * (hour - 15.0) / 24.0)
        )

        # Temporal AR(1) drift for realistic rolling volatility
        innovation = self.rng.lognormal(mean=0.0, sigma=0.22, size=(self.n, self.n))
        self._ar_state = 0.82 * self._ar_state + 0.18 * innovation

        scale = self.pair_base_mbps * self.load_scale * extra_multiplier * diurnal
        demand = self._gravity * self._ar_state * scale
        is_elephant = np.zeros((self.n, self.n), dtype=bool)

        # Inject concentrated Tier-2 elephant flows carrying the majority of bottleneck load
        ele_scale = self.elephant_burst_base_mbps * self.load_scale * extra_multiplier * diurnal
        n_ele = min(5, max(3, len(self.demand_indices) // 3))
        rng_pairs_s = self.rng.choice(self.demand_indices, size=n_ele, replace=True)
        rng_pairs_d = self.rng.choice(self.demand_indices, size=n_ele, replace=True)
        for s_i, d_i in zip(rng_pairs_s, rng_pairs_d, strict=False):
            if s_i != d_i:
                burst = float(np.clip(self.rng.lognormal(mean=0.05, sigma=0.30), 0.6, 1.8))
                demand[int(s_i), int(d_i)] += ele_scale * burst
                is_elephant[int(s_i), int(d_i)] = True

        # Domain-specific bursts: DCN AllReduce/Incast OR West-Africa Subsea/IXPN trunks
        if self.topology_name == "cloud_leaf_spine" and len(self.demand_indices) >= 4:
            # Concentrated inter-pod elephant stride flows that collide under static OSPF/ECMP
            half = len(self.demand_indices) // 2
            n_stride = min(4, half)
            for idx in range(n_stride):
                src_i = self.demand_indices[idx]
                dst_i = self.demand_indices[(idx + half) % len(self.demand_indices)]
                demand[src_i, dst_i] += ele_scale * (1.7 if self._tick % 6 == 0 else 1.25)
                is_elephant[src_i, dst_i] = True
            if self.rng.random() < 0.20:
                victim = int(self.demand_indices[self._tick % len(self.demand_indices)])
                senders = [i for i in self.demand_indices if i != victim]
                chosen = self.rng.choice(senders, size=min(3, len(senders)), replace=False)
                for s_i in chosen:
                    demand[int(s_i), victim] += ele_scale * 0.95
                    is_elephant[int(s_i), victim] = True
        elif self.topology_name == "wa_interconnect" and len(self.demand_indices) >= 6:
            # High-volume Lagos/Abuja/PHC <-> Europe (Lisbon/London) & Lagos DCI trunks
            # Calibrated so OSPF overloads brownout WACS/West-corridor while Equiano/2Africa
            # & East-ring have sufficient surviving headroom for intelligent TE recovery.
            corridors = [(0, 17), (0, 16), (2, 17), (11, 17), (8, 16), (0, 11), (3, 0)]
            for u_id, v_id in corridors:
                if u_id in self.node_to_idx and v_id in self.node_to_idx:
                    si, di = self.node_to_idx[u_id], self.node_to_idx[v_id]
                    jitter = float(self.rng.uniform(0.80, 1.25))
                    demand[si, di] += ele_scale * 0.95 * jitter
                    is_elephant[si, di] = True

        np.fill_diagonal(demand, 0.0)
        is_elephant |= demand >= self.elephant_threshold_mbps
        np.fill_diagonal(is_elephant, False)
        self._tick += 1

        return WorkloadSnapshot(
            demand_mbps=demand.astype(np.float32),
            is_elephant=is_elephant,
            hour_of_day=hour,
        )
