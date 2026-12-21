"""Parameterized Cloud & AI Data Center Leaf-Spine / Clos (k-ary Fat-Tree) Topology.

Supports arbitrary even pod counts (k=4 -> 20 switches; k=6 -> 45 switches;
k=8 -> 80 switches) to evaluate zero-shot GNN/Graph-Transformer scale generalization
without retraining.
"""

from __future__ import annotations

import networkx as nx

from garro.topologies.schema import FaultScenario, LinkDegradation


def build_cloud_leaf_spine(k: int = 4) -> nx.Graph:
    """Build a fresh k-ary Clos / Fat-Tree Data Center switching fabric."""
    if k < 4 or k % 2 != 0:
        raise ValueError(f"Clos parameter k must be an even integer >= 4, got {k}")

    G = nx.Graph(name=f"cloud_leaf_spine_k{k}")
    num_core = (k // 2) ** 2
    num_agg = k * (k // 2)
    num_leaf = k * (k // 2)
    total = num_core + num_agg + num_leaf

    agg_start = num_core
    leaf_start = num_core + num_agg

    for n in range(total):
        if n < num_core:
            role = "spine"
            idx = n
            code = f"SPINE-{idx + 1}"
            label = f"Core Spine {idx + 1}"
            x = (idx + 1) / (num_core + 1)
            y = 0.16
            is_demand = False
        elif n < leaf_start:
            role = "agg"
            idx = n - agg_start
            pod = idx // (k // 2) + 1
            code = f"AGG-P{pod}-{idx % (k // 2) + 1}"
            label = f"Pod {pod} Agg {idx % (k // 2) + 1}"
            x = (idx + 1) / (num_agg + 1)
            y = 0.48
            is_demand = False
        else:
            role = "leaf"
            idx = n - leaf_start
            pod = idx // (k // 2) + 1
            code = f"TOR-P{pod}-{idx % (k // 2) + 1}"
            label = f"Pod {pod} ToR Leaf {idx % (k // 2) + 1}"
            x = (idx + 1) / (num_leaf + 1)
            y = 0.80
            is_demand = True

        G.add_node(
            n,
            code=code,
            label=label,
            role=role,
            country="DC",
            x=float(x),
            y=float(y),
            is_edge_demand_node=is_demand,
            cpu=0.30,
            buffer_occ=0.15,
            ingress_rate=0.25,
            egress_rate=0.25,
        )

    spine_bw = 25_000.0
    leaf_bw = 10_000.0
    hop_delay = 0.35

    for pod in range(k):
        for agg_offset in range(k // 2):
            agg_id = agg_start + pod * (k // 2) + agg_offset
            for leaf_offset in range(k // 2):
                leaf_id = leaf_start + pod * (k // 2) + leaf_offset
                G.add_edge(
                    agg_id,
                    leaf_id,
                    bandwidth=leaf_bw,
                    base_bandwidth=leaf_bw,
                    delay=hop_delay,
                    base_delay=hop_delay,
                    link_type="dcn_fabric",
                    cable_system=f"Pod-{pod + 1}-Fabric",
                    transit_cost=0.0,
                    utilization=0.0,
                    packet_loss=0.0,
                    queuing_delay=0.0,
                    burst_volatility=0.0,
                    up=True,
                )
            for core_offset in range(k // 2):
                core_id = agg_offset * (k // 2) + core_offset
                G.add_edge(
                    core_id,
                    agg_id,
                    bandwidth=spine_bw,
                    base_bandwidth=spine_bw,
                    delay=hop_delay,
                    base_delay=hop_delay,
                    link_type="dcn_fabric",
                    cable_system="Core-Spine-Optics",
                    transit_cost=0.0,
                    utilization=0.0,
                    packet_loss=0.0,
                    queuing_delay=0.0,
                    burst_volatility=0.0,
                    up=True,
                )

    return G


def get_leaf_spine_fault_scenarios(k: int = 4) -> dict[str, FaultScenario]:
    """Return realistic DCN spine failure & AI collective surge fault profiles."""
    num_core = (k // 2) ** 2
    agg_0 = num_core
    agg_mid = num_core + (k // 2)
    return {
        "spine_optic_failure": FaultScenario(
            name="spine_optic_failure",
            title="Core Spine Transceiver Cut + Asymmetric Pod Brownout",
            description=(
                "Drops Spine-1 uplink from Pod 1 and degrades Spine-2 uplink from Pod 2 "
                "to 30% capacity (dirty optical transceiver / FEC errors), breaking "
                "symmetric ECMP hashing."
            ),
            degradations=(
                LinkDegradation(u=0, v=agg_0, capacity_factor=0.0, extra_loss_pct=100.0),
                LinkDegradation(
                    u=min(1, num_core - 1),
                    v=agg_mid,
                    capacity_factor=0.30,
                    extra_loss_pct=1.8,
                    extra_delay_ms=2.5,
                ),
            ),
            load_multiplier=1.20,
        ),
        "gpu_allreduce_incast_storm": FaultScenario(
            name="gpu_allreduce_incast_storm",
            title="AI Cluster AllReduce + Storage Incast Microburst",
            description=(
                "Simulates synchronized distributed GPU gradient synchronization "
                "superimposed on storage incast bursts (1.6x fabric load)."
            ),
            degradations=(),
            load_multiplier=1.60,
        ),
    }
