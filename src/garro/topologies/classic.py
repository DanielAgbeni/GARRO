"""Standard External Benchmark Topologies (GEANT2 & Legacy NSFNET Sanity Check)."""

from __future__ import annotations

import math

import networkx as nx

from garro.topologies.schema import FaultScenario, LinkDegradation

GEANT2_CITIES: tuple[str, ...] = (
    "London", "Amsterdam", "Frankfurt", "Paris", "Brussels", "Geneva",
    "Milan", "Zurich", "Vienna", "Prague", "Warsaw", "Budapest",
    "Bucharest", "Athens", "Istanbul", "Zagreb", "Ljubljana", "Bratislava",
    "Copenhagen", "Stockholm", "Helsinki", "Tallinn", "Riga", "Vilnius",
)

NSFNET_CITIES: tuple[str, ...] = (
    "Seattle", "Palo Alto", "San Diego", "Salt Lake City", "Boulder",
    "Lincoln", "Houston", "Champaign", "Atlanta", "Ann Arbor",
    "Pittsburgh", "Princeton", "College Park", "Ithaca",
)


def build_geant2() -> nx.Graph:
    """Build the 24-node, 37-link GEANT2 European research backbone."""
    G = nx.Graph(name="geant2")
    n_total = len(GEANT2_CITIES)
    for i, city in enumerate(GEANT2_CITIES):
        angle = (2.0 * math.pi * i) / n_total
        G.add_node(
            i,
            code=f"GE-{city[:3].upper()}",
            label=city,
            role="backbone",
            country="EU",
            x=float(0.5 + 0.38 * math.cos(angle)),
            y=float(0.5 + 0.38 * math.sin(angle)),
            is_edge_demand_node=True,
            cpu=0.35,
            buffer_occ=0.20,
            ingress_rate=0.30,
            egress_rate=0.30,
        )

    edges = (
        (0, 1, 10_000, 5), (0, 2, 10_000, 12), (1, 3, 10_000, 8), (2, 4, 10_000, 15),
        (3, 5, 10_000, 6), (4, 5, 10_000, 20), (5, 6, 10_000, 7), (6, 7, 10_000, 9),
        (7, 8, 10_000, 11), (8, 9, 10_000, 14), (9, 10, 10_000, 18), (10, 11, 10_000, 6),
        (11, 12, 10_000, 8), (12, 13, 10_000, 10), (13, 14, 10_000, 7), (14, 15, 10_000, 12),
        (15, 16, 10_000, 9), (16, 17, 10_000, 6), (17, 18, 10_000, 8), (18, 19, 10_000, 11),
        (19, 20, 10_000, 14), (20, 21, 10_000, 9), (21, 22, 10_000, 7), (22, 23, 10_000, 6),
        (0, 6, 10_000, 25), (1, 8, 10_000, 22), (3, 12, 10_000, 30), (5, 15, 10_000, 27),
        (7, 17, 10_000, 19), (9, 19, 10_000, 28), (11, 21, 10_000, 24), (13, 22, 10_000, 31),
        (2, 10, 10_000, 35), (4, 14, 10_000, 32), (6, 18, 10_000, 29), (8, 20, 10_000, 26),
        (10, 23, 10_000, 21),
    )
    for u, v, bw, delay in edges:
        G.add_edge(
            u,
            v,
            bandwidth=float(bw),
            base_bandwidth=float(bw),
            delay=float(delay),
            base_delay=float(delay),
            link_type="wan_backbone",
            cable_system="GEANT2-Core",
            transit_cost=1.0,
            utilization=0.0,
            packet_loss=0.0,
            queuing_delay=0.0,
            burst_volatility=0.0,
            up=True,
        )
    return G


def build_nsfnet() -> nx.Graph:
    """Build the 14-node, 21-link NSFNET topology (retained strictly for quick sanity checks)."""
    G = nx.Graph(name="nsfnet")
    n_total = len(NSFNET_CITIES)
    for i, city in enumerate(NSFNET_CITIES):
        angle = (2.0 * math.pi * i) / n_total
        G.add_node(
            i,
            code=f"US-{city[:3].upper()}",
            label=city,
            role="backbone",
            country="US",
            x=float(0.5 + 0.36 * math.cos(angle)),
            y=float(0.5 + 0.36 * math.sin(angle)),
            is_edge_demand_node=True,
            cpu=0.35,
            buffer_occ=0.20,
            ingress_rate=0.30,
            egress_rate=0.30,
        )

    edges = (
        (0, 1, 1000, 11), (0, 3, 1000, 9), (0, 5, 1000, 29), (1, 2, 1000, 6),
        (1, 3, 1000, 12), (2, 6, 1000, 22), (3, 4, 1000, 7), (4, 5, 1000, 12),
        (4, 10, 1000, 26), (5, 7, 1000, 9), (6, 8, 1000, 9), (7, 8, 1000, 13),
        (7, 9, 1000, 4), (8, 12, 1000, 8), (9, 10, 1000, 5), (9, 13, 1000, 7),
        (10, 11, 1000, 4), (11, 12, 1000, 3), (11, 13, 1000, 4), (12, 13, 1000, 5),
        (6, 12, 1000, 18),
    )
    for u, v, bw, delay in edges:
        G.add_edge(
            u,
            v,
            bandwidth=float(bw),
            base_bandwidth=float(bw),
            delay=float(delay),
            base_delay=float(delay),
            link_type="wan_backbone",
            cable_system="NSFNET-Legacy",
            transit_cost=1.0,
            utilization=0.0,
            packet_loss=0.0,
            queuing_delay=0.0,
            burst_volatility=0.0,
            up=True,
        )
    return G


CLASSIC_FAULT_SCENARIOS: dict[str, FaultScenario] = {
    "core_corridor_cut": FaultScenario(
        name="core_corridor_cut",
        title="Central Backbone Corridor Cut",
        description="Cuts primary central transit link and degrades an adjacent cross-link.",
        degradations=(
            LinkDegradation(u=3, v=5, capacity_factor=0.0, extra_loss_pct=100.0),
            LinkDegradation(u=5, v=6, capacity_factor=0.35, extra_loss_pct=1.5, extra_delay_ms=10.0),
        ),
        load_multiplier=1.20,
    )
}
