"""Topology registry and fault scenario lookup for GARRO v2."""

from __future__ import annotations

import networkx as nx

from garro.topologies.classic import (
    CLASSIC_FAULT_SCENARIOS,
    build_geant2,
    build_nsfnet,
)
from garro.topologies.leaf_spine import (
    build_cloud_leaf_spine,
    get_leaf_spine_fault_scenarios,
)
from garro.topologies.schema import (
    FaultScenario,
    LinkDegradation,
    LinkSpec,
    NodeSpec,
)
from garro.topologies.wa_interconnect import (
    WA_FAULT_SCENARIOS,
    build_wa_interconnect,
)

SUPPORTED_TOPOLOGIES: tuple[str, ...] = (
    "wa_interconnect",
    "cloud_leaf_spine",
    "geant2",
    "nsfnet",
)


def build_topology(name: str, leaf_spine_k: int = 4) -> nx.Graph:
    """Instantiate a fresh NetworkX topology graph by name."""
    key = name.strip().lower()
    if key == "wa_interconnect":
        return build_wa_interconnect()
    if key == "cloud_leaf_spine":
        return build_cloud_leaf_spine(k=leaf_spine_k)
    if key == "geant2":
        return build_geant2()
    if key == "nsfnet":
        return build_nsfnet()
    valid = ", ".join(SUPPORTED_TOPOLOGIES)
    raise ValueError(f"Unknown topology '{name}'. Supported topologies: {valid}")


def get_fault_scenarios(name: str, leaf_spine_k: int = 4) -> dict[str, FaultScenario]:
    """Return built-in fault/surge stress scenarios for a given topology."""
    key = name.strip().lower()
    if key == "wa_interconnect":
        return dict(WA_FAULT_SCENARIOS)
    if key == "cloud_leaf_spine":
        return get_leaf_spine_fault_scenarios(k=leaf_spine_k)
    if key in ("geant2", "nsfnet"):
        return dict(CLASSIC_FAULT_SCENARIOS)
    raise ValueError(f"Unknown topology '{name}'")


__all__ = [
    "FaultScenario",
    "LinkDegradation",
    "LinkSpec",
    "NodeSpec",
    "SUPPORTED_TOPOLOGIES",
    "build_topology",
    "get_fault_scenarios",
]
