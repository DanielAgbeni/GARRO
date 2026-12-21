"""Immutable topology and fault scenario specifications for GARRO v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

NodeRole = Literal[
    "ixp",
    "colocation_dc",
    "subsea_cls",
    "metro_pop",
    "europe_hub",
    "spine",
    "agg",
    "leaf",
    "backbone",
]

LinkCategory = Literal[
    "ixpn_peering",
    "metro_fiber",
    "domestic_backhaul",
    "subsea_cable",
    "dcn_fabric",
    "wan_backbone",
]


@dataclass(frozen=True)
class NodeSpec:
    """Immutable specification of a switch, router, IXP fabric, or PoP."""

    node_id: int
    code: str
    label: str
    role: NodeRole
    country: str
    x: float
    y: float
    is_edge_demand_node: bool = True


@dataclass(frozen=True)
class LinkSpec:
    """Immutable specification of a physical or virtual interconnection link."""

    u: int
    v: int
    capacity_mbps: float
    delay_ms: float
    link_type: LinkCategory
    cable_system: str
    transit_cost_usd_per_gbps: float = 0.0


@dataclass(frozen=True)
class LinkDegradation:
    """Immutable fault modifier applied to link (u, v)."""

    u: int
    v: int
    capacity_factor: float  # 0.0 = hard fiber/cable cut; (0, 1) = partial brownout
    extra_loss_pct: float = 0.0
    extra_delay_ms: float = 0.0


@dataclass(frozen=True)
class FaultScenario:
    """Named operational fault or surge scenario for stress testing and NOC demos."""

    name: str
    title: str
    description: str
    degradations: tuple[LinkDegradation, ...]
    load_multiplier: float = 1.0
