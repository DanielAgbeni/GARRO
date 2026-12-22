"""West-Africa Subsea, IXPN & Carrier-Neutral Metro Interconnection Topology.

Grounded in public PeeringDB, IXPN, and Submarine Cable Map infrastructure data:
- Lagos Interconnection Core: MDXi Lekki (MainOne/Equinix), IXPN Lagos Core,
  Medallion/Digital Realty LOS1 (VI), Rack Centre (Ikeja), OADC Lekki (Equiano),
  ADC Eko Atlantic, Lagos Subsea CLS.
- Domestic Diversity & Regional Hubs: Qua Iboe 2Africa Landing (Akwa Ibom),
  Port Harcourt Metro, Ibadan & Benin Terrestrial Relays, Abuja IXPN/Medallion,
  Kano Northern Hub.
- West-Africa & Europe Subsea Gateways: MDXi Accra, MDXi Abidjan, Dakar Relay,
  Equinix LS1 (Lisbon), Equinix LD8 / LINX (London).
"""

from __future__ import annotations

import networkx as nx

from garro.topologies.schema import (
    FaultScenario,
    LinkDegradation,
    LinkSpec,
    NodeSpec,
)

WA_NODES: tuple[NodeSpec, ...] = (
    NodeSpec(0, "LOS-MDXI", "MDXi Lekki (MainOne/Equinix)", "colocation_dc", "NG", 0.44, 0.76, True),
    NodeSpec(1, "LOS-IXPN", "IXPN Lagos Peering Core", "ixp", "NG", 0.38, 0.68, False),
    NodeSpec(2, "LOS-MED", "Medallion / Digital Realty VI", "colocation_dc", "NG", 0.34, 0.76, True),
    NodeSpec(3, "LOS-RACK", "Rack Centre Ikeja", "colocation_dc", "NG", 0.36, 0.58, True),
    NodeSpec(4, "LOS-OADC", "OADC Lekki (Equiano Campus)", "colocation_dc", "NG", 0.50, 0.78, True),
    NodeSpec(5, "LOS-ADC", "Africa Data Centres Eko Atlantic", "colocation_dc", "NG", 0.30, 0.80, True),
    NodeSpec(6, "LOS-CLS", "Lagos Subsea CLS (MainOne/WACS)", "subsea_cls", "NG", 0.39, 0.86, False),
    NodeSpec(7, "QIB-CLS", "Qua Iboe 2Africa Landing (Akwa Ibom)", "subsea_cls", "NG", 0.66, 0.82, False),
    NodeSpec(8, "PHC-POP", "Port Harcourt South-South Hub", "metro_pop", "NG", 0.60, 0.72, True),
    NodeSpec(9, "IBA-POP", "Ibadan West Terrestrial Relay", "metro_pop", "NG", 0.38, 0.48, True),
    NodeSpec(10, "BEN-POP", "Benin / Asaba Southern Ring Relay", "metro_pop", "NG", 0.52, 0.62, False),
    NodeSpec(11, "ABV-IXPN", "Abuja Regional Hub & IXPN (Wuse 2)", "ixp", "NG", 0.54, 0.38, True),
    NodeSpec(12, "KAN-POP", "Kano Northern Enterprise Hub", "metro_pop", "NG", 0.58, 0.20, True),
    NodeSpec(13, "ACC-MDXI", "MDXi Appolonia (Accra)", "colocation_dc", "GH", 0.22, 0.78, True),
    NodeSpec(14, "ABJ-MDXI", "MDXi Abidjan", "colocation_dc", "CI", 0.13, 0.74, True),
    NodeSpec(15, "DKR-CLS", "Dakar Subsea Relay", "subsea_cls", "SN", 0.06, 0.54, False),
    NodeSpec(16, "LIS-EQX", "Equinix LS1 (Lisbon Gateway)", "europe_hub", "PT", 0.14, 0.22, True),
    NodeSpec(17, "LON-EQX", "Equinix LD8 / LINX (London Gateway)", "europe_hub", "GB", 0.26, 0.10, True),
)

WA_LINKS: tuple[LinkSpec, ...] = (
    # IXPN Lagos Carrier-Neutral Local Peering Fabric (0 USD transit cost, sub-2ms)
    LinkSpec(0, 1, 20_000.0, 0.9, "ixpn_peering", "IXPN-Lagos", 0.0),
    LinkSpec(2, 1, 20_000.0, 0.8, "ixpn_peering", "IXPN-Lagos", 0.0),
    LinkSpec(3, 1, 20_000.0, 1.1, "ixpn_peering", "IXPN-Lagos", 0.0),
    LinkSpec(4, 1, 15_000.0, 1.0, "ixpn_peering", "IXPN-Lagos", 0.0),
    LinkSpec(5, 1, 15_000.0, 0.9, "ixpn_peering", "IXPN-Lagos", 0.0),
    # Lagos Direct Metro Dark-Fiber & Equinix Fabric Cross-Connects
    LinkSpec(0, 4, 25_000.0, 0.7, "metro_fiber", "Lekki-DCI-Ring", 0.4),
    LinkSpec(0, 2, 20_000.0, 1.3, "metro_fiber", "Equinix-Lagos-Metro", 0.5),
    LinkSpec(2, 5, 15_000.0, 0.8, "metro_fiber", "VI-Eko-Ring", 0.4),
    LinkSpec(2, 3, 15_000.0, 1.5, "metro_fiber", "Lagos-Mainland-Ring", 0.5),
    LinkSpec(0, 6, 30_000.0, 0.8, "metro_fiber", "MainOne-CLS-Tie", 0.3),
    LinkSpec(2, 6, 25_000.0, 0.9, "metro_fiber", "VI-CLS-Tie", 0.3),
    # Nigerian Domestic Terrestrial Dual-Corridor Backhauls (West & East Rings)
    LinkSpec(3, 9, 10_000.0, 2.8, "domestic_backhaul", "NG-West-Corridor", 1.6),
    LinkSpec(9, 11, 10_000.0, 7.5, "domestic_backhaul", "NG-West-Corridor", 1.8),
    LinkSpec(0, 10, 10_000.0, 4.6, "domestic_backhaul", "NG-South-600km-Ring", 1.5),
    LinkSpec(10, 8, 10_000.0, 4.2, "domestic_backhaul", "NG-South-600km-Ring", 1.5),
    LinkSpec(10, 11, 10_000.0, 6.4, "domestic_backhaul", "NG-Central-Corridor", 1.8),
    LinkSpec(8, 7, 20_000.0, 2.4, "domestic_backhaul", "QuaIboe-PHC-Backhaul", 1.2),
    LinkSpec(8, 11, 10_000.0, 7.8, "domestic_backhaul", "NG-East-Corridor", 1.8),
    LinkSpec(11, 12, 12_000.0, 6.5, "domestic_backhaul", "NG-North-Backhaul", 2.0),
    LinkSpec(9, 12, 12_000.0, 9.8, "domestic_backhaul", "NG-WestNorth-Ring", 1.9),
    # West African Regional Coastal Subsea Segments
    LinkSpec(6, 13, 20_000.0, 6.8, "subsea_cable", "MainOne-WestAfrica", 4.5),
    LinkSpec(13, 14, 20_000.0, 7.2, "subsea_cable", "MainOne-WestAfrica", 4.5),
    LinkSpec(14, 15, 20_000.0, 16.5, "subsea_cable", "MainOne-WestAfrica", 5.5),
    LinkSpec(13, 15, 25_000.0, 19.0, "subsea_cable", "ACE-2Africa-WestCoast", 5.0),
    LinkSpec(4, 7, 25_000.0, 5.5, "subsea_cable", "2Africa-Bight-Segment", 3.5),
    LinkSpec(7, 13, 25_000.0, 9.2, "subsea_cable", "2Africa-WestAfrica", 4.2),
    # International Subsea Trunks to Lisbon & London (~42-52ms one-way => ~85-105ms RTT)
    LinkSpec(15, 16, 20_000.0, 24.0, "subsea_cable", "MainOne-Subsea", 9.5),
    LinkSpec(6, 17, 20_000.0, 47.5, "subsea_cable", "WACS-Subsea", 11.5),
    LinkSpec(4, 16, 30_000.0, 44.0, "subsea_cable", "Equiano-Subsea", 10.0),
    LinkSpec(7, 16, 30_000.0, 46.5, "subsea_cable", "2Africa-Subsea", 8.8),
    LinkSpec(13, 17, 20_000.0, 48.0, "subsea_cable", "2Africa-Atlantic", 10.5),
    # European Inter-Gateway DCI (Lisbon <-> London)
    LinkSpec(16, 17, 40_000.0, 12.5, "wan_backbone", "EU-Equinix-Fabric", 2.2),
)

WA_FAULT_SCENARIOS: dict[str, FaultScenario] = {
    "march_2024_subsea_cut": FaultScenario(
        name="march_2024_subsea_cut",
        title="March 2024 Multi-Cable Subsea Fault (MainOne Cut + WACS Brownout)",
        description=(
            "Simulates simultaneous Abidjan-Dakar MainOne subsea cut and severe WACS "
            "Lagos-London brownout, requiring rapid shift onto Equiano, 2Africa (via "
            "Qua Iboe), and local IXPN peering caches."
        ),
        degradations=(
            LinkDegradation(u=14, v=15, capacity_factor=0.0, extra_loss_pct=100.0),
            LinkDegradation(u=6, v=17, capacity_factor=0.22, extra_loss_pct=3.5, extra_delay_ms=18.0),
            LinkDegradation(u=13, v=14, capacity_factor=0.35, extra_loss_pct=1.5, extra_delay_ms=8.0),
        ),
        load_multiplier=1.15,
    ),
    "lagos_abuja_fiber_cut": FaultScenario(
        name="lagos_abuja_fiber_cut",
        title="Domestic West-Corridor Fiber Cut (Ibadan-Abuja + Benin Brownout)",
        description=(
            "Simulates road-construction terrestrial fiber cut on the Ibadan-Abuja "
            "corridor plus partial degradation on Benin-Abuja, forcing traffic through "
            "the Port Harcourt / Qua Iboe Eastern ring."
        ),
        degradations=(
            LinkDegradation(u=9, v=11, capacity_factor=0.0, extra_loss_pct=100.0),
            LinkDegradation(u=10, v=11, capacity_factor=0.40, extra_loss_pct=1.2, extra_delay_ms=6.0),
        ),
        load_multiplier=1.10,
    ),
    "ixpn_fintech_flash_crowd": FaultScenario(
        name="ixpn_fintech_flash_crowd",
        title="Lagos Fintech & Live-CDN Peak Surge",
        description=(
            "Simulates 1.55x domestic payment + live-streaming microbursts across Lagos "
            "colocation DCs and IXPN fabric while international links remain healthy."
        ),
        degradations=(),
        load_multiplier=1.55,
    ),
}


def build_wa_interconnect() -> nx.Graph:
    """Build a fresh NetworkX graph of the West-Africa Interconnection topology."""
    G = nx.Graph(name="wa_interconnect")
    for node in WA_NODES:
        G.add_node(
            node.node_id,
            code=node.code,
            label=node.label,
            role=node.role,
            country=node.country,
            x=node.x,
            y=node.y,
            is_edge_demand_node=node.is_edge_demand_node,
            cpu=0.35,
            buffer_occ=0.20,
            ingress_rate=0.30,
            egress_rate=0.30,
        )

    for link in WA_LINKS:
        G.add_edge(
            link.u,
            link.v,
            bandwidth=float(link.capacity_mbps),
            base_bandwidth=float(link.capacity_mbps),
            delay=float(link.delay_ms),
            base_delay=float(link.delay_ms),
            link_type=link.link_type,
            cable_system=link.cable_system,
            transit_cost=float(link.transit_cost_usd_per_gbps),
            utilization=0.0,
            packet_loss=0.0,
            queuing_delay=0.0,
            burst_volatility=0.0,
            up=True,
        )
    return G
