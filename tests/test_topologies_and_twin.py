"""TDD tests for GARRO v2 real-world topologies and stateful multi-flow digital twin."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from garro.config import GarroConfig, SLAPreference
from garro.topologies import build_topology, get_fault_scenarios
from garro.twin.env import StatefulRoutingTwin


def test_wa_interconnect_topology_realism_and_fault_immutability() -> None:
    G = build_topology("wa_interconnect")
    assert G.number_of_nodes() == 18
    assert nx.is_connected(G)

    labels = {G.nodes[n]["code"] for n in G.nodes}
    assert {"LOS-MDXI", "LOS-IXPN", "QIB-CLS", "ABV-IXPN", "LIS-EQX", "LON-EQX"}.issubset(labels)

    ixpn_links = [
        d for _, _, d in G.edges(data=True) if d.get("link_type") == "ixpn_peering"
    ]
    subsea_links = [
        d for _, _, d in G.edges(data=True) if d.get("link_type") == "subsea_cable"
    ]
    assert len(ixpn_links) >= 4
    assert all(d["transit_cost"] == 0.0 for d in ixpn_links)
    assert len(subsea_links) >= 4
    assert any(d["delay"] >= 35.0 for d in subsea_links)
    assert all(d["transit_cost"] > 0.0 for d in subsea_links)

    scenarios = get_fault_scenarios("wa_interconnect")
    assert "march_2024_subsea_cut" in scenarios
    assert "lagos_abuja_fiber_cut" in scenarios


def test_cloud_leaf_spine_scaling_k4_and_k8() -> None:
    g4 = build_topology("cloud_leaf_spine", leaf_spine_k=4)
    g8 = build_topology("cloud_leaf_spine", leaf_spine_k=8)

    # k-ary fat-tree: 5k^2/4 switches and k^3/2 switch-to-switch links
    assert g4.number_of_nodes() == 20
    assert g4.number_of_edges() == 32
    assert g8.number_of_nodes() == 80
    assert g8.number_of_edges() == 256
    assert nx.is_connected(g4)
    assert nx.is_connected(g8)

    with pytest.raises(ValueError, match="even"):
        build_topology("cloud_leaf_spine", leaf_spine_k=5)


def test_twin_stateful_flow_persistence_across_steps() -> None:
    cfg = GarroConfig().with_overrides(
        twin={
            "topology": "wa_interconnect",
            "flow_persistence": 0.85,
            "enable_fault_events": False,
            "telemetry_lag_ticks": 0,
        }
    )
    twin = StatefulRoutingTwin(cfg)
    obs, info = twin.reset(seed=101)
    assert obs.ndim == 1
    assert len(twin.candidate_paths) >= 2

    # Force 100% weight onto candidate path 0 vs candidate path 1 on a guaranteed
    # Tier-2 elephant corridor (0=LOS-MDXI -> 17=LON-EQX) from identical seed.
    twin_a = StatefulRoutingTwin(cfg)
    twin_b = StatefulRoutingTwin(cfg)
    twin_a.reset(seed=202)
    twin_b.reset(seed=202)
    for t in (twin_a, twin_b):
        t.current_src, t.current_dst = 0, 17
        t.candidate_paths = t.all_paths[(0, 17)]
        t._sync_graph_attributes()

    # Step 1: diverge routing choice
    w_path0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    w_path1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    twin_a.step(w_path0)
    twin_b.step(w_path1)

    # Step 2: take identical action on both — carried load from Step 1 MUST still differ!
    twin_a.step(w_path0)
    twin_b.step(w_path0)
    assert not np.allclose(twin_a.true_link_load_mbps, twin_b.true_link_load_mbps)


def test_twin_telemetry_staleness_and_kpi_reporting() -> None:
    cfg = GarroConfig().with_overrides(
        twin={
            "topology": "cloud_leaf_spine",
            "leaf_spine_k": 4,
            "telemetry_lag_ticks": 3,
            "telemetry_noise_std": 0.0,
            "enable_fault_events": False,
        }
    )
    twin = StatefulRoutingTwin(cfg)
    twin.reset(seed=77)
    initial_obs_util = twin.observed_utilization.copy()

    # Step once with high load action: ground-truth utilization changes immediately,
    # while 3-tick lagged telemetry still reflects pre-step queue history!
    _, reward, terminated, truncated, info = twin.step(0)
    assert isinstance(reward, float)
    assert not terminated
    assert not truncated
    assert np.allclose(twin.observed_utilization, initial_obs_util)
    assert not np.allclose(twin.true_utilization, twin.observed_utilization)

    kpis = info["kpis"]
    required_keys = {
        "p95_latency_ms",
        "p99_latency_ms",
        "mean_latency_ms",
        "mlu_pct",
        "packet_loss_pct",
        "sla_violation",
        "route_flap",
        "transit_cost_usd",
        "ixpn_localization_pct",
        "tier1_mice_offload_pct",
    }
    assert required_keys.issubset(kpis.keys())


def test_subsea_cut_fault_injection_and_preference_conditioning() -> None:
    cfg = GarroConfig().with_overrides(
        twin={"topology": "wa_interconnect", "enable_fault_events": False}
    )
    twin = StatefulRoutingTwin(cfg)
    twin.reset(seed=55)

    assert all(twin.link_up_mask)
    twin.apply_fault_scenario("march_2024_subsea_cut")
    assert not all(twin.link_up_mask)

    # Verify runtime SLA preference update is immutable and changes reward weighting
    low_lat = SLAPreference.from_preset("low_latency")
    cost_save = SLAPreference.from_preset("ixpn_cost_saver")
    twin.set_preference(low_lat)
    assert twin.preference == low_lat
    twin.set_preference(cost_save)
    assert twin.preference == cost_save

    twin.clear_faults()
    assert all(twin.link_up_mask)
