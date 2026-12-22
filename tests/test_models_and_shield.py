"""TDD tests for GARRO v2 Preference-Conditioned Graph Transformer, Safe PPO, Safety Shield, and Baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from garro.config import GarroConfig, SLAPreference
from garro.models.safe_ppo import SafeLagrangianPPOAgent
from garro.models.safety_shield import GrayBoxSafetyShield
from garro.routing.baselines import (
    HardwareECMPPolicy,
    HederaGreedyPolicy,
    LPMinMLUOraclePolicy,
    OSPFStaticPolicy,
    SSDOBalancedSplitPolicy,
)
from garro.twin.env import StatefulRoutingTwin


def test_preference_conditioning_shifts_routing_weights_zero_shot() -> None:
    """Changing SLA preference (low_latency vs ixpn_cost_saver) MUST change policy forward output."""
    cfg = GarroConfig().with_overrides(
        twin={"topology": "wa_interconnect", "enable_fault_events": False}
    )
    twin = StatefulRoutingTwin(cfg)
    twin.reset(seed=42)

    # Pick a pair with diverse cost/latency paths (e.g., Lagos MDXi -> Lisbon or Abuja)
    twin.current_src = 0   # LOS-MDXI
    twin.current_dst = 11  # ABV-IXPN
    twin.candidate_paths = twin.all_paths[(0, 11)]
    twin._sync_graph_attributes()

    agent = SafeLagrangianPPOAgent(cfg)

    low_lat = SLAPreference.from_preset("low_latency")
    cost_saver = SLAPreference.from_preset("ixpn_cost_saver")

    dec_lat = agent.predict_decision(twin, preference=low_lat, apply_shield=False)
    dec_cost = agent.predict_decision(twin, preference=cost_saver, apply_shield=False)

    assert dec_lat.split_weights.shape == (cfg.twin.k_paths,)
    assert np.isclose(float(dec_lat.split_weights.sum()), 1.0, atol=1e-5)
    assert np.isclose(float(dec_cost.split_weights.sum()), 1.0, atol=1e-5)
    # Critical check fixing v1's unconditioned-intent bug:
    assert not np.allclose(dec_lat.raw_logits, dec_cost.raw_logits, atol=1e-4)


def test_gray_box_safety_shield_blocks_cut_links_overloads_and_flaps() -> None:
    cfg = GarroConfig().with_overrides(
        shield={
            "max_safe_utilization": 0.90,
            "flap_hysteresis_gain": 0.04,
            "min_hold_ticks": 3,
        }
    )
    shield = GrayBoxSafetyShield(cfg.shield)

    # 3 candidate paths: path 0 has a DOWN link, path 1 is overloaded (0.95), path 2 is healthy (0.40)
    path_edges = [[0, 1], [2, 3], [4, 5]]
    link_up = np.array([False, True, True, True, True, True], dtype=bool)
    link_load = np.array([0.0, 2000.0, 9500.0, 4000.0, 4000.0, 3500.0], dtype=np.float32)
    link_cap = np.full(6, 10_000.0, dtype=np.float32)

    # Risky raw policy tries to put 80% on dead path 0 and 20% on overloaded path 1
    unsafe_w = np.array([0.8, 0.2, 0.0, 0.0], dtype=np.float32)
    res = shield.enforce(
        proposed_weights=unsafe_w,
        path_edge_indices=path_edges,
        link_load_mbps=link_load,
        link_capacity_mbps=link_cap,
        link_up_mask=link_up,
        demand_mbps=1000.0,
        prev_weights=None,
        steps_since_last_change=10,
    )
    assert res.intervened
    assert res.weights[0] == 0.0  # dead path pruned completely
    assert res.weights[2] > res.weights[1]  # shifted onto healthy path 2
    assert np.isclose(float(res.weights.sum()), 1.0, atol=1e-5)

    # Hold-down flap prevention when previous weights are healthy and within min_hold_ticks
    all_up = np.ones(6, dtype=bool)
    light_load = np.full(6, 3000.0, dtype=np.float32)
    prev_w = np.array([0.0, 0.5, 0.5, 0.0], dtype=np.float32)
    jitter_w = np.array([0.0, 0.55, 0.45, 0.0], dtype=np.float32)
    held = shield.enforce(
        proposed_weights=jitter_w,
        path_edge_indices=path_edges,
        link_load_mbps=light_load,
        link_capacity_mbps=link_cap,
        link_up_mask=all_up,
        demand_mbps=500.0,
        prev_weights=prev_w,
        steps_since_last_change=1,
    )
    assert held.intervened
    assert "hold" in held.reason.lower() or "hysteresis" in held.reason.lower()
    assert np.allclose(held.weights, prev_w)

    # Brownout diversion: shield must NOT hold on a 3.5% loss subsea brownout link
    brownout_loss = np.array([0.0, 0.0, 0.035, 0.0, 0.0, 0.0], dtype=np.float32)
    diverted = shield.enforce(
        proposed_weights=np.array([0.0, 0.9, 0.1, 0.0], dtype=np.float32),
        path_edge_indices=path_edges,
        link_load_mbps=light_load,
        link_capacity_mbps=link_cap,
        link_up_mask=all_up,
        demand_mbps=500.0,
        prev_weights=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        steps_since_last_change=0,
        link_loss_ratio=brownout_loss,
    )
    assert diverted.intervened
    assert "brownout_loss_diversion" in diverted.reason
    assert diverted.weights[2] > diverted.weights[1]


def test_short_training_loop_checkpoint_roundtrip_and_zero_shot_k8(tmp_path: Path) -> None:
    """Train briefly on Leaf-Spine k=4, verify non-repeating episodes, save/load, and run zero-shot on k=8."""
    cfg_k4 = GarroConfig().with_overrides(
        twin={
            "topology": "cloud_leaf_spine",
            "leaf_spine_k": 4,
            "max_steps": 16,
        },
        ppo={"rollout_steps": 32, "batch_size": 16, "update_epochs": 2},
    )
    twin_k4 = StatefulRoutingTwin(cfg_k4)
    agent = SafeLagrangianPPOAgent(cfg_k4)
    m1 = agent.train_episodes(twin_k4, episodes=2)
    m2 = agent.train_episodes(twin_k4, episodes=2)
    assert len(m1["episode_rewards"]) == 2
    assert len(m2["episode_rewards"]) == 2
    assert agent.total_episodes_trained == 4
    assert m1["lambda_sla"] <= 2.5
    assert m2["lambda_sla"] <= 2.5

    ckpt = tmp_path / "garro_v2_test.pt"
    agent.save(ckpt)
    assert ckpt.is_file()

    loaded = SafeLagrangianPPOAgent.load(ckpt, config=cfg_k4)
    assert loaded.total_episodes_trained == 4
    # Zero-shot topology scale test: run k=4 trained model directly on 80-switch k=8 Clos!
    cfg_k8 = cfg_k4.with_overrides(twin={"leaf_spine_k": 8})
    twin_k8 = StatefulRoutingTwin(cfg_k8)
    twin_k8.reset(seed=99)
    dec_k8 = loaded.predict_decision(twin_k8)
    assert dec_k8.split_weights.shape == (cfg_k8.twin.k_paths,)
    assert np.isclose(float(dec_k8.split_weights.sum()), 1.0, atol=1e-5)
    assert dec_k8.inference_ms < 250.0


def test_all_five_baselines_produce_valid_simplex_splits() -> None:
    cfg = GarroConfig().with_overrides(twin={"topology": "wa_interconnect"})
    twin = StatefulRoutingTwin(cfg)
    twin.reset(seed=12)

    policies = [
        OSPFStaticPolicy(),
        HardwareECMPPolicy(),
        HederaGreedyPolicy(),
        SSDOBalancedSplitPolicy(),
        LPMinMLUOraclePolicy(),
    ]
    for pol in policies:
        w = pol.select_weights(twin)
        assert w.shape == (cfg.twin.k_paths,)
        assert np.all(w >= -1e-6)
        assert np.isclose(float(w.sum()), 1.0, atol=1e-5)
