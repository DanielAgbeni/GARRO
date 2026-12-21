"""Thread-safe Multi-Policy NOC Studio Session (Autonomous, Shadow Advisor & Trace Replay)."""

from __future__ import annotations

import threading
from typing import Any, Literal

import numpy as np

from garro.config import GarroConfig, SLAPreference
from garro.models.safe_ppo import PolicyDecision, SafeLagrangianPPOAgent
from garro.routing.baselines import (
    HardwareECMPPolicy,
    HederaGreedyPolicy,
    OSPFStaticPolicy,
    RoutingPolicy,
    SSDOBalancedSplitPolicy,
)
from garro.sdn.group_table import compile_openflow_group_plan
from garro.topologies import get_fault_scenarios
from garro.twin.env import StatefulRoutingTwin

StudioMode = Literal["autonomous", "advisor"]

STUDIO_POLICIES: tuple[str, ...] = (
    "GARRO-v2",
    "OSPF",
    "ECMP",
    "Hedera",
    "SSDO-NSDI26",
)


class NOCStudioSession:
    """Synchronized multi-policy digital twin & human-in-the-loop NOC controller session."""

    def __init__(
        self,
        config: GarroConfig | None = None,
        agent: SafeLagrangianPPOAgent | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.cfg = (config or GarroConfig()).with_overrides(
            twin={"enable_fault_events": False}
        )
        self.agent = agent or SafeLagrangianPPOAgent(self.cfg)
        self.mode: StudioMode = "autonomous"
        self.preference: SLAPreference = self.cfg.preference.normalized()
        self.intent_text: str = "balanced"

        self.baselines: dict[str, RoutingPolicy] = {
            "OSPF": OSPFStaticPolicy(),
            "ECMP": HardwareECMPPolicy(),
            "Hedera": HederaGreedyPolicy(),
            "SSDO-NSDI26": SSDOBalancedSplitPolicy(),
        }

        self.twins: dict[str, StatefulRoutingTwin] = {}
        self.cum_kpis: dict[str, dict[str, float]] = {}
        self.tick_count: int = 0
        self.pending_recommendation: dict[str, Any] | None = None
        self.last_decision_payload: dict[str, Any] = {}
        self._init_twins()

    def _init_twins(self) -> None:
        self.twins = {name: StatefulRoutingTwin(self.cfg) for name in STUDIO_POLICIES}
        self.cum_kpis = {
            name: {
                "p99_latency_ms": 0.0,
                "mean_latency_ms": 0.0,
                "mlu_pct": 0.0,
                "packet_loss_pct": 0.0,
                "sla_violation": 0.0,
                "route_flaps": 0.0,
                "transit_cost_usd": 0.0,
                "ixpn_localization_pct": 100.0,
                "n": 0.0,
            }
            for name in STUDIO_POLICIES
        }
        for twin in self.twins.values():
            twin.reset(seed=self.cfg.seed, options={"preference": self.preference})
        self.tick_count = 0
        self.pending_recommendation = None
        self.last_decision_payload = {}

    def switch_topology(self, topology: str, leaf_spine_k: int = 4) -> dict[str, Any]:
        with self._lock:
            self.cfg = self.cfg.with_overrides(
                twin={
                    "topology": topology,
                    "leaf_spine_k": leaf_spine_k,
                    "enable_fault_events": False,
                }
            )
            self._init_twins()
            return self.topology_metadata()

    def set_mode(self, mode: StudioMode) -> StudioMode:
        with self._lock:
            self.mode = mode
            if mode == "autonomous":
                self.pending_recommendation = None
            return self.mode

    def set_preference(self, pref: SLAPreference, intent_text: str = "") -> SLAPreference:
        with self._lock:
            self.preference = pref.normalized()
            if intent_text:
                self.intent_text = intent_text
            for twin in self.twins.values():
                twin.set_preference(self.preference)
            return self.preference

    def apply_fault(self, scenario_name: str) -> str:
        with self._lock:
            for twin in self.twins.values():
                twin.apply_fault_scenario(scenario_name)
            return scenario_name

    def clear_faults(self) -> None:
        with self._lock:
            for twin in self.twins.values():
                twin.clear_faults()

    def toggle_link(self, u: int, v: int) -> bool:
        with self._lock:
            new_state = True
            for twin in self.twins.values():
                new_state = twin.toggle_link_cut(u, v)
            return new_state

    def approve_pending(self) -> bool:
        with self._lock:
            if self.pending_recommendation is None:
                return False
            pair = tuple(self.pending_recommendation["pair"])
            weights = np.array(self.pending_recommendation["proposed_weights"], dtype=np.float32)
            garro_twin = self.twins["GARRO-v2"]
            garro_twin.active_splits[(int(pair[0]), int(pair[1]))] = weights
            garro_twin.last_change_step[(int(pair[0]), int(pair[1]))] = garro_twin.step_count
            self.pending_recommendation = None
            return True

    def reject_pending(self) -> bool:
        with self._lock:
            had = self.pending_recommendation is not None
            self.pending_recommendation = None
            return had

    def topology_metadata(self) -> dict[str, Any]:
        with self._lock:
            gt = self.twins["GARRO-v2"]
            nodes = [
                {
                    "id": nid,
                    "code": gt.G.nodes[nid]["code"],
                    "label": gt.G.nodes[nid]["label"],
                    "role": gt.G.nodes[nid]["role"],
                    "country": gt.G.nodes[nid]["country"],
                    "x": gt.G.nodes[nid]["x"],
                    "y": gt.G.nodes[nid]["y"],
                }
                for nid in gt.nodes
            ]
            edges = [
                {
                    "index": idx,
                    "u": u,
                    "v": v,
                    "capacity_mbps": float(gt.base_capacity_mbps[idx]),
                    "delay_ms": float(gt.base_delay_ms[idx]),
                    "link_type": gt.G.edges[u, v].get("link_type", "wan"),
                    "cable_system": gt.G.edges[u, v].get("cable_system", ""),
                    "transit_cost": float(gt.transit_cost_per_gbps[idx]),
                }
                for idx, (u, v) in enumerate(gt.edges_list)
            ]
            scenarios = {
                k: {"title": v.title, "description": v.description}
                for k, v in get_fault_scenarios(
                    self.cfg.twin.topology, leaf_spine_k=self.cfg.twin.leaf_spine_k
                ).items()
            }
            return {
                "topology": self.cfg.twin.topology,
                "leaf_spine_k": self.cfg.twin.leaf_spine_k,
                "num_nodes": gt.num_nodes,
                "num_edges": gt.num_edges,
                "mode": self.mode,
                "nodes": nodes,
                "edges": edges,
                "fault_scenarios": scenarios,
                "policies": list(STUDIO_POLICIES),
            }

    def step_ticks(self, steps: int = 1) -> dict[str, Any]:
        with self._lock:
            n_ticks = max(1, min(int(steps), 25))
            latest_decision: PolicyDecision | None = None

            for _ in range(n_ticks):
                self.tick_count += 1
                gt = self.twins["GARRO-v2"]
                src_before, dst_before = gt.current_src, gt.current_dst
                demand_before = gt.current_demand_mbps

                dec = self.agent.predict_decision(
                    gt, preference=self.preference, apply_shield=True
                )
                latest_decision = dec

                if self.mode == "advisor":
                    # Stage recommendation for human NOC approval; hold existing weights meanwhile
                    cur_w = gt.active_splits.get(
                        (src_before, dst_before),
                        gt.ecmp_weights_map[(src_before, dst_before)],
                    )
                    exec_garro_w = cur_w.copy()
                    self.pending_recommendation = {
                        "tick": self.tick_count,
                        "pair": [src_before, dst_before],
                        "src_code": gt.G.nodes[src_before]["code"],
                        "dst_code": gt.G.nodes[dst_before]["code"],
                        "demand_mbps": round(demand_before, 1),
                        "current_weights": [round(float(x), 3) for x in cur_w],
                        "proposed_weights": [round(float(x), 3) for x in dec.split_weights],
                        "shield_reason": dec.shield_reason,
                        "projected_mlu_pct": round(dec.projected_mlu * 100.0, 1),
                    }
                else:
                    exec_garro_w = dec.split_weights

                for name in STUDIO_POLICIES:
                    twin = self.twins[name]
                    if name == "GARRO-v2":
                        w = exec_garro_w
                    else:
                        w = self.baselines[name].select_weights(twin)

                    _, _, terminated, _, info = twin.step(w)
                    kpis = info["kpis"]
                    acc = self.cum_kpis[name]
                    acc["n"] += 1.0
                    for field in (
                        "p99_latency_ms",
                        "mean_latency_ms",
                        "mlu_pct",
                        "packet_loss_pct",
                        "sla_violation",
                        "transit_cost_usd",
                        "ixpn_localization_pct",
                    ):
                        acc[field] += float(kpis[field])
                    acc["route_flaps"] += float(kpis["route_flap"])

                    if terminated:
                        active_fault = twin.active_fault_name
                        twin.reset(
                            seed=self.cfg.seed + self.tick_count,
                            options={"preference": self.preference, "keep_faults": True},
                        )
                        if active_fault:
                            twin.apply_fault_scenario(active_fault)

                if latest_decision is not None:
                    of_plan = compile_openflow_group_plan(
                        group_id=100 + (src_before * 32 + dst_before) % 800,
                        src_node=src_before,
                        dst_node=dst_before,
                        candidate_paths=latest_decision.candidate_paths,
                        split_weights=latest_decision.split_weights,
                    )
                    self.last_decision_payload = {
                        "src": src_before,
                        "dst": dst_before,
                        "src_code": gt.G.nodes[src_before]["code"],
                        "dst_code": gt.G.nodes[dst_before]["code"],
                        "demand_mbps": round(demand_before, 1),
                        "split_weights": [round(float(x), 3) for x in latest_decision.split_weights],
                        "neural_probs": [round(float(x), 3) for x in latest_decision.neural_probs],
                        "shield_intervened": latest_decision.shield_intervened,
                        "shield_reason": latest_decision.shield_reason,
                        "inference_ms": round(latest_decision.inference_ms, 2),
                        "candidate_paths": [
                            [gt.G.nodes[n]["code"] for n in p]
                            for p in latest_decision.candidate_paths
                        ],
                        "candidate_node_ids": latest_decision.candidate_paths,
                        "openflow_group_plan": of_plan.to_dict(),
                    }

            return self.snapshot_state()

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            gt = self.twins["GARRO-v2"]
            kpi_summary: dict[str, dict[str, float]] = {}
            link_states: dict[str, list[dict[str, Any]]] = {}

            for name, twin in self.twins.items():
                acc = self.cum_kpis[name]
                denom = max(acc["n"], 1.0)
                kpi_summary[name] = {
                    "mean_latency_ms": round(acc["mean_latency_ms"] / denom, 2),
                    "p99_latency_ms": round(acc["p99_latency_ms"] / denom, 2),
                    "mlu_pct": round(acc["mlu_pct"] / denom, 1),
                    "packet_loss_pct": round(acc["packet_loss_pct"] / denom, 3),
                    "sla_violation_pct": round((acc["sla_violation"] / denom) * 100.0, 1),
                    "route_flaps": int(acc["route_flaps"]),
                    "transit_cost_usd": round(acc["transit_cost_usd"] / denom, 2),
                    "ixpn_localization_pct": round(acc["ixpn_localization_pct"] / denom, 1),
                }
                link_states[name] = [
                    {
                        "u": u,
                        "v": v,
                        "utilization_pct": round(float(twin.true_utilization[i]) * 100.0, 1),
                        "loss_pct": round(float(twin.true_packet_loss[i]) * 100.0, 2),
                        "up": bool(twin.link_up_mask[i]),
                    }
                    for i, (u, v) in enumerate(twin.edges_list)
                ]

            return {
                "tick": self.tick_count,
                "topology": self.cfg.twin.topology,
                "mode": self.mode,
                "active_fault": gt.active_fault_name,
                "intent": self.intent_text,
                "preference": self.preference.model_dump(),
                "kpis": kpi_summary,
                "links": link_states,
                "decision": self.last_decision_payload,
                "pending_recommendation": self.pending_recommendation,
            }
