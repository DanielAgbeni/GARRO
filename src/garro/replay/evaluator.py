"""Synchronized Multi-Policy Benchmark Runner & NOC What-If Telemetry Replay Auditor."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from garro.config import GarroConfig, SLAPreference
from garro.models.safe_ppo import SafeLagrangianPPOAgent
from garro.replay.trace_loader import TelemetryTrace
from garro.routing.baselines import (
    HardwareECMPPolicy,
    HederaGreedyPolicy,
    LPMinMLUOraclePolicy,
    OSPFStaticPolicy,
    RoutingPolicy,
    SSDOBalancedSplitPolicy,
)
from garro.twin.env import StatefulRoutingTwin
from garro.twin.workloads import WorkloadSnapshot


@dataclass(frozen=True)
class PolicyKPISummary:
    """Aggregated production NOC KPIs for a single routing policy."""

    policy: str
    mean_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    mlu_pct: float
    packet_loss_pct: float
    sla_violation_pct: float
    route_flaps_per_ep: float
    transit_cost_usd: float
    ixpn_localization_pct: float
    mean_reward: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkAuditReport:
    """Immutable multi-policy benchmark or trace-replay comparison report."""

    title: str
    topology: str
    scenario: str
    steps_evaluated: int
    summaries: dict[str, PolicyKPISummary]

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "topology": self.topology,
            "scenario": self.scenario,
            "steps_evaluated": self.steps_evaluated,
            "summaries": {k: v.to_dict() for k, v in self.summaries.items()},
        }

    def to_markdown(self) -> str:
        """Render an executive NOC Markdown audit report ready for operators & GitHub docs."""
        lines = [
            f"# {self.title}",
            "",
            f"- **Topology:** `{self.topology}` | **Scenario:** `{self.scenario}` | **Evaluated Ticks:** `{self.steps_evaluated}`",
            "",
            "| Policy | Mean Lat (ms) | P99 Latency (ms) | Max Link Util (%) | Packet Loss (%) | SLA Viol (%) | Flaps / Run | Transit Cost (USD) | IXPN Local (%) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        ordered = sorted(
            self.summaries.values(),
            key=lambda s: (s.sla_violation_pct, s.packet_loss_pct, s.p99_latency_ms),
        )
        for s in ordered:
            lines.append(
                f"| **{s.policy}** | {s.mean_latency_ms:.2f} | {s.p99_latency_ms:.2f} | "
                f"{s.mlu_pct:.1f}% | {s.packet_loss_pct:.3f}% | {s.sla_violation_pct:.1f}% | "
                f"{s.route_flaps_per_ep:.1f} | ${s.transit_cost_usd:.2f} | {s.ixpn_localization_pct:.1f}% |"
            )

        if "GARRO-v2" in self.summaries and "OSPF" in self.summaries:
            g = self.summaries["GARRO-v2"]
            o = self.summaries["OSPF"]
            lat_gain = ((o.p99_latency_ms - g.p99_latency_ms) / max(o.p99_latency_ms, 1e-6)) * 100.0
            cost_gain = ((o.transit_cost_usd - g.transit_cost_usd) / max(o.transit_cost_usd, 1e-6)) * 100.0
            lines.extend(
                [
                    "",
                    "## Executive NOC Takeaways",
                    f"- **Tail Latency vs. OSPF:** `{lat_gain:+.1f}%` P99 latency improvement (`{o.p99_latency_ms:.2f} ms` -> `{g.p99_latency_ms:.2f} ms`).",
                    f"- **Subsea Transit Expenditure:** `{cost_gain:+.1f}%` transit cost delta (`${o.transit_cost_usd:.2f}` -> `${g.transit_cost_usd:.2f}`).",
                ]
            )
            if "Hedera" in self.summaries:
                h = self.summaries["Hedera"]
                lines.append(
                    f"- **Control-Plane Stability vs. Greedy Hedera:** `{g.route_flaps_per_ep:.1f}` route shifts vs `{h.route_flaps_per_ep:.1f}` greedy flaps.",
                )
        return "\n".join(lines) + "\n"


def _build_policy_roster(
    agent: SafeLagrangianPPOAgent, include_lp_oracle: bool = True
) -> list[tuple[str, RoutingPolicy]]:
    roster: list[tuple[str, RoutingPolicy]] = [
        ("GARRO-v2", agent),
        ("OSPF", OSPFStaticPolicy()),
        ("ECMP", HardwareECMPPolicy()),
        ("Hedera", HederaGreedyPolicy()),
        ("SSDO-NSDI26", SSDOBalancedSplitPolicy()),
    ]
    if include_lp_oracle:
        roster.append(("LP-Oracle", LPMinMLUOraclePolicy()))
    return roster


def _top_elephant_pairs(
    twin: StatefulRoutingTwin,
    snap: WorkloadSnapshot,
    max_pairs: int = 6,
) -> list[tuple[int, int, float]]:
    """Return top active elephant (src, dst, demand_mbps) trunks for Tier-2 orchestration."""
    pairs: list[tuple[int, int, float]] = []
    for s_i in twin.workload.demand_indices:
        for d_i in twin.workload.demand_indices:
            if s_i == d_i or not snap.is_elephant[s_i, d_i]:
                continue
            dem = float(snap.demand_mbps[s_i, d_i])
            if dem <= 1e-6:
                continue
            src_id, dst_id = twin.nodes[s_i], twin.nodes[d_i]
            if twin.all_paths.get((src_id, dst_id)):
                pairs.append((src_id, dst_id, dem))
    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs[:max_pairs]


def _aggregate_step_records(
    policy_name: str,
    kpi_rows: list[dict[str, float]],
    rewards: list[float],
    runs: int,
) -> PolicyKPISummary:
    if not kpi_rows:
        return PolicyKPISummary(policy_name, 0, 0, 0, 0, 0, 0, 0, 0, 100, 0)
    return PolicyKPISummary(
        policy=policy_name,
        mean_latency_ms=float(np.mean([r["mean_latency_ms"] for r in kpi_rows])),
        p95_latency_ms=float(np.mean([r["p95_latency_ms"] for r in kpi_rows])),
        p99_latency_ms=float(np.mean([r["p99_latency_ms"] for r in kpi_rows])),
        mlu_pct=float(np.mean([r["mlu_pct"] for r in kpi_rows])),
        packet_loss_pct=float(np.mean([r["packet_loss_pct"] for r in kpi_rows])),
        sla_violation_pct=float(np.mean([r["sla_violation"] for r in kpi_rows]) * 100.0),
        route_flaps_per_ep=float(sum(r["route_flap"] for r in kpi_rows) / max(runs, 1)),
        transit_cost_usd=float(np.mean([r["transit_cost_usd"] for r in kpi_rows])),
        ixpn_localization_pct=float(np.mean([r["ixpn_localization_pct"] for r in kpi_rows])),
        mean_reward=float(np.mean(rewards)) if rewards else 0.0,
    )


def run_benchmark_suite(
    config: GarroConfig,
    agent: SafeLagrangianPPOAgent,
    episodes: int = 10,
    fault_scenario: str | None = None,
    preference: SLAPreference | None = None,
    include_lp_oracle: bool = True,
) -> BenchmarkAuditReport:
    """Evaluate GARRO v2 and all baselines under synchronized seeds and fault profiles."""
    eval_cfg = config.with_overrides(twin={"enable_fault_events": False})
    eff_pref = (preference or eval_cfg.preference).normalized()
    roster = _build_policy_roster(agent, include_lp_oracle=include_lp_oracle)
    summaries: dict[str, PolicyKPISummary] = {}

    for name, policy in roster:
        twin = StatefulRoutingTwin(eval_cfg)
        twin.set_preference(eff_pref)
        kpi_rows: list[dict[str, float]] = []
        ep_rewards: list[float] = []

        for ep in range(episodes):
            twin.reset(seed=eval_cfg.seed + 1000 + ep, options={"preference": eff_pref})
            if fault_scenario:
                twin.apply_fault_scenario(fault_scenario)
            done = False
            ep_r = 0.0
            while not done:
                # Tier-2 Multi-Elephant Orchestration: schedule top active elephant trunks
                # simultaneously per control interval, matching real SDN/Equinix controllers.
                snap = twin._latest_snapshot
                extra_flaps = 0.0
                if snap is not None:
                    top_elephants = _top_elephant_pairs(twin, snap, max_pairs=6)
                    for src_id, dst_id, dem_val in top_elephants:
                        if (src_id, dst_id) == (twin.current_src, twin.current_dst):
                            continue
                        saved_src, saved_dst = twin.current_src, twin.current_dst
                        saved_dem, saved_cands = twin.current_demand_mbps, twin.candidate_paths
                        twin.current_src, twin.current_dst = src_id, dst_id
                        twin.current_demand_mbps = dem_val
                        twin.candidate_paths = twin.all_paths.get((src_id, dst_id), [])
                        twin._sync_graph_attributes()

                        w_ele = policy.select_weights(twin)
                        norm_w = twin._normalize_split_action(w_ele, (src_id, dst_id))
                        prev_w = twin.active_splits.get(
                            (src_id, dst_id), twin.ecmp_weights_map[(src_id, dst_id)]
                        )
                        if float(np.sum(np.abs(norm_w - prev_w))) > 0.15:
                            twin.last_change_step[(src_id, dst_id)] = twin.step_count + 1
                            extra_flaps += 1.0
                        twin.active_splits[(src_id, dst_id)] = norm_w

                        twin.current_src, twin.current_dst = saved_src, saved_dst
                        twin.current_demand_mbps, twin.candidate_paths = saved_dem, saved_cands
                    twin._sync_graph_attributes()

                w = policy.select_weights(twin)
                _, r, terminated, truncated, info = twin.step(w)
                done = bool(terminated or truncated)
                ep_r += float(r)
                step_kpi = dict(info["kpis"])
                step_kpi["route_flap"] = float(step_kpi["route_flap"]) + extra_flaps
                kpi_rows.append(step_kpi)
            ep_rewards.append(ep_r)

        summaries[name] = _aggregate_step_records(name, kpi_rows, ep_rewards, runs=episodes)

    return BenchmarkAuditReport(
        title="GARRO v2 Synchronized Multi-Policy Benchmark Report",
        topology=eval_cfg.twin.topology,
        scenario=fault_scenario or "nominal_diurnal_bursts",
        steps_evaluated=episodes * eval_cfg.twin.max_steps,
        summaries=summaries,
    )


def run_trace_replay(
    trace: TelemetryTrace,
    config: GarroConfig,
    agent: SafeLagrangianPPOAgent,
    preference: SLAPreference | None = None,
) -> BenchmarkAuditReport:
    """Replay an operator's CSV/JSON telemetry trace across GARRO v2 and baselines."""
    replay_cfg = config.with_overrides(
        twin={"topology": trace.topology, "enable_fault_events": False}
    )
    eff_pref = (preference or replay_cfg.preference).normalized()
    roster = _build_policy_roster(agent, include_lp_oracle=True)
    summaries: dict[str, PolicyKPISummary] = {}

    for name, policy in roster:
        twin = StatefulRoutingTwin(replay_cfg)
        twin.reset(seed=replay_cfg.seed, options={"preference": eff_pref})
        kpi_rows: list[dict[str, float]] = []
        rewards: list[float] = []

        for idx, slc in enumerate(trace.slices):
            if slc.fault_event:
                twin.apply_fault_scenario(slc.fault_event)
            else:
                twin.clear_faults()

            snap = WorkloadSnapshot(
                demand_mbps=slc.demand_mbps,
                is_elephant=slc.is_elephant,
                hour_of_day=float(idx % 24),
            )
            # Orchestrate ALL active elephant pairs present in this operator telemetry slice
            ele_pairs = _top_elephant_pairs(twin, snap, max_pairs=12)
            if not ele_pairs:
                si = twin.node_to_idx[slc.primary_src]
                di = twin.node_to_idx[slc.primary_dst]
                ele_pairs = [(slc.primary_src, slc.primary_dst, float(slc.demand_mbps[si, di]))]

            slice_flaps = 0.0
            primary_w = twin.ecmp_weights_map.get(
                (slc.primary_src, slc.primary_dst),
                np.ones(twin.K, dtype=np.float32) / twin.K,
            )
            for src_id, dst_id, dem_val in ele_pairs:
                twin.current_src = src_id
                twin.current_dst = dst_id
                twin.candidate_paths = twin.all_paths.get((src_id, dst_id), [])
                twin.current_demand_mbps = dem_val
                twin._sync_graph_attributes()

                w = policy.select_weights(twin)
                pair = (src_id, dst_id)
                new_w = twin._normalize_split_action(w, pair)
                prev_w = twin.active_splits.get(pair, twin.ecmp_weights_map[pair])
                if float(np.sum(np.abs(new_w - prev_w))) > 0.15:
                    twin.last_change_step[pair] = idx + 1
                    slice_flaps += 1.0
                twin.active_splits[pair] = new_w
                if pair == (slc.primary_src, slc.primary_dst):
                    primary_w = new_w

            twin.step_count = idx + 1
            flow_stats = twin._route_snapshot_and_advance_physics(snap)
            r, kpis = twin._evaluate_kpis_and_reward(
                (slc.primary_src, slc.primary_dst), primary_w, slice_flaps > 0.0, flow_stats
            )
            kpis = dict(kpis)
            kpis["route_flap"] = slice_flaps
            kpi_rows.append(kpis)
            rewards.append(r)

        summaries[name] = _aggregate_step_records(name, kpi_rows, rewards, runs=1)

    return BenchmarkAuditReport(
        title=f"NOC What-If Telemetry Replay Audit — {trace.name}",
        topology=trace.topology,
        scenario=f"trace_replay ({len(trace.slices)} slices)",
        steps_evaluated=len(trace.slices),
        summaries=summaries,
    )
