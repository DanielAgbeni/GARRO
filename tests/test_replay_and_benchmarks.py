"""TDD tests for GARRO v2 Bring-Your-Own-Telemetry replay, security validation, and multi-policy benchmarks."""

from __future__ import annotations

from pathlib import Path

import pytest

from garro.config import GarroConfig
from garro.models.safe_ppo import SafeLagrangianPPOAgent
from garro.replay.evaluator import run_benchmark_suite, run_trace_replay
from garro.replay.trace_loader import load_telemetry_trace_csv, parse_telemetry_csv_text


def test_sample_wa_csv_trace_loads_and_replays_cleanly() -> None:
    root = Path(__file__).resolve().parents[1]
    sample_csv = root / "data" / "sample_traces" / "wa_equinix_ixpn_24h_sample.csv"
    assert sample_csv.is_file()

    cfg = GarroConfig().with_overrides(twin={"topology": "wa_interconnect"})
    trace = load_telemetry_trace_csv(sample_csv, topology_name="wa_interconnect")
    assert len(trace.slices) >= 8

    agent = SafeLagrangianPPOAgent(cfg)
    report = run_trace_replay(trace=trace, config=cfg, agent=agent)
    assert "GARRO-v2" in report.summaries
    assert "OSPF" in report.summaries
    assert "ECMP" in report.summaries
    assert "Hedera" in report.summaries

    md = report.to_markdown()
    assert "NOC What-If Telemetry Replay Audit" in md
    assert "P99 Latency (ms)" in md
    assert "Transit Cost" in md


def test_trace_parser_rejects_malformed_and_negative_inputs() -> None:
    bad_negative = (
        "timestamp,src,dst,demand_mbps,is_elephant,fault_event\n"
        "2026-03-14T10:00:00Z,LOS-MDXI,LON-EQX,-500.0,true,\n"
    )
    with pytest.raises(ValueError, match="negative|demand_mbps"):
        parse_telemetry_csv_text(bad_negative, topology_name="wa_interconnect")

    bad_node = (
        "timestamp,src,dst,demand_mbps,is_elephant,fault_event\n"
        "2026-03-14T10:00:00Z,UNKNOWN-POP,LON-EQX,500.0,true,\n"
    )
    with pytest.raises(ValueError, match="Unknown node"):
        parse_telemetry_csv_text(bad_node, topology_name="wa_interconnect")


def test_synchronized_benchmark_suite_runs_all_policies_and_kpis() -> None:
    cfg = GarroConfig().with_overrides(
        twin={
            "topology": "wa_interconnect",
            "max_steps": 12,
            "telemetry_lag_ticks": 2,
        }
    )
    agent = SafeLagrangianPPOAgent(cfg)
    bench = run_benchmark_suite(
        config=cfg,
        agent=agent,
        episodes=2,
        fault_scenario="march_2024_subsea_cut",
        include_lp_oracle=True,
    )
    expected = {"GARRO-v2", "OSPF", "ECMP", "Hedera", "SSDO-NSDI26", "LP-Oracle"}
    assert expected.issubset(bench.summaries.keys())
    garro_kpi = bench.summaries["GARRO-v2"]
    assert garro_kpi.p99_latency_ms > 0.0
    assert 0.0 <= garro_kpi.packet_loss_pct <= 100.0
    # Under 2-tick stale telemetry + hysteresis shield, GARRO should flap no more than greedy Hedera
    assert garro_kpi.route_flaps_per_ep <= bench.summaries["Hedera"].route_flaps_per_ep + 2.0
