"""GARRO v2 unified command-line interface."""

from __future__ import annotations

from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from garro import __version__
from garro.config import GarroConfig, SLAPreference
from garro.models.safe_ppo import SafeLagrangianPPOAgent
from garro.replay.evaluator import (
    BenchmarkAuditReport,
    run_benchmark_suite,
    run_trace_replay,
)
from garro.replay.trace_loader import load_telemetry_trace_csv
from garro.topologies import SUPPORTED_TOPOLOGIES, build_topology, get_fault_scenarios
from garro.twin.env import StatefulRoutingTwin

app = typer.Typer(
    name="garro",
    help="GARRO v2: Gray-Box Graph-Attention Safe DRL for SDN Traffic Engineering.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


def _print_audit_table(report: BenchmarkAuditReport) -> None:
    table = Table(title=f"{report.title} [{report.topology} | {report.scenario}]")
    table.add_column("Policy", style="cyan", no_wrap=True)
    table.add_column("Mean Lat", justify="right")
    table.add_column("P99 Lat", justify="right")
    table.add_column("MLU %", justify="right")
    table.add_column("Loss %", justify="right")
    table.add_column("SLA Viol %", justify="right")
    table.add_column("Flaps", justify="right")
    table.add_column("Transit $", justify="right")
    table.add_column("IXPN Local %", justify="right")

    ordered = sorted(
        report.summaries.values(),
        key=lambda s: (s.sla_violation_pct, s.packet_loss_pct, s.p99_latency_ms),
    )
    for s in ordered:
        table.add_row(
            s.policy,
            f"{s.mean_latency_ms:.2f} ms",
            f"{s.p99_latency_ms:.2f} ms",
            f"{s.mlu_pct:.1f}%",
            f"{s.packet_loss_pct:.3f}%",
            f"{s.sla_violation_pct:.1f}%",
            f"{s.route_flaps_per_ep:.1f}",
            f"${s.transit_cost_usd:.2f}",
            f"{s.ixpn_localization_pct:.1f}%",
        )
    console.print(table)


@app.command("version")
def show_version() -> None:
    """Display the installed GARRO version."""
    console.print(f"[bold green]GARRO[/bold green] v{__version__}")


@app.command("presets")
def list_presets() -> None:
    """List built-in offline NOC SLA and transit-cost preference presets."""
    table = Table(title="GARRO v2 NOC SLA Preference Presets")
    table.add_column("Preset", style="cyan", no_wrap=True)
    table.add_column("Latency", justify="right")
    table.add_column("Loss", justify="right")
    table.add_column("MLU", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Flap Damping", justify="right")

    for name in (
        "balanced",
        "low_latency",
        "subsea_emergency",
        "ixpn_cost_saver",
        "bulk_dc_sync",
    ):
        pref = SLAPreference.from_preset(name)
        table.add_row(
            name,
            f"{pref.alpha_latency:.2f}",
            f"{pref.alpha_loss:.2f}",
            f"{pref.alpha_mlu:.2f}",
            f"{pref.alpha_cost:.2f}",
            f"{pref.alpha_flap:.2f}",
        )
    console.print(table)


@app.command("topologies")
def list_topologies() -> None:
    """Inspect supported Interconnection, Cloud DCN, and WAN benchmark topologies."""
    table = Table(title="GARRO v2 Reference Topologies & Stress Fault Profiles")
    table.add_column("Topology", style="cyan")
    table.add_column("Nodes", justify="right")
    table.add_column("Links", justify="right")
    table.add_column("Built-In Fault / Surge Scenarios")

    for name in SUPPORTED_TOPOLOGIES:
        G = build_topology(name)
        faults = ", ".join(get_fault_scenarios(name).keys())
        table.add_row(name, str(G.number_of_nodes()), str(G.number_of_edges()), faults)
    console.print(table)


@app.command("validate-config")
def validate_config(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config file."),
) -> None:
    """Validate a GARRO v2 YAML configuration file."""
    cfg = GarroConfig.from_yaml(config)
    console.print(
        f"[green]Valid config:[/green] topology=[bold]{cfg.twin.topology}[/bold], "
        f"k_paths={cfg.twin.k_paths}, telemetry_lag={cfg.twin.telemetry_lag_ticks} ticks"
    )


@app.command("train")
def train_cmd(
    topology: str = typer.Option("wa_interconnect", "--topology", "-t"),
    episodes: int = typer.Option(50, "--episodes", "-e"),
    max_steps: int = typer.Option(64, "--max-steps"),
    leaf_spine_k: int = typer.Option(4, "--leaf-spine-k"),
    config_file: Path | None = typer.Option(None, "--config", "-c"),
    output: Path = typer.Option(Path("checkpoints/garro_v2.pt"), "--output", "-o"),
) -> None:
    """Train Preference-Conditioned Safe Lagrangian PPO in the Stateful Digital Twin."""
    base_cfg = GarroConfig.from_yaml(config_file) if config_file else GarroConfig()
    cfg = base_cfg.with_overrides(
        twin={
            "topology": topology,
            "max_steps": max_steps,
            "leaf_spine_k": leaf_spine_k,
        }
    )
    twin = StatefulRoutingTwin(cfg)
    agent = SafeLagrangianPPOAgent(cfg)
    console.print(
        f"[bold cyan]Training GARRO v2[/bold cyan] on [bold]{topology}[/bold] "
        f"({twin.num_nodes} nodes, {twin.num_edges} links) on device [green]{agent.device}[/green]..."
    )

    def _on_ep(ep_no: int, rew: float, loss_pct: float) -> None:
        if ep_no == 1 or ep_no == episodes or ep_no % max(1, episodes // 5) == 0:
            console.print(
                f"  Episode {ep_no:>4}/{episodes} | Reward: {rew:+7.2f} | Mean Loss: {loss_pct:.3f}%"
            )

    stats = agent.train_episodes(twin, episodes=episodes, progress_callback=_on_ep)
    saved = agent.save(output)
    console.print(
        f"[bold green]Saved checkpoint:[/bold green] {saved} "
        f"(final lambda_sla={stats['lambda_sla']:.3f})"
    )


@app.command("eval")
def eval_cmd(
    topology: str = typer.Option("wa_interconnect", "--topology", "-t"),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", "-m"),
    episodes: int = typer.Option(5, "--episodes", "-e"),
    max_steps: int = typer.Option(48, "--max-steps"),
    leaf_spine_k: int = typer.Option(4, "--leaf-spine-k"),
    fault: str | None = typer.Option(None, "--fault", "-f"),
    preset: str = typer.Option("balanced", "--preset", "-p"),
    report_out: Path | None = typer.Option(None, "--report-out"),
) -> None:
    """Benchmark GARRO v2 against OSPF, ECMP, Hedera, SSDO-NSDI26, and LP-Oracle."""
    cfg = GarroConfig().with_overrides(
        twin={
            "topology": topology,
            "max_steps": max_steps,
            "leaf_spine_k": leaf_spine_k,
        }
    )
    pref = SLAPreference.from_preset(preset)
    agent = (
        SafeLagrangianPPOAgent.load(checkpoint, config=cfg)
        if checkpoint and checkpoint.is_file()
        else SafeLagrangianPPOAgent(cfg)
    )
    report = run_benchmark_suite(
        config=cfg,
        agent=agent,
        episodes=episodes,
        fault_scenario=fault,
        preference=pref,
        include_lp_oracle=True,
    )
    _print_audit_table(report)
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(report.to_markdown(), encoding="utf-8")
        console.print(f"[green]Wrote Markdown benchmark report:[/green] {report_out}")


@app.command("replay")
def replay_cmd(
    trace: Path = typer.Option(..., "--trace", help="Path to CSV/JSON operator telemetry trace."),
    topology: str = typer.Option("wa_interconnect", "--topology", "-t"),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", "-m"),
    preset: str = typer.Option("balanced", "--preset", "-p"),
    report_out: Path | None = typer.Option(None, "--report-out"),
) -> None:
    """Replay a real/sample CSV/JSON telemetry trace and emit a NOC What-If Savings Audit."""
    cfg = GarroConfig().with_overrides(twin={"topology": topology})
    pref = SLAPreference.from_preset(preset)
    loaded_trace = load_telemetry_trace_csv(trace, topology_name=topology)
    agent = (
        SafeLagrangianPPOAgent.load(checkpoint, config=cfg)
        if checkpoint and checkpoint.is_file()
        else SafeLagrangianPPOAgent(cfg)
    )
    report = run_trace_replay(
        trace=loaded_trace,
        config=cfg,
        agent=agent,
        preference=pref,
    )
    _print_audit_table(report)
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(report.to_markdown(), encoding="utf-8")
        console.print(f"[green]Wrote NOC What-If Replay Audit:[/green] {report_out}")


@app.command("studio")
def studio_cmd(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8090, "--port"),
    topology: str = typer.Option("wa_interconnect", "--topology", "-t"),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", "-m"),
) -> None:
    """Launch the Unified NOC Traffic Engineering Web Studio."""
    from garro.studio.server import create_studio_app

    cfg = GarroConfig().with_overrides(twin={"topology": topology})
    studio_app = create_studio_app(config=cfg, checkpoint_path=checkpoint)
    console.print(
        f"[bold green]GARRO v2 NOC Studio[/bold green] listening at http://{host}:{port}"
    )
    uvicorn.run(studio_app, host=host, port=port, log_level="info")


@app.command("emulate")
def emulate_cmd(
    topology: str = typer.Option("wa_interconnect", "--topology", "-t"),
    leaf_spine_k: int = typer.Option(4, "--leaf-spine-k"),
    controller_ip: str = typer.Option("127.0.0.1", "--controller-ip"),
    controller_port: int = typer.Option(6633, "--controller-port"),
) -> None:
    """Launch live Mininet + Open vSwitch topology on Linux / WSL2 hosts."""
    from garro.sdn.mininet_runner import launch_mininet_topology

    launch_mininet_topology(
        topology_name=topology,
        leaf_spine_k=leaf_spine_k,
        controller_ip=controller_ip,
        controller_port=controller_port,
    )
