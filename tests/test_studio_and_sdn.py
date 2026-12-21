"""TDD tests for GARRO v2 OpenFlow 1.3 Select-Group compiler, Intent Translator, Unified NOC Studio API, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from garro.cli import app as cli_app
from garro.config import GarroConfig
from garro.intent.translator import SupervisoryIntentTranslator, translate_intent_offline
from garro.sdn.group_table import (
    compile_openflow_group_plan,
    quantize_split_weights_to_buckets,
)
from garro.studio.server import create_studio_app


def test_openflow_select_group_bucket_quantization_and_watch_ports() -> None:
    weights = np.array([0.624, 0.376, 0.0, 0.0], dtype=np.float32)
    q = quantize_split_weights_to_buckets(weights, total_units=100)
    assert sum(q) == 100
    assert q == [62, 38, 0, 0]

    paths = [[0, 1, 16], [0, 4, 16], [0, 6, 17], []]
    plan = compile_openflow_group_plan(
        group_id=101,
        src_node=0,
        dst_node=16,
        candidate_paths=paths,
        split_weights=weights,
        port_map={(0, 1): 3, (0, 4): 5},
    )
    assert plan.ingress_dpid == 1
    assert len(plan.buckets) == 2
    assert plan.buckets[0].weight == 62
    assert plan.buckets[0].out_port == 3
    assert plan.buckets[0].watch_port == 3
    assert plan.buckets[1].weight == 38
    assert plan.buckets[1].out_port == 5


def test_offline_and_fallback_intent_translation() -> None:
    r_subsea = translate_intent_offline(
        "Emergency subsea cable cut: zero packet drops and ultra reliable failover"
    )
    assert r_subsea.source == "offline_semantic"
    assert r_subsea.preference.alpha_loss > 0.30

    r_ixpn = translate_intent_offline(
        "Keep local traffic on IXPN peering to save international transit cost"
    )
    assert r_ixpn.preference.alpha_cost > 0.30

    # Verify supervisory LLM gracefully falls back offline when API key is absent
    cfg = GarroConfig().with_overrides(
        intent={"enabled": True, "provider": "groq"}
    )
    translator = SupervisoryIntentTranslator(cfg.intent)
    import asyncio

    res = asyncio.run(translator.translate("Prioritize low latency fintech VoIP"))
    assert res.source in ("fallback_offline", "llm:groq")
    assert res.preference.alpha_latency > 0.30


def test_unified_noc_studio_api_topology_advisor_faults_and_csv_upload() -> None:
    app = create_studio_app(GarroConfig())
    client = TestClient(app)

    # 1. Health & HTML dashboard
    assert client.get("/").status_code == 200
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["topology"] == "wa_interconnect"

    # 2. Topology metadata
    topo = client.get("/api/topology").json()
    assert len(topo["nodes"]) == 18
    assert "march_2024_subsea_cut" in topo["fault_scenarios"]

    # 3. Switch to Shadow Advisor mode -> tick -> approve recommendation
    mode_resp = client.post("/api/mode", json={"mode": "advisor"})
    assert mode_resp.status_code == 200

    tick_data = client.post("/api/tick", json={"steps": 1}).json()
    assert "GARRO-v2" in tick_data["kpis"]
    assert tick_data["pending_recommendation"] is not None
    assert "openflow_group_plan" in tick_data["decision"]

    approve_resp = client.post("/api/advisor/approve")
    assert approve_resp.status_code == 200
    assert approve_resp.json()["applied"] is True

    # 4. Inject fault scenario & toggle link
    fault_resp = client.post("/api/fault", json={"scenario": "march_2024_subsea_cut"})
    assert fault_resp.status_code == 200
    assert fault_resp.json()["active_fault"] == "march_2024_subsea_cut"

    toggle_resp = client.post("/api/link/toggle", json={"u": 0, "v": 1})
    assert toggle_resp.status_code == 200

    # 5. Update operator intent
    intent_resp = client.post(
        "/api/intent",
        json={"intent": "Keep local traffic on IXPN peering to reduce transit cost"},
    )
    assert intent_resp.status_code == 200
    assert intent_resp.json()["preference"]["alpha_cost"] > 0.25

    # 6. Switch live to Cloud Leaf-Spine DCN pod (k=4)
    sw_resp = client.post(
        "/api/topology", json={"topology": "cloud_leaf_spine", "leaf_spine_k": 4}
    )
    assert sw_resp.status_code == 200
    assert sw_resp.json()["num_nodes"] == 20

    # 7. Upload sample CSV telemetry trace for instant What-If audit
    root = Path(__file__).resolve().parents[1]
    sample_csv = root / "data" / "sample_traces" / "wa_equinix_ixpn_24h_sample.csv"
    with sample_csv.open("rb") as f:
        up_resp = client.post(
            "/api/replay/upload",
            data={"topology": "wa_interconnect"},
            files={"file": ("wa_sample.csv", f, "text/csv")},
        )
    assert up_resp.status_code == 200
    audit = up_resp.json()
    assert "GARRO-v2" in audit["report"]["summaries"]
    assert "NOC What-If Telemetry Replay Audit" in audit["markdown"]


def test_cli_topologies_train_eval_and_replay(tmp_path: Path) -> None:
    runner = CliRunner()
    root = Path(__file__).resolve().parents[1]

    res_topo = runner.invoke(cli_app, ["topologies"])
    assert res_topo.exit_code == 0
    assert "wa_interconnect" in res_topo.stdout

    ckpt = tmp_path / "cli_model.pt"
    res_train = runner.invoke(
        cli_app,
        [
            "train",
            "--topology",
            "wa_interconnect",
            "--episodes",
            "2",
            "--max-steps",
            "10",
            "--output",
            str(ckpt),
        ],
    )
    assert res_train.exit_code == 0
    assert ckpt.is_file()

    out_md = tmp_path / "bench.md"
    res_eval = runner.invoke(
        cli_app,
        [
            "eval",
            "--topology",
            "wa_interconnect",
            "--checkpoint",
            str(ckpt),
            "--episodes",
            "1",
            "--max-steps",
            "10",
            "--report-out",
            str(out_md),
        ],
    )
    assert res_eval.exit_code == 0
    assert out_md.is_file()

    sample_csv = root / "data" / "sample_traces" / "wa_equinix_ixpn_24h_sample.csv"
    replay_md = tmp_path / "replay_audit.md"
    res_rep = runner.invoke(
        cli_app,
        [
            "replay",
            "--trace",
            str(sample_csv),
            "--topology",
            "wa_interconnect",
            "--checkpoint",
            str(ckpt),
            "--report-out",
            str(replay_md),
        ],
    )
    assert res_rep.exit_code == 0
    assert replay_md.is_file()
