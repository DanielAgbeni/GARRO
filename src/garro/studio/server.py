"""FastAPI Unified NOC Studio Server for GARRO v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from garro.config import GarroConfig, SLAPreference
from garro.intent.translator import SupervisoryIntentTranslator
from garro.models.safe_ppo import SafeLagrangianPPOAgent
from garro.replay.evaluator import run_trace_replay
from garro.replay.trace_loader import MAX_TRACE_FILE_BYTES, parse_telemetry_csv_text
from garro.studio.session import NOCStudioSession

STATIC_DIR = Path(__file__).resolve().parent / "static"


class TickRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    steps: int = Field(default=1, ge=1, le=25)


class ModeRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    mode: Literal["autonomous", "advisor"]


class TopologySwitchRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    topology: Literal["wa_interconnect", "cloud_leaf_spine", "geant2", "nsfnet"]
    leaf_spine_k: int = Field(default=4, ge=4, le=12)


class FaultRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    scenario: str = Field(min_length=1, max_length=80)


class LinkToggleRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    u: int = Field(ge=0, le=500)
    v: int = Field(ge=0, le=500)


class IntentRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    intent: str | None = Field(default=None, max_length=500)
    preference: SLAPreference | None = None


def create_studio_app(
    config: GarroConfig | None = None,
    checkpoint_path: str | Path | None = None,
) -> FastAPI:
    """Create the FastAPI application backing GARRO v2 Unified NOC Studio."""
    cfg = config or GarroConfig()
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        agent = SafeLagrangianPPOAgent.load(checkpoint_path, config=cfg)
    else:
        agent = SafeLagrangianPPOAgent(cfg)

    session = NOCStudioSession(config=cfg, agent=agent)
    translator = SupervisoryIntentTranslator(cfg.intent)

    app = FastAPI(
        title="GARRO v2 Unified NOC Studio",
        version="2.0.0",
        description="Gray-Box Graph-Attention Safe DRL Traffic Engineering Console",
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        meta = session.topology_metadata()
        return {
            "status": "ok",
            "version": "2.0.0",
            "topology": meta["topology"],
            "mode": meta["mode"],
        }

    @app.get("/api/topology")
    async def get_topology() -> dict[str, Any]:
        return session.topology_metadata()

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return session.snapshot_state()

    @app.post("/api/tick")
    async def advance_tick(req: TickRequest) -> dict[str, Any]:
        return session.step_ticks(req.steps)

    @app.post("/api/mode")
    async def change_mode(req: ModeRequest) -> dict[str, Any]:
        new_mode = session.set_mode(req.mode)
        return {"status": "ok", "mode": new_mode}

    @app.post("/api/topology")
    async def change_topology(req: TopologySwitchRequest) -> dict[str, Any]:
        try:
            return session.switch_topology(req.topology, leaf_spine_k=req.leaf_spine_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/advisor/approve")
    async def approve_advisor() -> dict[str, Any]:
        applied = session.approve_pending()
        return {"status": "ok", "applied": applied}

    @app.post("/api/advisor/reject")
    async def reject_advisor() -> dict[str, Any]:
        rejected = session.reject_pending()
        return {"status": "ok", "rejected": rejected}

    @app.post("/api/fault")
    async def inject_fault(req: FaultRequest) -> dict[str, Any]:
        try:
            active = session.apply_fault(req.scenario)
            return {"status": "ok", "active_fault": active}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/fault/clear")
    async def clear_fault() -> dict[str, Any]:
        session.clear_faults()
        return {"status": "ok", "active_fault": None}

    @app.post("/api/link/toggle")
    async def toggle_link(req: LinkToggleRequest) -> dict[str, Any]:
        try:
            up = session.toggle_link(req.u, req.v)
            return {"status": "ok", "u": req.u, "v": req.v, "up": up}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/intent")
    async def update_intent(req: IntentRequest) -> dict[str, Any]:
        if req.preference is not None:
            pref = session.set_preference(req.preference, intent_text="custom_sliders")
            return {"status": "ok", "source": "sliders", "preference": pref.model_dump()}
        if req.intent:
            res = await translator.translate(req.intent)
            pref = session.set_preference(res.preference, intent_text=res.intent_text)
            return {
                "status": "ok",
                "source": res.source,
                "intent": res.intent_text,
                "preference": pref.model_dump(),
            }
        raise HTTPException(status_code=400, detail="Provide either intent text or preference.")

    @app.post("/api/replay/upload")
    async def upload_replay_csv(
        file: UploadFile = File(...),
        topology: str = Form("wa_interconnect"),
    ) -> dict[str, Any]:
        raw_bytes = await file.read(MAX_TRACE_FILE_BYTES + 1)
        if len(raw_bytes) > MAX_TRACE_FILE_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded CSV exceeds 25 MiB limit.")
        try:
            text = raw_bytes.decode("utf-8")
            trace = parse_telemetry_csv_text(
                text,
                topology_name=topology,
                leaf_spine_k=session.cfg.twin.leaf_spine_k,
                trace_name=Path(file.filename or "operator_trace.csv").stem,
            )
            report = run_trace_replay(
                trace=trace,
                config=session.cfg,
                agent=session.agent,
                preference=session.preference,
            )
            return {
                "status": "ok",
                "report": report.to_dict(),
                "markdown": report.to_markdown(),
            }
        except (UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
