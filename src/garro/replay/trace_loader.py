"""Validated CSV/JSON telemetry trace parser for Bring-Your-Own-Telemetry NOC replay."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from garro.topologies import build_topology, get_fault_scenarios

MAX_TRACE_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB hard security ceiling
MAX_DEMAND_MBPS = 1_000_000.0


@dataclass(frozen=True)
class TraceSlice:
    """Single immutable time-slice of operator telemetry."""

    timestamp: str
    demand_mbps: np.ndarray     # [N, N] float32
    is_elephant: np.ndarray     # [N, N] bool
    primary_src: int
    primary_dst: int
    fault_event: str | None


@dataclass(frozen=True)
class TelemetryTrace:
    """Immutable validated telemetry trace ready for multi-policy replay."""

    name: str
    topology: str
    slices: tuple[TraceSlice, ...]


def _resolve_node_identifier(
    token: str,
    code_to_id: dict[str, int],
    valid_ids: set[int],
) -> int:
    cleaned = token.strip()
    upper = cleaned.upper()
    if upper in code_to_id:
        return code_to_id[upper]
    try:
        nid = int(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Unknown node identifier '{token}'. Expected PoP code (e.g. LOS-MDXI) or integer ID."
        ) from exc
    if nid not in valid_ids:
        raise ValueError(f"Unknown node ID {nid} for selected topology.")
    return nid


def parse_telemetry_csv_text(
    csv_text: str,
    topology_name: str = "wa_interconnect",
    leaf_spine_k: int = 4,
    trace_name: str = "uploaded_trace",
) -> TelemetryTrace:
    """Validate and group CSV rows by timestamp into immutable TraceSlice objects."""
    if len(csv_text.encode("utf-8")) > MAX_TRACE_FILE_BYTES:
        raise ValueError("Telemetry CSV exceeds 25 MiB security limit.")

    G = build_topology(topology_name, leaf_spine_k=leaf_spine_k)
    nodes = sorted(G.nodes())
    n = len(nodes)
    node_to_idx = {nid: i for i, nid in enumerate(nodes)}
    code_to_id = {str(G.nodes[nid]["code"]).upper(): nid for nid in nodes}
    valid_ids = set(nodes)
    valid_faults = set(get_fault_scenarios(topology_name, leaf_spine_k=leaf_spine_k))

    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    required_cols = {"timestamp", "src", "dst", "demand_mbps"}
    if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
        raise ValueError(
            f"CSV header must include {sorted(required_cols)}; got {reader.fieldnames}"
        )

    grouped: dict[str, list[tuple[int, int, float, bool, str | None]]] = {}
    for line_no, row in enumerate(reader, start=2):
        ts = (row.get("timestamp") or "").strip()
        if not ts:
            raise ValueError(f"Line {line_no}: missing timestamp.")
        src_id = _resolve_node_identifier(row.get("src") or "", code_to_id, valid_ids)
        dst_id = _resolve_node_identifier(row.get("dst") or "", code_to_id, valid_ids)
        if src_id == dst_id:
            continue

        try:
            dem = float(row.get("demand_mbps") or "0")
        except ValueError as exc:
            raise ValueError(f"Line {line_no}: invalid numeric demand_mbps.") from exc
        if not math.isfinite(dem) or dem < 0.0 or dem > MAX_DEMAND_MBPS:
            raise ValueError(
                f"Line {line_no}: demand_mbps={dem} cannot be negative, NaN, or > {MAX_DEMAND_MBPS}."
            )

        ele_raw = (row.get("is_elephant") or "").strip().lower()
        is_ele = ele_raw in ("true", "1", "yes") or dem >= 1000.0

        fault_raw = (row.get("fault_event") or "").strip()
        if fault_raw and fault_raw not in valid_faults:
            raise ValueError(
                f"Line {line_no}: unknown fault_event '{fault_raw}'. Valid: {sorted(valid_faults)}"
            )
        fault = fault_raw or None
        grouped.setdefault(ts, []).append((src_id, dst_id, dem, is_ele, fault))

    if not grouped:
        raise ValueError("Telemetry CSV contained zero valid inter-node demand rows.")

    slices: list[TraceSlice] = []
    for ts, entries in grouped.items():
        mat = np.zeros((n, n), dtype=np.float32)
        ele = np.zeros((n, n), dtype=bool)
        top_dem = -1.0
        p_src, p_dst = entries[0][0], entries[0][1]
        active_fault: str | None = None

        for src_id, dst_id, dem, is_e, fault in entries:
            si, di = node_to_idx[src_id], node_to_idx[dst_id]
            mat[si, di] += float(dem)
            ele[si, di] = bool(ele[si, di] or is_e)
            if mat[si, di] > top_dem:
                top_dem = float(mat[si, di])
                p_src, p_dst = src_id, dst_id
            if fault is not None:
                active_fault = fault

        slices.append(
            TraceSlice(
                timestamp=ts,
                demand_mbps=mat,
                is_elephant=ele,
                primary_src=p_src,
                primary_dst=p_dst,
                fault_event=active_fault,
            )
        )

    return TelemetryTrace(name=trace_name, topology=topology_name, slices=tuple(slices))


def load_telemetry_trace_csv(
    path: str | Path,
    topology_name: str = "wa_interconnect",
    leaf_spine_k: int = 4,
) -> TelemetryTrace:
    """Load and validate a CSV or JSON telemetry trace file from disk safely."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Telemetry trace file not found: {file_path}")
    if file_path.stat().st_size > MAX_TRACE_FILE_BYTES:
        raise ValueError(f"Trace file {file_path.name} exceeds 25 MiB limit.")

    content = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        payload = json.loads(content)
        rows = payload.get("records", [])
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=["timestamp", "src", "dst", "demand_mbps", "is_elephant", "fault_event"],
        )
        writer.writeheader()
        for rec in rows:
            writer.writerow(rec)
        return parse_telemetry_csv_text(
            buf.getvalue(),
            topology_name=topology_name,
            leaf_spine_k=leaf_spine_k,
            trace_name=file_path.stem,
        )

    return parse_telemetry_csv_text(
        content,
        topology_name=topology_name,
        leaf_spine_k=leaf_spine_k,
        trace_name=file_path.stem,
    )
