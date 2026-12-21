"""OpenFlow 1.3 Select-Group (OFPGT_SELECT) & Fast-Failover Bucket Compiler.

Compiles GARRO v2 multi-path split weights into hardware-friendly OpenFlow 1.3
group-table entries with watch_port live health checks, avoiding per-flow TCAM
explosion across transit routers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import httpx
import numpy as np


@dataclass(frozen=True)
class GroupBucketSpec:
    """Single OpenFlow 1.3 OFPGT_SELECT bucket with watch_port liveness."""

    path_index: int
    weight: int          # quantized integer bucket weight in [1, 100]
    out_port: int
    watch_port: int      # OVS skips bucket automatically if watch_port is link-down
    hop_dpids: tuple[int, ...]


@dataclass(frozen=True)
class OpenFlowGroupPlan:
    """Immutable southbound group + ingress rule deployment plan."""

    ingress_dpid: int
    group_id: int
    src_ip: str
    dst_ip: str
    buckets: tuple[GroupBucketSpec, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def quantize_split_weights_to_buckets(
    split_weights: np.ndarray, total_units: int = 100
) -> list[int]:
    """Quantize continuous simplex weights into non-negative integers summing to `total_units`."""
    arr = np.maximum(np.asarray(split_weights, dtype=np.float64).flatten(), 0.0)
    s = float(arr.sum())
    if s <= 1e-9:
        out = [0] * len(arr)
        if out:
            out[0] = total_units
        return out

    norm = (arr / s) * total_units
    floored = np.floor(norm).astype(int)
    remainder = int(total_units - int(floored.sum()))
    if remainder > 0:
        frac_order = np.argsort(-(norm - floored))
        for idx in frac_order[:remainder]:
            floored[int(idx)] += 1
    return [int(v) for v in floored]


def compile_openflow_group_plan(
    group_id: int,
    src_node: int,
    dst_node: int,
    candidate_paths: list[list[int]],
    split_weights: np.ndarray,
    port_map: dict[tuple[int, int], int] | None = None,
) -> OpenFlowGroupPlan:
    """Compile GARRO's candidate paths and split weights into an OpenFlow 1.3 Select Group."""
    ingress_dpid = src_node + 1
    src_ip = f"10.0.0.{src_node + 1}"
    dst_ip = f"10.0.0.{dst_node + 1}"

    n_cand = min(len(candidate_paths), len(split_weights))
    q_weights = quantize_split_weights_to_buckets(split_weights[:n_cand], total_units=100)

    buckets: list[GroupBucketSpec] = []
    for k_idx in range(n_cand):
        wk = q_weights[k_idx]
        path = candidate_paths[k_idx]
        if wk <= 0 or len(path) < 2:
            continue
        next_hop = path[1]
        out_port = (
            port_map.get((src_node, next_hop), k_idx + 2)
            if port_map is not None
            else k_idx + 2
        )
        dpids = tuple(n + 1 for n in path)
        buckets.append(
            GroupBucketSpec(
                path_index=k_idx,
                weight=wk,
                out_port=out_port,
                watch_port=out_port,
                hop_dpids=dpids,
            )
        )

    return OpenFlowGroupPlan(
        ingress_dpid=ingress_dpid,
        group_id=group_id,
        src_ip=src_ip,
        dst_ip=dst_ip,
        buckets=tuple(buckets),
    )


class SDNControllerBridge:
    """REST bridge between GARRO NOC Studio / CLI and live WSL2/Linux OS-Ken controller."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout_s: float = 2.5) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    async def fetch_telemetry(self) -> dict[str, Any] | None:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.get(f"{self.base_url}/garro/state")
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, dict) else None
        except Exception:
            return None

    async def push_group_plan(self, plan: OpenFlowGroupPlan) -> bool:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(
                    f"{self.base_url}/garro/group_plan",
                    json=plan.to_dict(),
                )
                return resp.status_code == 200
        except Exception:
            return False
