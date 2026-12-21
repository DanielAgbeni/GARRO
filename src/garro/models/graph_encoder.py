"""Pure-PyTorch Spatial Graph Transformer with Virtual Star Node (zero PyG C++ wheel deps)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from garro.config import GraphModelConfig
from garro.twin.env import StatefulRoutingTwin


@dataclass(frozen=True)
class GraphTensorBatch:
    """Immutable batched graph + candidate-path tensor container `[B, ...]`."""

    node_x: torch.Tensor            # [B, N+1, node_feat_dim + 1]
    edge_index: torch.Tensor        # [2, E_dir] shared directed topology + star edges
    edge_attr: torch.Tensor         # [B, E_dir, edge_feat_dim]
    hop_dist: torch.Tensor          # [E_dir] integer hop distance (1 for physical, 0 for star)
    path_dir_edges: torch.Tensor    # [B, K, M] indices into directed edge_attr (padded with 0)
    path_edge_mask: torch.Tensor    # [B, K, M] boolean validity mask for hops
    src_dst: torch.Tensor           # [B, 2] source & destination node indices
    preference: torch.Tensor        # [B, 5] normalized SLA/cost preference vector
    valid_action_mask: torch.Tensor # [B, K] boolean mask of up/feasible candidate paths


class TopologyTensorCompiler:
    """Caches static directed edge & star-node indices for ultra-fast (<0.15ms) step encoding."""

    def __init__(self, twin: StatefulRoutingTwin) -> None:
        self.num_nodes = twin.num_nodes
        self.num_undir_edges = twin.num_edges
        self.star_idx = self.num_nodes
        self.k_paths = twin.K

        src_list: list[int] = []
        dst_list: list[int] = []
        hop_list: list[int] = []
        self.undir_to_fwd_idx: list[int] = []

        # Directed physical edges: 2 * E
        for u, v in twin.edges_list:
            ui, vi = twin.node_to_idx[u], twin.node_to_idx[v]
            self.undir_to_fwd_idx.append(len(src_list))
            src_list.extend([ui, vi])
            dst_list.extend([vi, ui])
            hop_list.extend([1, 1])

        # Virtual star node edges: 2 * N (global receptive field in 1 message hop)
        for ni in range(self.num_nodes):
            src_list.extend([ni, self.star_idx])
            dst_list.extend([self.star_idx, ni])
            hop_list.extend([0, 0])

        self.total_dir_edges = len(src_list)
        self.edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        self.hop_dist = torch.tensor(hop_list, dtype=torch.long)

    def encode_step(
        self,
        twin: StatefulRoutingTwin,
        preference_vec: np.ndarray | None = None,
        device: torch.device | None = None,
    ) -> GraphTensorBatch:
        """Encode current twin telemetry and active flow demand into a B=1 GraphTensorBatch."""
        dev = device or torch.device("cpu")
        n_dim = twin.cfg.model.node_feat_dim
        e_dim = twin.cfg.model.edge_feat_dim

        # Node features: [N + 1, n_dim + 1] (last column = is_star_node indicator)
        node_np = np.zeros((self.num_nodes + 1, n_dim + 1), dtype=np.float32)
        for i, nid in enumerate(twin.nodes):
            nd = twin.G.nodes[nid]
            node_np[i, 0] = float(nd.get("cpu", 0.3))
            node_np[i, 1] = float(nd.get("buffer_occ", 0.2))
            node_np[i, 2] = float(nd.get("ingress_rate", 0.3))
            node_np[i, 3] = float(nd.get("egress_rate", 0.3))
            node_np[i, 4] = 1.0 if nid == twin.current_src else 0.0
            node_np[i, 5] = 1.0 if nid == twin.current_dst else 0.0
            node_np[i, 6] = 1.0 if nd.get("role") == "ixp" else 0.0
            node_np[i, 7] = (
                float(np.clip(twin.current_demand_mbps / 10_000.0, 0.0, 1.5))
                if nid in (twin.current_src, twin.current_dst)
                else 0.0
            )
        node_np[self.star_idx, n_dim] = 1.0

        # Directed edge features: [2*E + 2*N, 7]
        undir_feat = np.zeros((self.num_undir_edges, e_dim), dtype=np.float32)
        undir_feat[:, 0] = np.clip(twin.effective_capacity_mbps / 40_000.0, 0.0, 1.5)
        undir_feat[:, 1] = np.clip(twin.observed_utilization, 0.0, 1.5)
        undir_feat[:, 2] = np.clip(
            (twin.effective_delay_ms + twin.observed_queuing_delay_ms) / 100.0, 0.0, 2.0
        )
        undir_feat[:, 3] = np.clip(twin.observed_packet_loss, 0.0, 1.0)
        undir_feat[:, 4] = np.clip(twin.edge_burst_volatility * 4.0, 0.0, 1.5)
        undir_feat[:, 5] = np.clip(twin.transit_cost_per_gbps / 15.0, 0.0, 1.0)
        undir_feat[:, 6] = twin.link_up_mask.astype(np.float32)

        edge_np = np.zeros((self.total_dir_edges, e_dim), dtype=np.float32)
        edge_np[0 : 2 * self.num_undir_edges : 2] = undir_feat
        edge_np[1 : 2 * self.num_undir_edges : 2] = undir_feat
        # Star edges carry neutral [capacity=1.0, up=1.0] attributes
        edge_np[2 * self.num_undir_edges :, 0] = 1.0
        edge_np[2 * self.num_undir_edges :, 6] = 1.0

        pair = (twin.current_src, twin.current_dst)
        p_undir_lists = twin.path_edge_indices.get(pair, [])
        max_hops = max((len(p) for p in p_undir_lists), default=1)
        max_hops = max(max_hops, 1)

        path_dir = np.zeros((self.k_paths, max_hops), dtype=np.int64)
        path_mask = np.zeros((self.k_paths, max_hops), dtype=bool)
        for k_idx, e_list in enumerate(p_undir_lists[: self.k_paths]):
            for h_idx, undir_e in enumerate(e_list):
                path_dir[k_idx, h_idx] = self.undir_to_fwd_idx[undir_e]
                path_mask[k_idx, h_idx] = True

        pref = (
            preference_vec.astype(np.float32)
            if preference_vec is not None
            else twin.preference.to_array()
        )
        src_i = twin.node_to_idx[twin.current_src]
        dst_i = twin.node_to_idx[twin.current_dst]
        valid_mask = twin.current_valid_action_mask()

        return GraphTensorBatch(
            node_x=torch.from_numpy(node_np).unsqueeze(0).to(dev),
            edge_index=self.edge_index.to(dev),
            edge_attr=torch.from_numpy(edge_np).unsqueeze(0).to(dev),
            hop_dist=self.hop_dist.to(dev),
            path_dir_edges=torch.from_numpy(path_dir).unsqueeze(0).to(dev),
            path_edge_mask=torch.from_numpy(path_mask).unsqueeze(0).to(dev),
            src_dst=torch.tensor([[src_i, dst_i]], dtype=torch.long, device=dev),
            preference=torch.from_numpy(pref).unsqueeze(0).to(dev),
            valid_action_mask=torch.from_numpy(valid_mask).unsqueeze(0).to(dev),
        )

    @staticmethod
    def collate(batches: list[GraphTensorBatch], device: torch.device) -> GraphTensorBatch:
        """Stack single-step GraphTensorBatch snapshots of the same topology into [B, ...]."""
        max_m = max(b.path_dir_edges.size(-1) for b in batches)
        B = len(batches)
        K = batches[0].path_dir_edges.size(1)

        padded_edges = torch.zeros((B, K, max_m), dtype=torch.long, device=device)
        padded_masks = torch.zeros((B, K, max_m), dtype=torch.bool, device=device)
        for i, b in enumerate(batches):
            m = b.path_dir_edges.size(-1)
            padded_edges[i, :, :m] = b.path_dir_edges[0].to(device)
            padded_masks[i, :, :m] = b.path_edge_mask[0].to(device)

        return GraphTensorBatch(
            node_x=torch.cat([b.node_x.to(device) for b in batches], dim=0),
            edge_index=batches[0].edge_index.to(device),
            edge_attr=torch.cat([b.edge_attr.to(device) for b in batches], dim=0),
            hop_dist=batches[0].hop_dist.to(device),
            path_dir_edges=padded_edges,
            path_edge_mask=padded_masks,
            src_dst=torch.cat([b.src_dst.to(device) for b in batches], dim=0),
            preference=torch.cat([b.preference.to(device) for b in batches], dim=0),
            valid_action_mask=torch.cat(
                [b.valid_action_mask.to(device) for b in batches], dim=0
            ),
        )


def batched_edge_softmax(
    scores: torch.Tensor, dst_index: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """Numerically stable segment softmax over incoming edges for batched graphs.

    scores: [B, E, H]
    dst_index: [E] in [0, num_nodes - 1]
    returns: [B, E, H]
    """
    B, _, H = scores.shape
    idx_exp = dst_index.view(1, -1, 1).expand(B, -1, H)

    max_per_node = torch.full(
        (B, num_nodes, H), -1e9, dtype=scores.dtype, device=scores.device
    )
    max_per_node.scatter_reduce_(1, idx_exp, scores, reduce="amax", include_self=True)
    shifted = scores - max_per_node.gather(1, idx_exp)
    exp_scores = torch.exp(torch.clamp(shifted, min=-30.0, max=20.0))

    sum_per_node = torch.zeros(
        (B, num_nodes, H), dtype=scores.dtype, device=scores.device
    )
    sum_per_node.scatter_add_(1, idx_exp, exp_scores)
    denom = sum_per_node.gather(1, idx_exp).clamp(min=1e-9)
    return exp_scores / denom


class SpatialTransformerLayer(nn.Module):
    """Multi-head Spatial Graph Attention layer with edge attributes and distance bias."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        edge_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dropout = dropout

        self.lin_q = nn.Linear(hidden_dim, hidden_dim)
        self.lin_k = nn.Linear(hidden_dim, hidden_dim)
        self.lin_v = nn.Linear(hidden_dim, hidden_dim)
        self.lin_edge = nn.Linear(edge_dim, hidden_dim)
        self.spatial_bias = nn.Embedding(8, num_heads)
        self.lin_out = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        hop_dist: torch.Tensor,
    ) -> torch.Tensor:
        """x: [B, N_tot, H], edge_index: [2, E], edge_attr: [B, E, edge_dim]."""
        B, N_tot, _ = x.shape
        H, C = self.num_heads, self.head_dim

        q = self.lin_q(x).view(B, N_tot, H, C)
        k = self.lin_k(x).view(B, N_tot, H, C)
        v = self.lin_v(x).view(B, N_tot, H, C)

        src_idx = edge_index[0]
        dst_idx = edge_index[1]

        q_dst = q[:, dst_idx]  # [B, E, H, C]
        k_src = k[:, src_idx]  # [B, E, H, C]
        v_src = v[:, src_idx]  # [B, E, H, C]

        e_proj = self.lin_edge(edge_attr).view(B, -1, H, C)
        attn_scores = ((q_dst * (k_src + e_proj)).sum(dim=-1)) / (C ** 0.5)  # [B, E, H]
        psi = self.spatial_bias(torch.clamp(hop_dist, 0, 7)).unsqueeze(0)    # [1, E, H]
        attn_scores = attn_scores + psi

        alpha = batched_edge_softmax(attn_scores, dst_idx, N_tot)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        messages = (v_src + e_proj) * alpha.unsqueeze(-1)  # [B, E, H, C]
        messages_flat = messages.reshape(B, -1, H * C)

        agg = torch.zeros_like(x)
        dst_exp = dst_idx.view(1, -1, 1).expand(B, -1, H * C)
        agg.scatter_add_(1, dst_exp, messages_flat)
        return self.lin_out(agg)


class SpatialGraphTransformer(nn.Module):
    """Topology-agnostic Graph Transformer state encoder with virtual star pooling."""

    def __init__(self, cfg: GraphModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.node_embed = nn.Linear(cfg.node_feat_dim + 1, cfg.hidden_dim)
        self.layers = nn.ModuleList(
            [
                SpatialTransformerLayer(
                    hidden_dim=cfg.hidden_dim,
                    num_heads=cfg.num_heads,
                    edge_dim=cfg.edge_feat_dim,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(cfg.hidden_dim) for _ in range(cfg.num_layers)]
        )
        self.global_proj = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )

    def forward(self, batch: GraphTensorBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (z_global [B, H], node_embs [B, N+1, H])."""
        x = self.node_embed(batch.node_x)
        for layer, norm in zip(self.layers, self.norms, strict=False):
            x = norm(
                x
                + F.gelu(
                    layer(x, batch.edge_index, batch.edge_attr, batch.hop_dist)
                )
            )

        # Combine mean real-node embedding with virtual star-node global token
        real_mean = x[:, :-1, :].mean(dim=1)
        star_token = x[:, -1, :]
        z_global = self.global_proj(torch.cat([real_mean, star_token], dim=-1))
        return z_global, x
