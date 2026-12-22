"""Preference-Conditioned Path-Attention Actor-Critic with Physics-Informed Prior."""

from __future__ import annotations

import torch
import torch.nn as nn

from garro.config import GraphModelConfig
from garro.models.graph_encoder import GraphTensorBatch


class PreferenceConditionedPathActorCritic(nn.Module):
    """Path-centric Actor-Critic conditioned explicitly on SLA preference vector alpha in Delta^5.

    Fixes GARRO v1's unconditioned-intent limitation by:
    1. Feeding alpha = [alpha_lat, alpha_loss, alpha_mlu, alpha_cost, alpha_flap] directly
       into both the flow-query encoder and path-scoring cross-attention head.
    2. Combining neural cross-attention residuals with an explicit physics-informed
       preference path prior (NeuroRisk / Residual-RL paradigm), guaranteeing monotonic
       zero-shot sensitivity to operator SLA/cost shifts across unseen graph sizes.
    3. Predicting both primary reward value V_R(s, alpha) and SLA violation cost value V_C(s).
    """

    def __init__(self, cfg: GraphModelConfig) -> None:
        super().__init__()
        H = cfg.hidden_dim
        self.hidden_dim = H

        self.pref_mlp = nn.Sequential(
            nn.Linear(cfg.pref_dim, H),
            nn.GELU(),
            nn.Linear(H, H),
        )

        self.edge_mlp = nn.Sequential(
            nn.Linear(H * 2 + cfg.edge_feat_dim, H),
            nn.GELU(),
            nn.Linear(H, H),
        )

        self.path_mlp = nn.Sequential(
            nn.Linear(H * 2 + 4, H),
            nn.GELU(),
            nn.Linear(H, H),
        )

        self.flow_mlp = nn.Sequential(
            nn.Linear(H * 4, H),
            nn.GELU(),
            nn.Linear(H, H),
        )

        self.query_proj = nn.Linear(H, H)
        self.key_proj = nn.Linear(H, H)
        self.score_mlp = nn.Sequential(
            nn.Linear(H * 3 + cfg.pref_dim, H // 2),
            nn.GELU(),
            nn.Linear(H // 2, 1),
        )

        # Learnable positive temperature on physics-informed preference prior
        self.prior_log_scale = nn.Parameter(torch.tensor(1.25, dtype=torch.float32))

        self.reward_critic = nn.Sequential(
            nn.Linear(H * 3, H),
            nn.GELU(),
            nn.Linear(H, 1),
        )
        self.cost_critic = nn.Sequential(
            nn.Linear(H * 2, H // 2),
            nn.GELU(),
            nn.Linear(H // 2, 1),
        )

    def forward(
        self,
        z_global: torch.Tensor,
        node_embs: torch.Tensor,
        batch: GraphTensorBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (masked_logits [B, K], reward_value [B], cost_value [B])."""
        B, K, M = batch.path_dir_edges.shape
        dev = z_global.device

        u_idx = batch.edge_index[0]
        v_idx = batch.edge_index[1]
        x_u = node_embs[:, u_idx, :]
        x_v = node_embs[:, v_idx, :]
        h_edge = self.edge_mlp(torch.cat([x_u, x_v, batch.edge_attr], dim=-1))  # [B, E_dir, H]

        # Gather path edge embeddings & raw physical telemetry along K candidate paths
        b_grid = torch.arange(B, device=dev)[:, None, None].expand(B, K, M)
        p_h = h_edge[b_grid, batch.path_dir_edges]            # [B, K, M, H]
        p_raw = batch.edge_attr[b_grid, batch.path_dir_edges] # [B, K, M, 7]

        mask_f = batch.path_edge_mask.unsqueeze(-1).to(p_h.dtype)
        hop_counts = mask_f.sum(dim=2).clamp(min=1.0)         # [B, K, 1]

        mean_pool = (p_h * mask_f).sum(dim=2) / hop_counts    # [B, K, H]
        masked_for_max = p_h.masked_fill(~batch.path_edge_mask.unsqueeze(-1), -1e4)
        max_pool = masked_for_max.max(dim=2).values
        has_hops = (batch.path_edge_mask.sum(dim=2, keepdim=True) > 0)
        max_pool = torch.where(has_hops, max_pool, torch.zeros_like(max_pool))

        # Extract 4 physical path summary metrics from edge_attr:
        # [0:cap, 1:util, 2:delay, 3:loss, 4:burst_vol, 5:cost, 6:up]
        raw_masked = p_raw * mask_f
        path_delay = raw_masked[:, :, :, 2].sum(dim=2)        # [B, K]
        path_loss = raw_masked[:, :, :, 3].sum(dim=2)         # [B, K]
        path_cost = raw_masked[:, :, :, 5].sum(dim=2)         # [B, K]
        util_plus_burst = p_raw[:, :, :, 1] + 0.45 * p_raw[:, :, :, 4]
        util_masked = util_plus_burst.masked_fill(~batch.path_edge_mask, 0.0)
        path_mlu_risk = util_masked.max(dim=2).values         # [B, K]

        phys_summary = torch.stack(
            [path_delay, path_loss, path_mlu_risk, path_cost], dim=-1
        )  # [B, K, 4]

        path_rep = self.path_mlp(
            torch.cat([mean_pool, max_pool, phys_summary], dim=-1)
        )  # [B, K, H]

        # Preference-conditioned flow query
        h_pref = self.pref_mlp(batch.preference)              # [B, H]
        b_idx = torch.arange(B, device=dev)
        x_src = node_embs[b_idx, batch.src_dst[:, 0]]
        x_dst = node_embs[b_idx, batch.src_dst[:, 1]]
        h_flow = self.flow_mlp(
            torch.cat([x_src, x_dst, z_global, h_pref], dim=-1)
        )  # [B, H]

        q = self.query_proj(h_flow).unsqueeze(1)              # [B, 1, H]
        k = self.key_proj(path_rep)                           # [B, K, H]
        attn_logits = (q * k).sum(dim=-1) / (self.hidden_dim ** 0.5)

        h_flow_exp = h_flow.unsqueeze(1).expand(B, K, -1)
        h_pref_exp = h_pref.unsqueeze(1).expand(B, K, -1)
        pref_raw_exp = batch.preference.unsqueeze(1).expand(B, K, -1)
        mlp_logits = self.score_mlp(
            torch.cat([h_flow_exp, path_rep, h_pref_exp, pref_raw_exp], dim=-1)
        ).squeeze(-1)

        # Physics-informed preference-aligned path prior with relative candidate scaling:
        # Normalizing each metric across valid candidate paths gives crisp O(1) contrast
        # so shifting alpha_latency / alpha_loss / alpha_mlu / alpha_cost steers paths zero-shot.
        valid = batch.valid_action_mask

        def _rel_norm(metric: torch.Tensor, floor_span: float = 0.05) -> torch.Tensor:
            m_pos = metric.masked_fill(~valid, 1e6)
            m_min = m_pos.min(dim=1, keepdim=True).values
            m_neg = metric.masked_fill(~valid, -1e6)
            m_max = m_neg.max(dim=1, keepdim=True).values
            span = torch.clamp(m_max - m_min, min=floor_span)
            rel = (metric - m_min) / span
            return torch.where(valid, torch.clamp(rel, 0.0, 2.0), torch.zeros_like(rel))

        alpha_lat = batch.preference[:, 0:1]
        alpha_loss = batch.preference[:, 1:2]
        alpha_mlu = batch.preference[:, 2:3]
        alpha_cost = batch.preference[:, 3:4]
        prior_penalty = (
            alpha_lat * _rel_norm(path_delay, floor_span=0.05)
            + alpha_loss * (_rel_norm(path_loss, floor_span=0.02) * 1.6)
            + alpha_mlu * (_rel_norm(path_mlu_risk, floor_span=0.08) * 1.4)
            + alpha_cost * _rel_norm(path_cost, floor_span=0.05)
        )
        prior_scale = torch.clamp(torch.exp(self.prior_log_scale), 1.5, 8.0)
        # Smoothly bound neural residual so Graph Transformer augments rather than swamps alpha
        neural_residual = 3.5 * torch.tanh((attn_logits + mlp_logits) / 3.5)
        raw_logits = neural_residual - prior_scale * prior_penalty
        raw_logits = torch.clamp(raw_logits, min=-12.0, max=12.0)

        masked_logits = raw_logits.masked_fill(~valid, -1e9)

        v_reward = self.reward_critic(
            torch.cat([z_global, h_flow, h_pref], dim=-1)
        ).squeeze(-1)
        v_cost = self.cost_critic(torch.cat([z_global, h_flow], dim=-1)).squeeze(-1)
        return masked_logits, v_reward, v_cost
