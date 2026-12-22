"""Lagrangian Constrained Safe PPO Agent with Preference Conditioning and Safety Shield."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import lfilter
from torch.distributions import Categorical

from garro.config import GarroConfig, SLAPreference
from garro.models.actor_critic import PreferenceConditionedPathActorCritic
from garro.models.graph_encoder import (
    GraphTensorBatch,
    SpatialGraphTransformer,
    TopologyTensorCompiler,
)
from garro.models.safety_shield import GrayBoxSafetyShield
from garro.twin.env import StatefulRoutingTwin


def best_compute_device() -> torch.device:
    """Auto-select CUDA > Apple MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Generalized Advantage Estimation via O(T) IIR filter."""
    T = len(rewards)
    if T == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    adv = np.zeros(T, dtype=np.float64)
    next_vals = np.append(values[1:], last_value)
    non_terminal = 1.0 - dones.astype(np.float64)
    deltas = rewards + gamma * next_vals * non_terminal - values

    # Segment across episode boundaries so returns never bleed across resets
    done_indices = np.where(dones)[0]
    starts = np.concatenate(([0], done_indices + 1))
    ends = np.concatenate((done_indices + 1, [T]))
    discount = gamma * gae_lambda

    for s, e in zip(starts, ends, strict=False):
        if s >= e:
            continue
        seg = deltas[s:e][::-1]
        adv[s:e] = lfilter([1.0], [1.0, -discount], seg)[::-1]

    returns = adv + values
    return adv.astype(np.float32), returns.astype(np.float32)


@dataclass(frozen=True)
class PolicyDecision:
    """Explainable decision snapshot for NOC Studio, Advisor Mode, and CLI Audit."""

    split_weights: np.ndarray
    selected_path_idx: int
    raw_logits: np.ndarray
    neural_probs: np.ndarray
    shield_intervened: bool
    shield_reason: str
    projected_mlu: float
    inference_ms: float
    candidate_paths: list[list[int]]
    preference: SLAPreference


class SafeLagrangianPPOAgent:
    """Unified Gray-Box Graph-Attention Safe PPO Agent for GARRO v2."""

    def __init__(
        self,
        config: GarroConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = config or GarroConfig()
        self.device = device or best_compute_device()

        self.encoder = SpatialGraphTransformer(self.cfg.model).to(self.device)
        self.ac = PreferenceConditionedPathActorCritic(self.cfg.model).to(self.device)
        self.shield = GrayBoxSafetyShield(self.cfg.shield)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": self.encoder.parameters(), "lr": self.cfg.ppo.lr_actor},
                {"params": self.ac.parameters(), "lr": self.cfg.ppo.lr_actor},
            ],
            weight_decay=1e-4,
        )

        self.lambda_sla: float = 0.0
        self.total_episodes_trained: int = 0
        self._train_rng = np.random.default_rng(self.cfg.seed)
        self._compilers: dict[tuple[int, int, int], TopologyTensorCompiler] = {}

    def _get_compiler(self, twin: StatefulRoutingTwin) -> TopologyTensorCompiler:
        key = (twin.num_nodes, twin.num_edges, twin.K)
        if key not in self._compilers:
            self._compilers[key] = TopologyTensorCompiler(twin)
        return self._compilers[key]

    @torch.no_grad()
    def predict_decision(
        self,
        twin: StatefulRoutingTwin,
        preference: SLAPreference | None = None,
        apply_shield: bool = True,
        temperature: float = 0.45,
    ) -> PolicyDecision:
        """Compute explainable multi-path split weights in sub-millisecond inference time."""
        t0 = time.perf_counter()
        self.encoder.eval()
        self.ac.eval()

        eff_pref = (preference or twin.preference).normalized()
        compiler = self._get_compiler(twin)
        batch = compiler.encode_step(
            twin, preference_vec=eff_pref.to_array(), device=self.device
        )

        z_glob, node_embs = self.encoder(batch)
        logits_t, _, _ = self.ac(z_glob, node_embs, batch)
        logits = logits_t[0].detach().cpu().numpy().astype(np.float32)

        scaled = logits / max(temperature, 0.05)
        scaled = scaled - float(np.max(scaled))
        exp_s = np.exp(np.clip(scaled, -30.0, 0.0))
        valid_mask = twin.current_valid_action_mask()
        exp_s = np.where(valid_mask, exp_s, 0.0)
        if float(exp_s.sum()) <= 1e-8:
            exp_s[0] = 1.0
        neural_probs = (exp_s / float(exp_s.sum())).astype(np.float32)

        # Prune tiny sub-4% tail buckets so OpenFlow group buckets remain clean
        clean_w = np.where(neural_probs >= 0.04, neural_probs, 0.0)
        if float(clean_w.sum()) <= 1e-6:
            clean_w = neural_probs
        clean_w = (clean_w / float(clean_w.sum())).astype(np.float32)

        pair = (twin.current_src, twin.current_dst)
        if apply_shield:
            prev_w = twin.active_splits.get(pair)
            last_chg = twin.last_change_step.get(pair, -999)
            obs_load = twin.observed_utilization * twin.effective_capacity_mbps
            shield_res = self.shield.enforce(
                proposed_weights=clean_w,
                path_edge_indices=twin.path_edge_indices.get(pair, []),
                link_load_mbps=obs_load,
                link_capacity_mbps=twin.effective_capacity_mbps,
                link_up_mask=twin.link_up_mask,
                demand_mbps=twin.current_demand_mbps,
                prev_weights=prev_w,
                steps_since_last_change=twin.step_count - last_chg,
                link_loss_ratio=twin.observed_packet_loss,
            )
            final_w = shield_res.weights
            intervened = shield_res.intervened
            reason = shield_res.reason
            proj_mlu = shield_res.projected_mlu
        else:
            final_w = clean_w
            intervened = False
            reason = "shield_disabled"
            proj_mlu = float(np.max(twin.observed_utilization))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PolicyDecision(
            split_weights=final_w,
            selected_path_idx=int(np.argmax(final_w)),
            raw_logits=logits,
            neural_probs=neural_probs,
            shield_intervened=intervened,
            shield_reason=reason,
            projected_mlu=proj_mlu,
            inference_ms=float(elapsed_ms),
            candidate_paths=[list(p) for p in twin.candidate_paths],
            preference=eff_pref,
        )

    def select_weights(self, twin: StatefulRoutingTwin) -> np.ndarray:
        """Uniform RoutingPolicy interface returning post-shield split weights."""
        return self.predict_decision(twin, apply_shield=True).split_weights

    def train_episodes(
        self,
        twin: StatefulRoutingTwin,
        episodes: int = 40,
        progress_callback: Callable[[int, float, float], None] | None = None,
    ) -> dict[str, Any]:
        """Train Preference-Conditioned Safe Lagrangian PPO in the stateful Digital Twin."""
        compiler = self._get_compiler(twin)

        buf_snaps: list[GraphTensorBatch] = []
        buf_actions: list[int] = []
        buf_logp: list[float] = []
        buf_rewards: list[float] = []
        buf_costs: list[float] = []
        buf_v_rew: list[float] = []
        buf_v_cost: list[float] = []
        buf_dones: list[bool] = []

        episode_rewards: list[float] = []
        episode_losses_pct: list[float] = []
        policy_losses: list[float] = []

        for ep in range(episodes):
            if self.cfg.ppo.randomize_preferences:
                ep_pref = SLAPreference.sample_dirichlet(self._train_rng)
            else:
                ep_pref = self.cfg.preference.normalized()

            ep_seed = self.cfg.seed + self.total_episodes_trained
            self.total_episodes_trained += 1
            twin.reset(seed=ep_seed, options={"preference": ep_pref})
            done = False
            ep_r = 0.0
            ep_loss_acc: list[float] = []

            while not done:
                self.encoder.eval()
                self.ac.eval()
                snap_cpu = compiler.encode_step(twin, device=torch.device("cpu"))
                snap = (
                    snap_cpu
                    if self.device.type == "cpu"
                    else compiler.encode_step(twin, device=self.device)
                )
                with torch.no_grad():
                    z_g, n_e = self.encoder(snap)
                    logits, v_r, v_c = self.ac(z_g, n_e, snap)
                    dist = Categorical(logits=logits[0])
                    act_t = dist.sample()
                    logp_t = dist.log_prob(act_t)

                action_idx = int(act_t.item())
                # Blend sampled discrete path with soft policy probabilities for split execution
                probs_np = torch.softmax(logits[0], dim=-1).cpu().numpy()
                one_hot = np.zeros_like(probs_np)
                one_hot[action_idx] = 1.0
                exec_split = 0.70 * one_hot + 0.30 * probs_np

                _, r, terminated, truncated, info = twin.step(exec_split)
                done = bool(terminated or truncated)
                kpis = info["kpis"]
                # Evaluate Lagrangian SLA cost strictly on controllable active-flow outcomes
                # so background untouched flows never saturate lambda_sla or drown out alpha.
                active_loss_excess = max(
                    0.0, kpis["active_flow_loss_pct"] - self.cfg.ppo.sla_max_loss_pct
                )
                active_lat_excess = max(
                    0.0, kpis["active_flow_latency_ms"] - self.cfg.ppo.sla_max_p99_ms
                )
                sla_cost = float(
                    np.clip(active_loss_excess / 5.0 + active_lat_excess / 40.0, 0.0, 2.0)
                )

                # Store exact pre-step state s_t in rollout buffer (on-policy PPO alignment)
                buf_snaps.append(snap_cpu)
                buf_actions.append(action_idx)
                buf_logp.append(float(logp_t.item()))
                buf_rewards.append(float(r))
                buf_costs.append(sla_cost)
                buf_v_rew.append(float(v_r[0].item()))
                buf_v_cost.append(float(v_c[0].item()))
                buf_dones.append(done)

                ep_r += float(r)
                ep_loss_acc.append(float(kpis["packet_loss_pct"]))

                if len(buf_snaps) >= self.cfg.ppo.rollout_steps:
                    p_loss = self._ppo_lagrangian_update(
                        buf_snaps,
                        buf_actions,
                        buf_logp,
                        buf_rewards,
                        buf_costs,
                        buf_v_rew,
                        buf_v_cost,
                        buf_dones,
                    )
                    policy_losses.append(p_loss)
                    buf_snaps.clear()
                    buf_actions.clear()
                    buf_logp.clear()
                    buf_rewards.clear()
                    buf_costs.clear()
                    buf_v_rew.clear()
                    buf_v_cost.clear()
                    buf_dones.clear()

            episode_rewards.append(ep_r)
            mean_ep_loss = float(np.mean(ep_loss_acc)) if ep_loss_acc else 0.0
            episode_losses_pct.append(mean_ep_loss)
            if progress_callback is not None:
                progress_callback(ep + 1, ep_r, mean_ep_loss)

        if len(buf_snaps) >= max(8, self.cfg.ppo.batch_size // 2):
            p_loss = self._ppo_lagrangian_update(
                buf_snaps,
                buf_actions,
                buf_logp,
                buf_rewards,
                buf_costs,
                buf_v_rew,
                buf_v_cost,
                buf_dones,
            )
            policy_losses.append(p_loss)

        return {
            "episode_rewards": episode_rewards,
            "episode_packet_loss_pct": episode_losses_pct,
            "policy_losses": policy_losses,
            "lambda_sla": self.lambda_sla,
        }

    def _ppo_lagrangian_update(
        self,
        snaps: list[GraphTensorBatch],
        actions: list[int],
        old_logp: list[float],
        rewards: list[float],
        costs: list[float],
        v_rew: list[float],
        v_cost: list[float],
        dones: list[bool],
    ) -> float:
        self.encoder.train()
        self.ac.train()

        rew_arr = np.asarray(rewards, dtype=np.float32)
        cost_arr = np.asarray(costs, dtype=np.float32)
        vr_arr = np.asarray(v_rew, dtype=np.float32)
        vc_arr = np.asarray(v_cost, dtype=np.float32)
        done_arr = np.asarray(dones, dtype=bool)

        adv_r, ret_r = compute_gae(
            rew_arr, vr_arr, done_arr, 0.0, self.cfg.ppo.gamma, self.cfg.ppo.gae_lambda
        )
        adv_c, ret_c = compute_gae(
            cost_arr, vc_arr, done_arr, 0.0, self.cfg.ppo.gamma, self.cfg.ppo.gae_lambda
        )

        # Smooth bounded dual ascent on Lagrange SLA multiplier (never drowns out adv_r)
        mean_violation = float(np.mean(cost_arr))
        if mean_violation > 0.05:
            self.lambda_sla = float(
                np.clip(self.lambda_sla + self.cfg.ppo.lr_lagrange * mean_violation, 0.0, 2.5)
            )
        else:
            self.lambda_sla = float(max(0.0, self.lambda_sla - 0.5 * self.cfg.ppo.lr_lagrange))

        adv_r_norm = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
        adv_c_norm = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)
        combined_adv = adv_r_norm - 0.35 * self.lambda_sla * adv_c_norm
        combined_adv = (combined_adv - combined_adv.mean()) / (combined_adv.std() + 1e-8)

        n_samples = len(snaps)
        act_t = torch.tensor(actions, dtype=torch.long, device=self.device)
        old_lp_t = torch.tensor(old_logp, dtype=torch.float32, device=self.device)
        adv_t = torch.tensor(combined_adv, dtype=torch.float32, device=self.device)
        ret_r_t = torch.tensor(ret_r, dtype=torch.float32, device=self.device)
        ret_c_t = torch.tensor(ret_c, dtype=torch.float32, device=self.device)

        total_ploss = 0.0
        n_updates = 0
        bsize = min(self.cfg.ppo.batch_size, n_samples)

        for _ in range(self.cfg.ppo.update_epochs):
            perm = np.random.permutation(n_samples)
            early_stop = False
            for start in range(0, n_samples, bsize):
                idx = perm[start : start + bsize]
                sub_batch = TopologyTensorCompiler.collate(
                    [snaps[int(i)] for i in idx], device=self.device
                )
                idx_t = torch.tensor(idx, dtype=torch.long, device=self.device)

                z_g, n_e = self.encoder(sub_batch)
                logits, pred_vr, pred_vc = self.ac(z_g, n_e, sub_batch)
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(act_t[idx_t])
                entropy = dist.entropy().mean()

                approx_kl = float((old_lp_t[idx_t] - new_lp).mean().item())
                if approx_kl > 1.5 * self.cfg.ppo.target_kl:
                    early_stop = True
                    break

                ratio = torch.exp(torch.clamp(new_lp - old_lp_t[idx_t], -10.0, 10.0))
                surr1 = ratio * adv_t[idx_t]
                surr2 = (
                    torch.clamp(
                        ratio,
                        1.0 - self.cfg.ppo.clip_epsilon,
                        1.0 + self.cfg.ppo.clip_epsilon,
                    )
                    * adv_t[idx_t]
                )
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = 0.5 * (
                    F.smooth_l1_loss(pred_vr, ret_r_t[idx_t])
                    + F.smooth_l1_loss(pred_vc, ret_c_t[idx_t])
                )
                loss = actor_loss + critic_loss - self.cfg.ppo.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.encoder.parameters()) + list(self.ac.parameters()),
                    max_norm=0.5,
                )
                self.optimizer.step()
                total_ploss += float(actor_loss.item())
                n_updates += 1

            if early_stop:
                break

        return total_ploss / max(n_updates, 1)

    def save(self, path: str | Path) -> Path:
        """Save checkpoint safely using primitive dicts + state_dicts (weights_only=True safe)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "2.0.0",
            "config": self.cfg.model_dump(),
            "lambda_sla": float(self.lambda_sla),
            "total_episodes_trained": int(self.total_episodes_trained),
            "encoder_state": self.encoder.state_dict(),
            "ac_state": self.ac.state_dict(),
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        config: GarroConfig | None = None,
        device: torch.device | None = None,
    ) -> SafeLagrangianPPOAgent:
        """Load checkpoint strictly with weights_only=True to prevent pickle exploits."""
        ckpt_path = Path(path)
        dev = device or best_compute_device()
        payload = torch.load(ckpt_path, map_location=dev, weights_only=True)
        saved_cfg = GarroConfig.model_validate(payload["config"])
        eff_cfg = config or saved_cfg
        agent = cls(config=eff_cfg, device=dev)
        agent.encoder.load_state_dict(payload["encoder_state"])
        agent.ac.load_state_dict(payload["ac_state"])
        agent.lambda_sla = float(payload.get("lambda_sla", 0.0))
        agent.total_episodes_trained = int(payload.get("total_episodes_trained", 0))
        return agent
