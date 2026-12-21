"""Immutable configuration and SLA preference schemas for GARRO v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SLAPreference(BaseModel):
    """5-axis operator SLA and economic routing preference vector (sums to 1.0)."""

    model_config = ConfigDict(frozen=True)

    alpha_latency: float = Field(default=0.30, ge=0.0, le=1.0)
    alpha_loss: float = Field(default=0.25, ge=0.0, le=1.0)
    alpha_mlu: float = Field(default=0.25, ge=0.0, le=1.0)
    alpha_cost: float = Field(default=0.10, ge=0.0, le=1.0)
    alpha_flap: float = Field(default=0.10, ge=0.0, le=1.0)

    def normalized(self) -> SLAPreference:
        """Return a new SLAPreference whose five weights sum strictly to 1.0."""
        total = (
            self.alpha_latency
            + self.alpha_loss
            + self.alpha_mlu
            + self.alpha_cost
            + self.alpha_flap
        )
        if total <= 1e-9:
            return SLAPreference()
        return SLAPreference(
            alpha_latency=self.alpha_latency / total,
            alpha_loss=self.alpha_loss / total,
            alpha_mlu=self.alpha_mlu / total,
            alpha_cost=self.alpha_cost / total,
            alpha_flap=self.alpha_flap / total,
        )

    def to_array(self) -> np.ndarray:
        """Return normalized float32 numpy vector of shape (5,)."""
        norm = self.normalized()
        return np.array(
            [
                norm.alpha_latency,
                norm.alpha_loss,
                norm.alpha_mlu,
                norm.alpha_cost,
                norm.alpha_flap,
            ],
            dtype=np.float32,
        )

    @classmethod
    def from_preset(cls, preset: str) -> SLAPreference:
        """Return a verified operator NOC preset."""
        presets: dict[str, SLAPreference] = {
            "balanced": cls(
                alpha_latency=0.28,
                alpha_loss=0.24,
                alpha_mlu=0.26,
                alpha_cost=0.12,
                alpha_flap=0.10,
            ),
            "low_latency": cls(
                alpha_latency=0.55,
                alpha_loss=0.20,
                alpha_mlu=0.12,
                alpha_cost=0.05,
                alpha_flap=0.08,
            ),
            "subsea_emergency": cls(
                alpha_latency=0.20,
                alpha_loss=0.45,
                alpha_mlu=0.22,
                alpha_cost=0.03,
                alpha_flap=0.10,
            ),
            "ixpn_cost_saver": cls(
                alpha_latency=0.18,
                alpha_loss=0.15,
                alpha_mlu=0.20,
                alpha_cost=0.39,
                alpha_flap=0.08,
            ),
            "bulk_dc_sync": cls(
                alpha_latency=0.10,
                alpha_loss=0.20,
                alpha_mlu=0.48,
                alpha_cost=0.10,
                alpha_flap=0.12,
            ),
        }
        key = preset.strip().lower()
        if key not in presets:
            valid = ", ".join(sorted(presets))
            raise ValueError(f"Unknown SLA preset '{preset}'. Expected one of: {valid}")
        return presets[key].normalized()

    @classmethod
    def sample_dirichlet(cls, rng: np.random.Generator) -> SLAPreference:
        """Sample a random preference vector from Dirichlet(1,...,1) for universal training."""
        vec = rng.dirichlet(np.ones(5, dtype=np.float64))
        return cls(
            alpha_latency=float(vec[0]),
            alpha_loss=float(vec[1]),
            alpha_mlu=float(vec[2]),
            alpha_cost=float(vec[3]),
            alpha_flap=float(vec[4]),
        ).normalized()


class TwinPhysicsConfig(BaseModel):
    """Stateful multi-flow digital twin simulation parameters."""

    model_config = ConfigDict(frozen=True)

    topology: Literal["wa_interconnect", "cloud_leaf_spine", "geant2", "nsfnet"] = (
        "wa_interconnect"
    )
    leaf_spine_k: int = Field(default=4, ge=4, le=16)
    k_paths: int = Field(default=4, ge=2, le=12)
    max_steps: int = Field(default=96, ge=8, le=2000)
    buffer_capacity_pkts: int = Field(default=64, ge=8, le=2048)
    tick_seconds: float = Field(default=1.0, gt=0.0, le=300.0)
    telemetry_lag_ticks: int = Field(default=2, ge=0, le=20)
    telemetry_noise_std: float = Field(default=0.02, ge=0.0, le=0.25)
    flow_persistence: float = Field(default=0.76, ge=0.0, le=0.98)
    elephant_prob: float = Field(default=0.18, ge=0.0, le=0.95)
    elephant_threshold_mbps: float = Field(default=500.0, gt=0.0)
    burst_volatility_window: int = Field(default=8, ge=2, le=64)
    load_scale: float = Field(default=1.0, gt=0.05, le=4.0)
    active_commodities_per_tick: int = Field(default=8, ge=1, le=64)
    enable_fault_events: bool = True

    @model_validator(mode="after")
    def _validate_even_k(self) -> TwinPhysicsConfig:
        if self.leaf_spine_k % 2 != 0:
            raise ValueError(f"leaf_spine_k must be even, got {self.leaf_spine_k}")
        return self


class SafetyShieldConfig(BaseModel):
    """Deterministic gray-box guardrail settings."""

    model_config = ConfigDict(frozen=True)

    max_safe_utilization: float = Field(default=0.92, gt=0.3, le=1.0)
    flap_hysteresis_gain: float = Field(default=0.03, ge=0.0, le=0.5)
    min_hold_ticks: int = Field(default=2, ge=0, le=30)
    enable_fast_failover: bool = True


class GraphModelConfig(BaseModel):
    """Spatial Graph Transformer & Preference-Conditioned Actor-Critic hyperparameters."""

    model_config = ConfigDict(frozen=True)

    node_feat_dim: int = 8
    edge_feat_dim: int = 7
    pref_dim: int = 5
    hidden_dim: int = Field(default=128, ge=32, le=512)
    num_heads: int = Field(default=4, ge=1, le=16)
    num_layers: int = Field(default=3, ge=1, le=8)
    dropout: float = Field(default=0.10, ge=0.0, le=0.5)

    @model_validator(mode="after")
    def _validate_heads(self) -> GraphModelConfig:
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        return self


class SafePPOConfig(BaseModel):
    """Lagrangian Constrained PPO training hyperparameters."""

    model_config = ConfigDict(frozen=True)

    lr_actor: float = Field(default=2.5e-4, gt=0.0, le=1e-2)
    lr_critic: float = Field(default=5.0e-4, gt=0.0, le=1e-2)
    lr_lagrange: float = Field(default=0.04, ge=0.0, le=1.0)
    gamma: float = Field(default=0.96, ge=0.5, le=0.999)
    gae_lambda: float = Field(default=0.95, ge=0.5, le=1.0)
    clip_epsilon: float = Field(default=0.15, gt=0.01, le=0.5)
    update_epochs: int = Field(default=4, ge=1, le=20)
    batch_size: int = Field(default=64, ge=8, le=2048)
    rollout_steps: int = Field(default=256, ge=16, le=16384)
    entropy_coef: float = Field(default=0.015, ge=0.0, le=0.2)
    target_kl: float = Field(default=0.03, gt=0.0, le=0.5)
    sla_max_loss_pct: float = Field(default=0.50, ge=0.0, le=20.0)
    sla_max_p99_ms: float = Field(default=115.0, gt=1.0, le=1000.0)
    randomize_preferences: bool = True


class IntentLLMConfig(BaseModel):
    """Optional supervisory LLM intent parser configuration."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = False
    provider: Literal["offline", "groq", "gemini", "openai", "ollama"] = "offline"
    model: str = "llama-3.3-70b-versatile"
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    timeout_seconds: float = Field(default=5.0, gt=0.5, le=30.0)
    ollama_base_url: str = "http://127.0.0.1:11434"


class GarroConfig(BaseModel):
    """Master immutable GARRO v2 configuration."""

    model_config = ConfigDict(frozen=True)

    seed: int = 42
    preference: SLAPreference = Field(default_factory=SLAPreference)
    twin: TwinPhysicsConfig = Field(default_factory=TwinPhysicsConfig)
    shield: SafetyShieldConfig = Field(default_factory=SafetyShieldConfig)
    model: GraphModelConfig = Field(default_factory=GraphModelConfig)
    ppo: SafePPOConfig = Field(default_factory=SafePPOConfig)
    intent: IntentLLMConfig = Field(default_factory=IntentLLMConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> GarroConfig:
        """Load and validate an immutable GarroConfig from a YAML file."""
        cfg_path = Path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"YAML root must be a mapping in {cfg_path}")
        return cls.model_validate(raw)

    def with_overrides(self, **updates: Any) -> GarroConfig:
        """Return a new validated GarroConfig with deep section overrides applied."""
        merged = self.model_dump()
        for key, value in updates.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        return GarroConfig.model_validate(merged)
