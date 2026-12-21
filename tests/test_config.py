"""Unit tests for GARRO v2 immutable configuration and SLA preference schemas."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from garro.cli import app
from garro.config import GarroConfig, SLAPreference


def test_sla_preference_immutability_and_normalization() -> None:
    with pytest.raises(ValidationError):
        SLAPreference(alpha_latency=2.0)  # exceeds 1.0 bound

    unnorm = SLAPreference(
        alpha_latency=0.4,
        alpha_loss=0.2,
        alpha_mlu=0.2,
        alpha_cost=0.0,
        alpha_flap=0.0,
    )
    norm = unnorm.normalized()
    assert norm is not unnorm
    vec = norm.to_array()
    assert vec.shape == (5,)
    assert np.isclose(float(vec.sum()), 1.0, atol=1e-6)
    assert np.isclose(norm.alpha_latency, 0.5)

    with pytest.raises(ValidationError):
        norm.alpha_latency = 0.9  # type: ignore[misc]


def test_sla_presets_and_dirichlet_sampling() -> None:
    for preset_name in (
        "balanced",
        "low_latency",
        "subsea_emergency",
        "ixpn_cost_saver",
        "bulk_dc_sync",
    ):
        pref = SLAPreference.from_preset(preset_name)
        assert np.isclose(float(pref.to_array().sum()), 1.0)

    with pytest.raises(ValueError, match="Unknown SLA preset"):
        SLAPreference.from_preset("nonexistent")

    rng = np.random.default_rng(123)
    sampled = SLAPreference.sample_dirichlet(rng)
    assert np.isclose(float(sampled.to_array().sum()), 1.0)


def test_yaml_loading_and_immutable_overrides() -> None:
    root = Path(__file__).resolve().parents[1]
    default_cfg = GarroConfig.from_yaml(root / "configs" / "default.yaml")
    wa_cfg = GarroConfig.from_yaml(root / "configs" / "wa_interconnect.yaml")
    dcn_cfg = GarroConfig.from_yaml(root / "configs" / "cloud_leaf_spine.yaml")

    assert default_cfg.twin.topology == "wa_interconnect"
    assert wa_cfg.preference.alpha_cost == pytest.approx(0.18)
    assert dcn_cfg.twin.topology == "cloud_leaf_spine"

    updated = dcn_cfg.with_overrides(twin={"leaf_spine_k": 8, "telemetry_lag_ticks": 4})
    assert dcn_cfg.twin.leaf_spine_k == 4
    assert updated.twin.leaf_spine_k == 8
    assert updated.twin.telemetry_lag_ticks == 4

    with pytest.raises(ValueError, match="must be even"):
        dcn_cfg.with_overrides(twin={"leaf_spine_k": 5})


def test_cli_version_and_presets() -> None:
    runner = CliRunner()
    res_ver = runner.invoke(app, ["version"])
    assert res_ver.exit_code == 0
    assert "2.0.0" in res_ver.stdout

    res_pre = runner.invoke(app, ["presets"])
    assert res_pre.exit_code == 0
    assert "ixpn_cost_saver" in res_pre.stdout
