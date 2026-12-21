"""Vectorized finite-buffer M/M/1/K queueing and link degradation physics."""

from __future__ import annotations

import numpy as np


def compute_mm1k_link_metrics(
    load_mbps: np.ndarray,
    capacity_mbps: np.ndarray,
    buffer_pkts: int,
    base_delay_ms: np.ndarray,
    extra_loss_pct: np.ndarray,
    up_mask: np.ndarray,
    avg_pkt_kb: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute utilization, packet loss ratio [0,1], queuing delay (ms), and buffer occupancy [0,1].

    Handles underloaded (rho < 1), critical (rho == 1), overloaded (rho > 1),
    partial brownout, and hard link-cut (up == False) regimes cleanly without NaNs.
    """
    eps = 1e-9
    safe_cap = np.maximum(capacity_mbps, eps)
    raw_rho = np.where(up_mask, np.maximum(load_mbps, 0.0) / safe_cap, 0.0)

    K = float(max(buffer_pkts, 4))
    rho1_mask = np.abs(raw_rho - 1.0) < 1e-4

    # Avoid numerical overflow when raw_rho > 1 by rewriting for rho > 1 via inv_rho = 1 / rho
    over_mask = raw_rho > 1.0 + 1e-4
    under_rho = np.clip(np.where(rho1_mask | over_mask, 0.5, raw_rho), 0.0, 0.9999)

    # Underloaded regime: 0 <= rho < 1
    rho_k = np.power(under_rho, K)
    rho_k1 = rho_k * under_rho
    denom_u = np.maximum(1.0 - rho_k1, eps)
    p_loss_under = ((1.0 - under_rho) / denom_u) * rho_k
    eq_under = (
        under_rho * (1.0 - (K + 1.0) * rho_k + K * rho_k1)
    ) / np.maximum((1.0 - under_rho) * denom_u, eps)

    # Overloaded regime: rho > 1 using inv = 1 / rho < 1
    over_rho = np.where(over_mask, np.minimum(raw_rho, 20.0), 2.0)
    inv = 1.0 / over_rho
    inv_k = np.power(inv, K)
    inv_k1 = inv_k * inv
    denom_o = np.maximum(1.0 - inv_k1, eps)
    p_loss_over = (1.0 - inv) / denom_o
    eq_over = K - (
        inv * (1.0 - (K + 1.0) * inv_k + K * inv_k1)
    ) / np.maximum((1.0 - inv) * denom_o, eps)

    # Critical regime: rho ~= 1
    p_loss_1 = np.full_like(raw_rho, 1.0 / (K + 1.0))
    eq_1 = np.full_like(raw_rho, K / 2.0)

    p_queue = np.where(rho1_mask, p_loss_1, np.where(over_mask, p_loss_over, p_loss_under))
    e_q = np.where(rho1_mask, eq_1, np.where(over_mask, eq_over, eq_under))

    p_queue = np.clip(p_queue, 0.0, 1.0)
    e_q = np.clip(e_q, 0.0, K)
    buf_occ = np.where(up_mask, e_q / K, 1.0)

    # Combine queueing overflow probability with physical brownout packet loss
    brownout_ratio = np.clip(extra_loss_pct / 100.0, 0.0, 1.0)
    combined_loss = 1.0 - (1.0 - p_queue) * (1.0 - brownout_ratio)
    packet_loss = np.where(up_mask, np.clip(combined_loss, 0.0, 1.0), 1.0)

    # Service rate mu in packets/sec: capacity_mbps * 1000 kbps / avg_pkt_kb
    mu_pps = np.maximum((safe_cap * 1000.0) / avg_pkt_kb, 1.0)
    lam_eff_pps = np.maximum(raw_rho * mu_pps * (1.0 - p_queue), 1.0)
    queuing_delay_ms = np.where(
        up_mask & (raw_rho > 1e-4),
        np.clip((e_q / lam_eff_pps) * 1000.0, 0.0, 350.0),
        np.where(up_mask, 0.0, 500.0),
    )

    utilization = np.where(up_mask, np.clip(raw_rho, 0.0, 1.5), 1.0)
    _ = base_delay_ms  # kept in signature for clean total-delay caller composition
    return (
        utilization.astype(np.float32),
        packet_loss.astype(np.float32),
        queuing_delay_ms.astype(np.float32),
        buf_occ.astype(np.float32),
    )
