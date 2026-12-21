# Architecture & Scientific Design

GARRO v2 combines **topology-agnostic Graph Attention**, **preference-conditioned multi-objective reinforcement learning**, **Lagrangian SLA constraints**, and a **sub-millisecond deterministic safety shield**.

```mermaid
flowchart LR
    subgraph Plane_Ops["Supervisory NOC Plane"]
        Sliders["5D SLA & Cost Presets / Sliders"]
        LLM["Optional LLM Intent Translator"]
    end

    subgraph Plane_AI["GARRO v2 Gray-Box Decision Plane (<3 ms)"]
        Enc["Spatial Graph Transformer + Virtual Star Node"]
        Actor["Preference-Conditioned Path Actor-Critic pi(a | s, alpha)"]
        Shield["Gray-Box Safety Shield (<1 ms Capacity, Blackhole & Flap Guard)"]
    end

    subgraph Plane_Data["Two-Tier Hybrid SDN Forwarding"]
        T1["Tier 1: Hardware ECMP (Mice Flows)"]
        T2["Tier 2: OpenFlow 1.3 OFPGT_SELECT Split Groups + watch_port FF"]
    end

    Sliders --> Actor
    LLM -.->|"Air-gap safe fallback"| Actor
    Enc --> Actor
    Actor --> Shield
    Shield --> T2
```

---

## 1. Stateful Multi-Flow Digital Twin Physics

Earlier SDN-DRL simulators often reset background traffic to shortest-path OSPF on every step and assumed zero telemetry delay—allowing simple greedy heuristics to appear optimal. GARRO v2's `StatefulRoutingTwin` models realistic control-plane dynamics:

- **Persistent Split-Weight Allocations:** Active commodity split vectors $\mathbf{w}_{s,d} \in \Delta^K$ and link queue loads evolve across ticks with temporal persistence $\beta \in [0.7, 0.9]$.
- **Control-Plane Telemetry Lag ($\tau_{\text{lag}}$):** Controller observations (`observed_utilization`, `observed_packet_loss`, `observed_queuing_delay_ms`) pass through a configurable ring buffer + counter noise, exposing **herd-behavior route flapping** in greedy single-path policies like Hedera.
- **Rolling Burst-Volatility ($\sigma_{\text{burst}}$):** Following **MATE** (`arXiv:2611.01831v1`), each link tracks rolling demand standard deviation normalized by capacity so the encoder distinguishes stable high-load trunks from burst-prone edges.
- **Correlated Brownouts & Transit Economics:** Links support both hard fiber/cable cuts (`up = False`) and partial brownouts (reduced optical capacity + elevated non-congestion loss) alongside per-Gbps transit cost tiers.

---

## 2. Preference-Conditioned Policy $\pi_\theta(a \mid s, \boldsymbol{\alpha})$

Operators balance five competing operational objectives represented on the unit simplex $\boldsymbol{\alpha} \in \Delta^5$:

$$\boldsymbol{\alpha} = (\alpha_{\text{latency}}, \, \alpha_{\text{loss}}, \, \alpha_{\text{mlu}}, \, \alpha_{\text{cost}}, \, \alpha_{\text{flap}})$$

During offline training, GARRO v2 samples $\boldsymbol{\alpha} \sim \text{Dirichlet}(\mathbf{1})$ per episode and feeds $\boldsymbol{\alpha}$ directly into `PreferenceConditionedPathActorCritic`:

1. **Neural Cross-Attention Path Scorer:** Pools mean and max-bottleneck edge embeddings along all $K$ candidate paths and attends against the preference-modulated flow query $h_{\text{flow}}(x_{\text{src}}, x_{\text{dst}}, z_{\text{global}}, h_{\text{pref}})$.
2. **Physics-Informed Preference Path Prior:** Inspired by **NeuroRisk** (`arXiv:2605.12862v1`) and **DPQ Lipschitz Multi-Objective RL** (`arXiv:2505.00918v5`), combines neural cross-attention residuals with an explicit preference-weighted path telemetry prior, guaranteeing monotonic zero-shot sensitivity to operator slider shifts even on unseen $k=8$ topologies.
3. **Lagrangian Dual-Ascent SLA Enforcement:** Simultaneously estimates primary value $V_R(s, \boldsymbol{\alpha})$ and SLA violation cost $V_C(s)$, updating dual multiplier $\lambda_{\text{sla}}$ automatically whenever packet loss or P99 tail latency breaches operator thresholds.

---

## 3. Deterministic Gray-Box Safety Shield (`<1 ms`)

Before any split-weight vector $\mathbf{w} \in \Delta^K$ is applied, `GrayBoxSafetyShield.enforce()` executes three deterministic checks:

1. **Dead-Link Pruning (`OFPGT_FF`):** Removes all weight from candidate paths traversing down links.
2. **Hard Capacity Water-Filling Projection:** Caps flow assignments on links approaching `max_safe_utilization` (default `92%`) and redistributes excess weight across underutilized surviving paths.
3. **Hold-Down & Hysteresis Flap Damping:** Retains the existing split vector if it remains healthy and either `steps_since_last_change < min_hold_ticks` or projected MLU improvement is below `flap_hysteresis_gain`.

---

## 4. Key Research References

- **MATE** (Chen et al., 2026) — *Multi-Agent Traffic Engineering for Topology-Aware Distributed SRv6 Scheduling under Bursty Traffic* (`https://arxiv.org/abs/2611.01831v1`)
- **Caerus** (Zhang et al., APAC 2026) — *Data-Plane Localized Failure Recovery for Traffic Engineering* (`https://arxiv.org/abs/2612.16766v1`)
- **NeuroRisk** (Mao et al., 2026) — *Physics-Informed Neural Optimization for Risk-Aware Traffic Engineering* (`https://arxiv.org/abs/2605.12862v1`)
- **SSDO** (Mao et al., USENIX NSDI 2026) — *A Fast Solver-Free Algorithm for Traffic Engineering in Large-Scale Data Center Network* (`https://arxiv.org/abs/2504.04027v3`)
- **DPQ Multi-Objective Routing** (Vaishnav et al., IEEE JIoT 2026) — *Dynamic Preference Multi-Objective RL Routing* (`https://arxiv.org/abs/2505.00918v5`)
- **Teal** (Xu et al., ACM SIGCOMM 2023) — *Learning-Accelerated Optimization of WAN Traffic Engineering* (`https://arxiv.org/abs/2210.13763v4`)
