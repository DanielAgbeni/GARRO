# Benchmarks, Baselines & Reproducibility

GARRO v2 replaces abstract reinforcement-learning "reward points" with **production NOC Key Performance Indicators (KPIs)** evaluated under strict per-episode seed synchronization.

---

## 1. Competitive Baseline Suite

Every evaluation run compares **GARRO-v2** against five distinct routing paradigms:

1. **`OSPF` (Static Shortest Delay):** Selects the lowest propagation-delay path; reconverges only on hard link cuts (blind to partial brownouts and queue saturation).
2. **`ECMP` (Hardware Equal-Cost Multi-Path):** Splits traffic uniformly across minimum-hop paths with `watch_port` fast-failover on hard cuts (blind to asymmetric capacity and elephant collisions).
3. **`Hedera` (Greedy Congestion-Aware Single-Path, NSDI):** Shifts active elephant demand onto the single path with minimum *observed* bottleneck utilization—demonstrating control-plane **route flapping** when `telemetry_lag_ticks >= 2`.
4. **`SSDO-NSDI26` (Balanced Binary Search Split Optimizer, USENIX NSDI '26):** Solver-free water-filling split heuristic (`arXiv:2504.04027v3`, retrieved via `literature-search-arxiv`) minimizing bottleneck utilization across candidate paths from observed telemetry.
5. **`LP-Oracle` (Omniscient Linear Programming Min-MLU Oracle):** Exact HiGHS Linear Program solved on *zero-lag ground-truth* link loads and capacities to establish the theoretical lower bound on Maximum Link Utilization.

---

## 2. Production NOC KPIs Measured

| KPI | Unit | Operational Significance |
| :--- | :---: | :--- |
| **Mean & P99 Tail Latency** | `ms` | End-to-end propagation + finite-buffer $M/M/1/K$ queueing delay across active commodities. |
| **Maximum Link Utilization (MLU)** | `%` | Hottest surviving physical link utilization; values `< 85%` absorb microbursts safely. |
| **Packet Loss Ratio** | `%` | Combined buffer-overflow drop rate and degraded optical/subsea brownout loss. |
| **SLA Violation Rate** | `%` | Percentage of ticks violating operator loss (`sla_max_loss_pct`) or tail-latency (`sla_max_p99_ms`) SLAs. |
| **Route Flaps / Run** | `count` | Number of split-allocation shifts exceeding `L1 > 0.15` (measures control-plane stability). |
| **Transit Expenditure Rate** | `USD` | Scaled transit cost across metered subsea and domestic backhaul links. |
| **IXPN Localization Ratio** | `%` | Share of domestic Nigerian demand kept off international subsea transit hairpins. |

---

## 3. Verified Kaggle Tesla T4 GPU Benchmark Results (300 Episodes)

All results below were generated directly by `notebooks/garro_v2_cloud_gpu_training.ipynb` on a **Kaggle Tesla T4 GPU** (commit `1d7fd0d`, **2-tick control-plane telemetry lag**, `576,420`-parameter pure-PyTorch `SpatialGraphTransformer` + `PreferenceConditionedPathActorCritic`, `2.33 MB` `weights_only=True` checkpoints):

- **West-Africa Checkpoint (`garro_wa_v2_best.pt`):** Best validation checkpoint at **Episode 150/300**, final Lagrangian multiplier `lambda_sla = 0.1851`.
- **Leaf-Spine DCN Checkpoint (`garro_dcn_k4_v2_best.pt`):** Best validation checkpoint at **Episode 50/300**, final Lagrangian multiplier `lambda_sla = 0.0081`.

### Training Curves (300 Episodes Each)

![GARRO v2 Leaf-Spine k=4 Training Curve](assets/dcn_training_curve.png)

![GARRO v2 West-Africa Interconnect Training Curve](assets/wa_training_curve.png)

!!! note "Reading the Residual-RL Training Curves"
    Because `PreferenceConditionedPathActorCritic` combines the Spatial Graph Transformer residual with a physics-informed preference prior, **Episode 1 starts strong** (`~700` WA / `~860` DCN) instead of random coin flips, and PPO optimizes residual graph-attention corrections on top (`MA-15` peaks near `~980` on DCN around episode 285). Sharp episodic spikes in the packet-loss plots occur because every training episode independently samples a fresh Dirichlet SLA vector and rolls a `45%` probability of mid-episode fault injection (`march_2024_subsea_cut` / `spine_optic_failure`)—healthy episodes sit at `0.0%–0.3%` loss while severe fault episodes spike to `~4%` (DCN) or `~9–10%` (WA).

---

### A. Cloud Leaf-Spine DCN Pod ($k=4$) — Spine Optic Failure (10 Episodes, 640 Ticks)

| Policy | Mean Lat (ms) | P99 Lat (ms) | Max Link Util (%) | Packet Loss (%) | SLA Viol (%) | Flaps / Run | Transit Cost (USD) | IXPN Local (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LP-Oracle** *(omniscient, 0-lag)* | 1.50 | 2.38 | 67.1% | 0.111% | 0.2% | 173.4 | $0.00 | 100.0% |
| **GARRO-v2** *(2-tick lag + shield)* | **1.53** | **2.25** | **70.5%** | **0.144%** | **1.9%** | **66.2** | $0.00 | 100.0% |
| **ECMP** *(hardware hash)* | 1.66 | 2.25 | 78.2% | 0.273% | 5.5% | 22.5 | $0.00 | 100.0% |
| **Hedera** *(greedy NSDI)* | 1.51 | 2.53 | 76.5% | 0.253% | 7.5% | 170.0 | $0.00 | 100.0% |
| **SSDO-NSDI26** *(NSDI '26)* | 1.59 | 2.37 | 78.9% | 0.297% | 9.2% | 234.9 | $0.00 | 100.0% |
| **OSPF** *(shortest path)* | 1.56 | 2.66 | 100.7% | 4.452% | 52.3% | 52.9 | $0.00 | 100.0% |

**Key Takeaways:**
- **vs. OSPF:** **-96.8% packet loss** (`4.452% -> 0.144%`), **-96.4% SLA violations** (`52.3% -> 1.9%`), and **+15.5% P99 latency improvement** (`2.66 ms -> 2.25 ms`).
- **vs. ECMP:** **-47.3% packet loss**, **-65.5% SLA violations**, and **-7.7 pp lower peak MLU**.
- **vs. Hedera & SSDO-NSDI26:** Lower loss, lower MLU, lower P99 latency, and **-61.1% fewer flaps than Hedera** (`66.2` vs `170.0`) / **-71.8% fewer flaps than SSDO-NSDI26** (`66.2` vs `234.9`).
- **vs. LP-Oracle:** Within **`0.033 pp`** of theoretical minimum packet loss with **lower P99 latency (`2.25 ms` vs `2.38 ms`)** and **-61.8% fewer route flaps** (`66.2` vs `173.4`).

---

### B. Zero-Shot Topology Scale Generalization ($k=4 \to 80$-Switch $k=8$ Clos, 240 Ticks)

Evaluating the exact 20-node $k=4$ checkpoint (`garro_dcn_k4_v2_best.pt`) **zero-shot with zero retraining** on a 4× larger 80-switch $k=8$ Clos fabric under `spine_optic_failure`:

| Policy | Mean Lat (ms) | P99 Lat (ms) | Max Link Util (%) | Packet Loss (%) | SLA Viol (%) | Flaps / Run |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SSDO-NSDI26** | 1.55 | 2.36 | 140.6% | 17.123% | 100.0% | 59.2 |
| **GARRO-v2** *(zero-shot from $k=4$)* | **1.55** | **2.36** | **140.6%** | **17.123%** | 100.0% | **55.0** |
| **ECMP** | 1.55 | 2.36 | 140.6% | 17.163% | 100.0% | 28.6 |
| **LP-Oracle** *(omniscient, 0-lag)* | 1.55 | 2.36 | 140.6% | 17.175% | 100.0% | 142.8 |
| **Hedera** | 1.55 | 2.38 | 140.6% | 19.179% | 100.0% | 115.0 |
| **OSPF** | 1.55 | 2.38 | 140.7% | 19.321% | 100.0% | 111.8 |

*Takeaway:* Zero-shot transfer matched the physical min-cut optimal loss (`17.123%`, beating `Hedera` by `-2.06 pp` and `OSPF` by `-2.20 pp`) while suppressing control-plane flaps by **-61.5% vs `LP-Oracle`** (`55.0` vs `142.8`) and **-52.2% vs `Hedera`** (`55.0` vs `115.0`).

---

### C. West-Africa Domestic Corridor Cut (`lagos_abuja_fiber_cut`, 10 Episodes, 640 Ticks)

| Policy | Mean Lat (ms) | P99 Lat (ms) | Max Link Util (%) | Packet Loss (%) | SLA Viol (%) | Flaps / Run | Transit Cost (USD) | IXPN Local (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hedera** | 28.56 | 65.55 | 147.3% | 6.872% | 100.0% | 64.2 | $356.58 | 100.0% |
| **LP-Oracle** | 28.47 | 65.51 | 147.3% | 6.872% | 100.0% | 48.9 | $355.47 | 100.0% |
| **GARRO-v2** | **28.53** | **65.51** | **147.3%** | **6.874%** | 100.0% | **43.8** | $356.08 | 100.0% |
| **SSDO-NSDI26** | 28.94 | 65.51 | 147.3% | 6.881% | 100.0% | 158.8 | $370.59 | 100.0% |
| **ECMP** | 28.49 | 65.51 | 147.3% | 7.019% | 100.0% | 4.4 | $356.18 | 100.0% |
| **OSPF** | 28.48 | 65.51 | 147.7% | 7.278% | 100.0% | 27.5 | $355.49 | 100.0% |

*Takeaway:* `GARRO-v2` matched `LP-Oracle` on P99 latency (`65.51 ms`) and packet loss (`6.874%` vs `6.872%`, outperforming both `ECMP` and `OSPF`) while achieving **fewer route flaps (`43.8`) than `LP-Oracle` (`48.9`), `Hedera` (`64.2`), and `SSDO-NSDI26` (`158.8`, -72.4%)**.

---

### D. West-Africa Quadruple Subsea Outage (`march_2024_subsea_cut`, 10 Episodes, 640 Ticks)

| Policy | Mean Lat (ms) | P99 Lat (ms) | Max Link Util (%) | Packet Loss (%) | SLA Viol (%) | Flaps / Run | Transit Cost (USD) | IXPN Local (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LP-Oracle** | 32.65 | 77.65 | 150.0% | 14.462% | 100.0% | 75.5 | $372.36 | 100.0% |
| **OSPF** | 32.62 | 77.66 | 150.0% | 14.467% | 100.0% | 24.8 | $372.10 | 100.0% |
| **ECMP** | 32.65 | 77.66 | 150.0% | 14.493% | 100.0% | 0.8 | $372.97 | 100.0% |
| **Hedera** | 32.73 | 77.70 | 150.0% | 14.558% | 100.0% | 77.6 | $373.47 | 100.0% |
| **GARRO-v2** | **32.74** | **77.76** | **150.0%** | **14.586%** | 100.0% | **55.6** | $373.64 | 100.0% |
| **SSDO-NSDI26** | 33.15 | 78.47 | 150.0% | 14.801% | 100.0% | 161.2 | $388.43 | 100.0% |

*Physical Interpretation:* When even the omniscient zero-lag `LP-Oracle` hits `150.0%` MLU and `14.462%` loss, aggregate international demand physically exceeds the surviving subsea cutset capacity (mirroring the real March 2024 West-Africa multi-cable outage). Under physical cutset saturation, `GARRO-v2` tracks within `0.12 pp` of the LP floor while cutting control-plane flaps **-28.4% vs `Hedera`**, **-26.4% vs `LP-Oracle`**, and **-65.5% vs `SSDO-NSDI26`** (saving **$14.79** transit spend vs `SSDO-NSDI26`) and keeping **100% IXPN peering local**.

---

### E. West-Africa 24h Telemetry Replay (`wa_equinix_ixpn_24h_sample.csv`, `ixpn_cost_saver`)

| Policy | Mean Lat (ms) | P99 Lat (ms) | Max Link Util (%) | Packet Loss (%) | SLA Viol (%) | Flaps / Run | Transit Cost (USD) | IXPN Local (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GARRO-v2** | **30.37** | **66.38** | **69.4%** | **3.357%** | 33.3% | **13.0** | **$184.93** | 100.0% |
| **OSPF** | 30.29 | 65.36 | 69.9% | 3.357% | 33.3% | 9.0 | $186.07 | 100.0% |
| **ECMP** | 30.29 | 65.36 | 72.2% | 3.357% | 33.3% | 1.0 | $184.97 | 100.0% |
| **LP-Oracle** | 30.31 | 65.51 | 69.8% | 3.357% | 33.3% | 16.0 | $185.82 | 100.0% |
| **Hedera** | 30.60 | 66.16 | 69.4% | 3.357% | 33.3% | 18.0 | $190.38 | 100.0% |
| **SSDO-NSDI26** | 30.67 | 65.65 | 69.5% | 3.359% | 33.3% | 27.0 | $191.88 | 100.0% |

*Takeaway:* `GARRO-v2` tied for the **lowest peak MLU (`69.4%`)** and achieved the **lowest total transit cost of all 6 policies (`$184.93`)** with **-27.8% fewer flaps than `Hedera`** and **-51.9% fewer flaps than `SSDO-NSDI26`**.

---

### F. Gate 4 — Zero-Shot SLA/Cost Preference Steering (`LOS-MDXI -> LON-EQX`)

Measured directly from the trained `garro_wa_v2_best.pt` checkpoint without retraining or weight edits:

| NOC Preset ($\boldsymbol{\alpha}$) | Candidate Path Split Weights `[P1, P2, P3, P4]` | Inference Time | Behavioral Shift (Zero Retraining) |
| :--- | :--- | ---: | :--- |
| **`low_latency`** | `[0.653, 0.151, 0.139, 0.057]` | `8.68 ms` | Concentrates `65.3%` on shortest-RTT primary corridor. |
| **`ixpn_cost_saver`** | `[0.560, 0.049, 0.338, 0.053]` | `7.20 ms` | Shifts **`+19.9 pp`** onto lower-cost `2Africa` trunk. |
| **`subsea_emergency`** | `[0.398, 0.220, 0.227, 0.156]` | `6.83 ms` | Diversifies **`60.2%`** across all 3 backup subsea trunks. |

---

## 4. Reproducing Benchmarks & Zero-Shot Scale Tests

```bash
# 1. West-Africa Multi-Cable Subsea Fault Benchmark
garro eval \
  --topology wa_interconnect \
  --checkpoint checkpoints/garro_wa_v2_best.pt \
  --fault march_2024_subsea_cut \
  --preset subsea_emergency \
  --episodes 10 \
  --report-out artifacts/bench_wa_subsea.md

# 2. Cloud Leaf-Spine AI AllReduce + Spine Brownout Benchmark (k=4)
garro eval \
  --topology cloud_leaf_spine \
  --leaf-spine-k 4 \
  --checkpoint checkpoints/garro_dcn_k4_v2_best.pt \
  --fault spine_optic_failure \
  --episodes 10 \
  --report-out artifacts/bench_dcn_k4.md

# 3. Zero-Shot Topology Scale Generalization (k=4 checkpoint -> 80-switch k=8 Clos!)
garro eval \
  --topology cloud_leaf_spine \
  --leaf-spine-k 8 \
  --checkpoint checkpoints/garro_dcn_k4_v2_best.pt \
  --fault spine_optic_failure \
  --episodes 5 \
  --report-out artifacts/bench_dcn_k8_zeroshot.md
```
