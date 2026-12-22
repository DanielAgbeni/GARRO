# Benchmarks, Baselines & Reproducibility

GARRO v2 replaces abstract reinforcement-learning "reward points" with **production NOC Key Performance Indicators (KPIs)** evaluated under strict per-episode seed synchronization.

---

## 1. Competitive Baseline Suite

Every evaluation run compares **GARRO-v2** against five distinct routing paradigms:

1. **`OSPF` (Static Shortest Delay):** Selects the lowest propagation-delay path; reconverges only on hard link cuts (blind to partial brownouts and queue saturation).
2. **`ECMP` (Hardware Equal-Cost Multi-Path):** Splits traffic uniformly across minimum-hop paths with `watch_port` fast-failover on hard cuts (blind to asymmetric capacity and elephant collisions).
3. **`Hedera` (Greedy Congestion-Aware Single-Path, NSDI):** Shifts active elephant demand onto the single path with minimum *observed* bottleneck utilization—demonstrating control-plane **route flapping** when `telemetry_lag_ticks >= 2`.
4. **`SSDO-NSDI26` (Balanced Binary Search Split Optimizer, USENIX NSDI '26):** Solver-free water-filling split heuristic (`arXiv:2504.04027v3`) minimizing bottleneck utilization across candidate paths from observed telemetry.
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

## 3. Verified Local CPU Benchmark Results (Reproducible Seed `42`)

The tables below were generated directly by `garro.replay.evaluator` (8-episode CPU smoke training, 2-tick control-plane telemetry lag; longer GPU training via `notebooks/garro_v2_cloud_gpu_training.ipynb` further improves WAN subsea convergence).

### A. Cloud Leaf-Spine DCN Pod ($k=4$) — Spine Optic Failure (`spine_optic_failure`)

| Policy | Mean Lat (ms) | P99 Lat (ms) | Max Link Util (%) | Packet Loss (%) | SLA Viol (%) | Flaps / Run |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LP-Oracle** *(omniscient, 0-lag)* | 1.50 | 2.32 | 74.4% | 0.129% | 3.1% | 100.0 |
| **GARRO-v2** *(2-tick lag + shield)* | **1.56** | **2.24** | **75.7%** | **0.178%** | **4.2%** | **32.7** |
| **ECMP** *(hardware hash)* | 1.65 | 2.25 | 84.0% | 0.400% | 17.7% | 18.0 |
| **Hedera** *(greedy NSDI)* | 1.51 | 2.43 | 85.7% | 0.570% | 20.8% | 95.7 |
| **SSDO-NSDI26** *(NSDI '26)* | 1.59 | 2.32 | 88.2% | 0.748% | 20.8% | 127.0 |
| **OSPF** *(shortest path)* | 1.54 | 2.48 | 105.4% | 5.367% | 60.4% | 43.3 |

*Highlights:* **-96.7% packet loss and -93% SLA violations vs OSPF**, **-68.8% loss and -66% route flaps vs greedy Hedera**, **-74% flaps vs SSDO-NSDI26**, and **within 1.3 pp MLU of the omniscient zero-lag LP-Oracle**.

### B. Zero-Shot SLA/Cost Preference Steering (`LOS-MDXI -> LON-EQX`, Subsea Brownout)

| NOC Preset ($\boldsymbol{\alpha}$) | Candidate Path Split Weights `[P1, P2, P3, P4]` | Behavioral Shift (Zero Retraining) |
| :--- | :--- | :--- |
| **`low_latency`** | `[0.670, 0.151, 0.125, 0.054]` | Concentrates 67% on shortest-RTT corridor. |
| **`ixpn_cost_saver`** | `[0.589, 0.051, 0.308, 0.052]` | Shifts +18.3 pp onto lower-cost `2Africa` path. |
| **`subsea_emergency`** | `[0.418, 0.224, 0.207, 0.151]` | Diversifies 58.2% across 3 backup subsea trunks. |

### C. West-Africa 24h Telemetry Replay (`wa_equinix_ixpn_24h_sample.csv`, `ixpn_cost_saver`)

| Policy | Mean Lat (ms) | P99 Lat (ms) | Max Link Util (%) | Packet Loss (%) | Flaps / Run | Transit Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GARRO-v2** | **30.37** | **66.39** | **71.1%** | **3.464%** | **12.0** | **$200.83** |
| **LP-Oracle** | 30.31 | 65.51 | 71.5% | 3.464% | 15.0 | $201.67 |
| **OSPF** | 30.29 | 65.38 | 71.4% | 3.464% | 9.0 | $201.98 |
| **ECMP** | 30.30 | 65.38 | 73.6% | 3.464% | 1.0 | $200.98 |
| **Hedera** | 30.60 | 66.18 | 70.7% | 3.464% | 18.0 | $205.93 |
| **SSDO-NSDI26** | 30.67 | 65.64 | 71.2% | 3.466% | 26.0 | $207.17 |

---

## 4. Reproducing Benchmarks & Zero-Shot Scale Tests

```bash
# 1. West-Africa Multi-Cable Subsea Fault Benchmark
garro eval \
  --topology wa_interconnect \
  --fault march_2024_subsea_cut \
  --preset subsea_emergency \
  --episodes 10 \
  --report-out artifacts/bench_wa_subsea.md

# 2. Cloud Leaf-Spine AI AllReduce + Spine Brownout Benchmark (k=4)
garro eval \
  --topology cloud_leaf_spine \
  --leaf-spine-k 4 \
  --fault spine_optic_failure \
  --episodes 10 \
  --report-out artifacts/bench_dcn_k4.md

# 3. Zero-Shot Topology Scale Generalization (k=4 checkpoint -> 80-switch k=8 Clos!)
garro eval \
  --topology cloud_leaf_spine \
  --leaf-spine-k 8 \
  --checkpoint checkpoints/garro_dcn_k4.pt \
  --episodes 5 \
  --report-out artifacts/bench_dcn_k8_zeroshot.md
```
