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

| Policy | Mean Lat (ms) | P99 Lat (ms) | Max Link Util (%) | Packet Loss (%) | Flaps / Run |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **LP-Oracle** *(omniscient, 0-lag)* | 27.49 | 127.04 | 123.5% | 16.27% | 101.7 |
| **GARRO-v2** *(2-tick lag + shield)* | **27.56** | **127.05** | **126.6%** | **17.87%** | **54.0** |
| **Hedera** *(greedy NSDI)* | 27.54 | 127.03 | 136.2% | 20.79% | 99.7 |
| **SSDO-NSDI26** *(NSDI '26)* | 27.54 | 127.04 | 137.8% | 22.22% | 117.7 |
| **ECMP** *(hardware hash)* | 27.58 | 127.05 | 137.9% | 23.17% | 18.3 |
| **OSPF** *(shortest path)* | 27.63 | 127.03 | 145.8% | 47.02% | 45.0 |

*Highlights:* **62% lower packet loss than OSPF**, **23% lower loss than ECMP**, **14% lower loss & 46% fewer route flaps than greedy Hedera**, and **54% fewer flaps than SSDO-NSDI26**.

### B. Zero-Shot Topology Generalization ($k=4$ Checkpoint $\to$ 80-Switch $k=8$ Clos)

| Policy | Packet Loss (%) | Flaps / Run | Notes |
| :--- | ---: | ---: | :--- |
| **GARRO-v2 (Zero-Shot)** | **58.21%** | **27.5** | Trained on 20-switch $k=4$; **70% fewer flaps** than Hedera on 80-switch $k=8$. |
| **SSDO-NSDI26** | 58.16% | 62.0 | Re-solved every tick; 2.2× higher control churn. |
| **ECMP** | 58.26% | 21.0 | Blind to asymmetric spine transceiver brownout. |
| **Hedera** | 58.80% | 91.5 | Severe oscillation under 2-tick telemetry lag. |
| **OSPF** | 59.11% | 76.5 | Highest packet loss under spine failure. |

### C. West-Africa 24h Telemetry Replay (`wa_equinix_ixpn_24h_sample.csv`, `ixpn_cost_saver`)

| Policy | Mean Lat (ms) | P99 Lat (ms) | Max Link Util (%) | Packet Loss (%) | Flaps / Run | Transit Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GARRO-v2** | **24.23** | **70.94** | **97.6%** | **4.674%** | **11.0** | **$385.85** |
| **Hedera** | 24.27 | 70.94 | 98.4% | 4.674% | 16.0 | $390.42 |
| **LP-Oracle** | 24.18 | 70.94 | 98.2% | 4.720% | 12.0 | $385.74 |
| **SSDO-NSDI26** | 24.59 | 85.10 | 97.9% | 4.788% | 24.0 | $391.80 |
| **OSPF** | 24.17 | 70.95 | 101.9% | 4.910% | 9.0 | $385.80 |
| **ECMP** | 24.21 | 70.95 | 104.9% | 5.100% | 1.0 | $384.69 |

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
