# GARRO v2: Gray-Box Graph-Attention Safe DRL for SDN Traffic Engineering

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B%20(Pure%20Native)-ee4c2c.svg)](https://pytorch.org/)
[![Coverage](https://img.shields.io/badge/pytest%20coverage-92%25-brightgreen.svg)](tests/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](pyproject.toml)
[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-526CFE.svg)](docs/index.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**GARRO v2** (*Graph-Attention Reinforcement Routing Orchestrator*) is an operator-first, open-source **Deep Reinforcement Learning Traffic Engineering (TE)** platform built for **Carrier-Neutral Interconnection Fabrics** (Subsea + IXP + Metro) and **Cloud / AI Leaf-Spine Data Center Networks**.

> **Academic v1 Archive:** All original HND thesis artifacts (`research_paper.md`, defense slides, DOCX report, and v1 scripts) are preserved untouched on the [`v1.0-academic`](https://github.com/DanielAgbeni/GARRO/tree/v1.0-academic) branch and tag.

---

## Why GARRO v2?

Classical WAN benchmarks like 14-node NSFNET under smooth static traffic are largely saturated. Real network operators—from carrier-neutral colocation and subsea providers in West Africa (**MainOne / Equinix Lagos**, **IXPN**, **Rack Centre**, **MTN**, **Airtel**) to cloud/AI data center fabrics—face four harder problems:

1. **Partial Brownouts & Correlated Subsea Cuts:** Optical degradation (25–40% effective capacity + packet loss) leaves interfaces `UP`, causing BGP/OSPF/ECMP to keep blackholing or overloading degraded spans.
2. **Stale Control-Plane Telemetry & Route Flapping:** Real sFlow/SNMP/OpenFlow counters arrive with 0.5–5s lag, causing naive greedy heuristics (like Hedera) to oscillate violently across backup links.
3. **Peering vs. Transit Cost Leakage:** Suboptimal splits spill domestic bursts onto expensive metered international transit instead of localizing eligible traffic over **IXPN** peering fabrics.
4. **Day-1 Trust & Safety:** Production NOCs require offline log validation, human-in-the-loop approval, and deterministic capacity guardrails before touching live forwarding tables.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Ops["Unified NOC Studio & CLI (Progressive Trust)"]
        M1["Mode 1: BYO CSV/JSON Replay"]
        M2["Mode 2: Human-in-Loop Shadow Advisor"]
        M3["Mode 3: Live OVS / Mininet Bridge"]
    end

    subgraph Brain["GARRO v2 Gray-Box Engine (<3 ms)"]
        GT["Pure-PyTorch Spatial Graph Transformer + Virtual Star Node"]
        PAC["Preference-Conditioned Actor-Critic pi(a | s, alpha)"]
        Shield["Deterministic Safety Shield (<1 ms Capacity, Blackhole & Flap Guard)"]
    end

    subgraph Data["Two-Tier Hybrid SDN Southbound"]
        T1["Tier 1: Hardware ECMP (Mice Flows)"]
        T2["Tier 2: OpenFlow 1.3 OFPGT_SELECT Split Groups + watch_port FF"]
    end

    Ops --> PAC
    GT --> PAC
    PAC --> Shield
    Shield --> T2
```

### Core Innovations in v2
- **Pure-PyTorch Spatial Graph Transformer:** Zero custom C++ `torch-scatter`/`torch-sparse` wheel compilation—installs cleanly in one command on Windows, Linux, WSL2, macOS MPS, Colab, and Kaggle, and generalizes **zero-shot** across topology scales ($k=4 \to k=8$).
- **Preference-Conditioned Policy $\pi_\theta(a \mid s, \boldsymbol{\alpha})$:** Conditions the neural path-attention scorer directly on 5 live operator priorities (`latency`, `loss`, `MLU`, `transit cost`, `flap damping`) combined with a physics-informed prior and Lagrangian SLA constraints—working 100% offline via presets/sliders (with optional Groq/Gemini/OpenAI/Ollama LLM intent translation).
- **Deterministic Gray-Box Safety Shield (`<1 ms`):** Hard-prunes down links (`OFPGT_FF`), projects split weights below `max_safe_utilization` (`92%`), and enforces hold-down hysteresis to suppress route flapping.
- **Real-World Nigerian & West African Reference Fabric (`wa_interconnect`):** 18 PoPs modeling **MDXi Lekki (MainOne/Equinix)**, **IXPN Lagos & Abuja**, **Medallion VI**, **Rack Centre**, **OADC**, **ADC**, **Qua Iboe 2Africa**, **Port Harcourt**, **Accra**, **Abidjan**, **Dakar**, **Equinix Lisbon**, and **Equinix London** with built-in **March 2024 Multi-Cable Subsea Cut** and **Domestic Corridor Fiber Cut** fault profiles.

---

## 60-Second Quickstart

```bash
git clone https://github.com/DanielAgbeni/GARRO.git
cd GARRO
uv venv --python 3.12 .venv
# Activate: .venv\Scripts\activate (Windows) or source .venv/bin/activate (Linux/macOS)
uv pip install -e ".[dev,docs]"

# 1. Inspect topologies and offline NOC SLA presets
garro topologies
garro presets

# 2. Run Mode 1: Bring-Your-Own-Telemetry 24h CSV What-If Audit
garro replay \
  --trace data/sample_traces/wa_equinix_ixpn_24h_sample.csv \
  --topology wa_interconnect \
  --preset ixpn_cost_saver

# 3. Launch Mode 2 / 3: Unified NOC Traffic Engineering Web Studio
garro studio --topology wa_interconnect --port 8090
```

Open **`http://127.0.0.1:8090`** to switch live between **West-Africa Subsea + IXPN** and **MDXi Cloud Leaf-Spine**, click any link to cut it, test **Shadow Advisor** approve/reject governance, inspect compiled **OpenFlow 1.3 `OFPGT_SELECT`** buckets, or upload your own CSV trace.

---

## Verified Benchmark Highlights

All benchmarks run under synchronized episode seeds with **2-tick control-plane telemetry lag** against **OSPF**, **ECMP**, **Hedera (NSDI)**, **SSDO (USENIX NSDI '26)**, and an omniscient zero-lag **HiGHS LP-Oracle**.

### Cloud Leaf-Spine Pod ($k=4$) — Spine Optic Failure
| Policy | Max Link Util (%) | Packet Loss (%) | Route Flaps / Run | Key Takeaway |
| :--- | ---: | ---: | ---: | :--- |
| **LP-Oracle** *(omniscient)* | 123.5% | 16.27% | 101.7 | Theoretical 0-lag lower bound |
| **GARRO-v2** *(2-tick lag)* | **126.6%** | **17.87%** | **54.0** | **-62% loss vs OSPF; -46% flaps vs Hedera** |
| **Hedera** *(greedy)* | 136.2% | 20.79% | 99.7 | Oscillates under stale telemetry |
| **SSDO-NSDI26** | 137.8% | 22.22% | 117.7 | High control churn under lag |
| **ECMP** | 137.9% | 23.17% | 18.3 | Blind to asymmetric brownouts |
| **OSPF** | 145.8% | 47.02% | 45.0 | Severe core congestion |

### West-Africa 24h CSV Replay (`wa_equinix_ixpn_24h_sample.csv`)
| Policy | P99 Latency (ms) | Max Link Util (%) | Packet Loss (%) | Flaps | Transit Cost |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **GARRO-v2** | **70.94** | **97.6%** | **4.674%** | **11.0** | **$385.85** |
| **Hedera** | 70.94 | 98.4% | 4.674% | 16.0 | $390.42 |
| **SSDO-NSDI26** | 85.10 | 97.9% | 4.788% | 24.0 | $391.80 |
| **OSPF** | 70.95 | 101.9% | 4.910% | 9.0 | $385.80 |
| **ECMP** | 70.95 | 104.9% | 5.100% | 1.0 | $384.69 |

---

## Repository Structure

```text
GARRO/
├── pyproject.toml                       # PEP 621 package, Ruff/Mypy/Pytest config, `garro` CLI
├── mkdocs.yml                           # MkDocs Material documentation configuration
├── configs/                             # Validated YAML profiles (default, wa_interconnect, cloud_leaf_spine)
├── data/sample_traces/                  # Sample 24h West-Africa CSV trace for instant `garro replay`
├── notebooks/                           # Colab / Kaggle Cloud GPU training & zero-shot benchmark notebook
├── docs/                                # Full MkDocs site + MainOne/Equinix/IXPN Industry Technical Brief
├── src/garro/
│   ├── cli.py                           # Unified CLI (`train`, `eval`, `replay`, `studio`, `emulate`)
│   ├── config.py                        # Frozen Pydantic schemas & 5D SLAPreference presets
│   ├── topologies/                      # `wa_interconnect`, `leaf_spine` (k=4..16), `geant2`, `nsfnet`
│   ├── twin/                            # Stateful multi-flow twin, M/M/1/K physics, telemetry lag
│   ├── models/                          # Spatial Graph Transformer, Conditioned Actor-Critic, Safe PPO, Shield
│   ├── routing/                         # OSPF, ECMP, Hedera, SSDO-NSDI26, HiGHS LP-Oracle baselines
│   ├── replay/                          # Validated CSV/JSON trace loader & What-If Audit generator
│   ├── intent/                          # Air-gapped offline NOC parser + optional LLM layer
│   ├── sdn/                             # OpenFlow 1.3 OFPGT_SELECT compiler, OS-Ken app & Mininet runner
│   └── studio/                          # Unified FastAPI + Web NOC Studio console
└── tests/                               # Pytest suite (92%+ coverage)
```

---

## Documentation & Industry Outreach

- **Full Documentation Site:** Run `mkdocs serve` locally (or browse [docs/index.md](docs/index.md))
- **Bring-Your-Own-Telemetry Guide:** [docs/telemetry_replay.md](docs/telemetry_replay.md)
- **MainOne / Equinix / IXPN Technical Brief & Pilot Guide:** [docs/industry/equinix_mainone_ixpn_brief.md](docs/industry/equinix_mainone_ixpn_brief.md)
- **Cloud GPU Training Notebook:** [notebooks/garro_v2_cloud_gpu_training.ipynb](notebooks/garro_v2_cloud_gpu_training.ipynb)

---

## Testing & Quality Gates

```bash
ruff check src tests
pytest --cov=garro --cov-fail-under=80
mkdocs build --strict
```

## License

MIT License — see [LICENSE](LICENSE).
