# GARRO v2 — Engineering Timeline & Architecture Decision Log

*Last Updated: 2026-12-22 | Repository: `DanielAgbeni/GARRO` | v1 Archive Ref: `v1.0-academic` (`3e542a5`)*

---

## 1. Chronological Build Timeline

| Phase | Timestamp (WAT) | Milestone & Concrete Outcomes | Verification Evidence |
| :--- | :--- | :--- | :--- |
| **Discovery & Forensic Audit** | 2026-12-21 08:00 | Audited GARRO v1 codebase (`README.md`, `research_paper.md`, `mm1k_env.py`, `graph_transformer.py`, `evaluate.py`, `deploy_online.py`, `garro_controller.py`, `arena/simulator.py`). Identified 4 critical v1 gaps: stateless single-flow twin resets, unconditioned intent weights in `PathAttentionActorCritic`, unwired safety/scheduler/trace modules, and root-level repo sprawl. | Codebase audit confirmed NSFNET tied OSPF (`499.6073`) and Fat-Tree barely edged greedy Hedera (`+0.16%`). |
| **Design Interview (`/grill-me`)** | 2026-12-21 08:05–08:20 | Completed 8-branch design interview resolving domain positioning, industry success bar, southbound forwarding paradigm, stateful twin physics, progressive trust workflow, AI/safety architecture, git archive/reset strategy, and unified NOC Studio UX. | All 8 Architecture Decision Records (ADRs) locked (Section 2 below). |
| **Live 2023–2026 Literature Sweep** | 2026-12-21 08:23–08:30 | Installed `Scientific Literature` plugin (`literature-search-arxiv`) and `uv 0.14.0`; executed rate-limited arXiv queries across `cs.NI` / `cs.DC` through Dec 2026. Adopted **MATE** burst-volatility features, **Caerus** localized fast-failover groups, **NeuroRisk/Teal** gray-box capacity guardrails, **DPQ** preference-conditioned routing theory, and **SSDO (USENIX NSDI '26)** as a competitive baseline. | arXiv Terms logged in `.licenses/literature_search_arxiv_LICENSE.txt`; 11 verified arXiv citations integrated. |
| **Phase 0 — Archive & Package Scaffold** | 2026-12-21 08:32–09:04 | Verified `refs/heads/v1.0-academic` and `refs/tags/v1.0-academic` pointed to exact v1 `HEAD` (`3e542a5`). Removed 35 legacy root scripts/binaries/duplicates from `main`. Scaffolded PEP 621 `pyproject.toml`, `.venv` (Python 3.12.16), immutable `src/garro/config.py`, `configs/*.yaml`, GitHub Actions CI/Docs workflows, and `garro` Typer CLI. | `garro==2.0.0` installed cleanly; `tests/test_config.py` passed `4/4`. |
| **Phase 1 — Topologies & Stateful Twin** | 2026-12-21 08:38–09:16 | Built 18-PoP `wa_interconnect` (MDXi Lekki, IXPN Lagos/Abuja, Medallion VI, Rack Centre, OADC, ADC, Qua Iboe 2Africa, PHC, Abuja, Kano, Accra, Abidjan, Dakar, Lisbon, London), parameterized $k$-ary `cloud_leaf_spine` ($k=4 \dots 16$), and `geant2`/`nsfnet`. Built vectorized `M/M/1/K` queueing, bimodal mice/elephant workloads, persistent multi-step link loads, configurable telemetry lag, and brownout/cut fault injection. | `tests/test_topologies_and_twin.py` passed (`k=4` & `k=8`, stateful persistence, 3-tick telemetry lag, subsea cut immutability). |
| **Phase 2 — Conditioned Safe DRL & Shield** | 2026-12-21 08:45–09:16 | Implemented 100% pure-PyTorch `SpatialGraphTransformer` (virtual star node, zero `torch-scatter` C++ wheel issues), `PreferenceConditionedPathActorCritic` $\pi_\theta(a \mid s, \boldsymbol{\alpha})$ with physics-informed preference prior, `SafeLagrangianPPOAgent` (dual-ascent SLA constraints + `weights_only=True` checkpoints), `<1 ms` `GrayBoxSafetyShield`, and 5 baselines (`OSPF`, `ECMP`, `Hedera`, `SSDO-NSDI26`, HiGHS `LP-Oracle`). | `tests/test_models_and_shield.py` passed (zero-shot preference shift, dead-link/overload/flap blocking, $k=4 \to k=8$ zero-shot inference). |
| **Phase 3 & 4 — Replay, Studio & SDN Bridge** | 2026-12-21 08:55–13:26 | Built validated CSV/JSON "Bring-Your-Own-Telemetry" parser (`25 MiB` cap, PoP code resolution), 24h West-Africa sample trace, synchronized multi-elephant evaluator, air-gapped offline + optional LLM intent translator, OpenFlow 1.3 `OFPGT_SELECT` bucket compiler + OS-Ken/Mininet bridge, and Unified FastAPI NOC Studio (`src/garro/studio/`). | `tests/test_replay_and_benchmarks.py` and `tests/test_studio_and_sdn.py` passed; total coverage **92.74%** (`20/20` tests). |
| **Engineering Debugging & Hardening** | 2026-12-21 09:16–13:26 | Diagnosed and fixed 6 deep engineering issues discovered during testing and calibration (detailed in Section 3 below): $k=8$ path precomputation speedup (1,500×), workload load calibration, PPO pre-step $s_t$ alignment, multi-elephant per-tick scheduling, anti-flap shield hysteresis, and DOM XSS escaping in NOC Studio HTML. | `ruff check src tests` = **0 errors**; `pytest --cov=garro --cov-fail-under=80` = **92.74% (20 passed)**. |
| **Phase 5 — Flagship Docs & Outreach Kit** | 2026-12-21 13:26–13:28 | Wrote flagship `README.md` with verified benchmark tables, full MkDocs Material site (`mkdocs.yml`, `docs/*`), Colab/Kaggle GPU notebook, `CONTRIBUTING.md`, and a tailored MainOne / Equinix / IXPN Industry Technical Brief & outreach template. | `mkdocs build --strict` succeeded in `1.50s` with zero errors. |
| **Phase 6 — Kaggle T4 First-Run Diagnostics & 7-Bug Deep Patch** | 2026-12-22 10:15–22:40 | Ran initial 300-episode Tesla T4 training on Kaggle and inspected curves + Gate 1–4 logs. Diagnosed & patched 7 root causes: (1) repeating 50-episode seed loop in `train_episodes`, (2) `lambda_sla=20.0` saturation drowning out preference rewards, (3) unbounded neural logits swamping $\boldsymbol{\alpha}$ preference prior, (4) unweighted pre-failover KPI averaging & `496 ms` dead-link artifact, (5) over-subscribed subsea workload + single-homed Kano bottleneck, (6) brownout-blind Safety Shield hysteresis, and (7) Jupyter editable-install `sys.path` reload in `garro_v2_cloud_gpu_training.ipynb`. | `ruff` = 0 errors; `pytest --cov=garro` = **20/20 passed (92.78% cov)**; pushed as commit `1d7fd0d`. |
| **Phase 7 — Full Kaggle T4 GPU Training, Benchmark Integration & Engineering Notes** | 2026-12-22 22:45–23:35 | Executed full 300-episode Tesla T4 GPU training runs for both `wa_interconnect` (`garro_wa_v2_best.pt`, `ep150`, `lambda_sla=0.1851`) and `cloud_leaf_spine` $k=4$ (`garro_dcn_k4_v2_best.pt`, `ep50`, `lambda_sla=0.0081`), `576,420` params (`2.33 MB` each). Verified all 5 synchronized benchmarks + Gate 4 zero-shot preference steering + `weights_only=True` local checkpoint loading. Staged plots in `docs/assets/`, updated `README.md` & `docs/benchmarks.md`, and authored comprehensive `docs/engineering_notes.md`. | **DCN $k=4$:** `-96.8%` loss & `-96.4%` SLA viol vs OSPF, `-61.1%` flaps vs Hedera, `-71.8%` vs SSDO; **Zero-shot $k=8$:** `17.123%` loss (`-61.5%` flaps vs LP-Oracle); **24h Replay:** #1 lowest MLU (`69.4%`) & transit (`$184.93`). |

---

## 2. Architecture Decision Records (ADRs)

### ADR-01: Target Real-World Network Domain
- **Decision:** Pivot primary focus to **Hybrid Carrier-Neutral Interconnection + Cloud Data Center Fabrics** (modeled on MainOne/Equinix Lagos MDXi + IXPN + 2Africa/Equiano/WACS subsea trunks + Leaf-Spine DCN pods), retiring NSFNET to a legacy sanity check.
- **Why:** 2024–2026 networking research (`DOTE`, `Teal`, `FIGRET`) and v1 empirical results showed smooth 14-node NSFNET routing is saturated, whereas West African subsea brownouts, IXPN peering localization, and Clos elephant-flow collisions represent unsolved real-world operator pain.

### ADR-02: Primary Success Bar
- **Decision:** Prioritize **Industry PoC & Operator Tooling** (practical telemetry formats, NOC KPIs, safe progressive deployment, and mature OSS packaging) over abstract academic RL reward tables.
- **Why:** Network architects at MainOne/Equinix, IXPN, Rack Centre, MTN, and Airtel evaluate tools on P99 latency, MLU, packet drops, route-flap stability, transit cost savings, and safe operational handoff.

### ADR-03: Southbound Forwarding Paradigm
- **Decision:** Implement **Two-Tier Hybrid SDN (Ingress Steering + Multi-Path Select-Group Weights)** instead of per-flow hop-by-hop OpenFlow rules on every switch.
- **Why:** Core switches cannot sustain per-flow TCAM churn across hundreds of thousands of short flows. Tier 1 leaves ~90% mice flows on line-rate hardware ECMP; Tier 2 steers heavy elephant/SLA aggregates via OpenFlow 1.3 `OFPGT_SELECT` groups with hardware `watch_port` fast-failover (`Caerus` pattern).

### ADR-04: Digital Twin Physics Upgrade
- **Decision:** Replace v1's stateless single-flow `M/M/1/K` step with a **Stateful Multi-Flow & Split-Weight Twin** featuring temporal persistence ($\beta$), configurable telemetry lag ($\tau_{\text{lag}}$), rolling burst volatility ($\sigma_{\text{burst}}$), partial brownouts, and peering-vs-transit cost tiers.
- **Why:** Without temporal persistence and telemetry lag, greedy heuristics like Hedera appear near-optimal (`+0.16%` gap in v1). Adding realistic 2-tick lag exposes severe greedy route flapping and showcases damped gray-box DRL.

### ADR-05: Progressive Trust Operator Pipeline
- **Decision:** Ship 3 progressive trust stages:
  1. **Mode 1 (`garro replay`):** Offline "Bring-Your-Own-Telemetry" CSV/JSON What-If SLA & Cost Audit.
  2. **Mode 2 (`garro studio` — Advisor Mode):** Read-only NOC Shadow Advisor requiring 1-click human approval/rejection.
  3. **Mode 3 (`garro emulate` + OS-Ken):** Closed-loop OpenFlow 1.3 `OFPGT_SELECT` execution on Linux/WSL2 Mininet.
- **Why:** Production NOCs require offline trace proof and human-in-the-loop governance before enabling autonomous forwarding updates.

### ADR-06: Pure-PyTorch Preference-Conditioned Safe PPO + Gray-Box Safety Shield
- **Decision:**
  - Build `SpatialGraphTransformer` in **100% native PyTorch** (`scatter_reduce_` + `scatter_add_`), removing `torch-scatter`/`torch-sparse` C++ wheel dependencies.
  - Fix v1's unconditioned-intent bug by passing $\boldsymbol{\alpha} \in \Delta^5$ directly into `PreferenceConditionedPathActorCritic` alongside a physics-informed path prior and Lagrangian SLA dual ascent.
  - Wrap inference in a `<1 ms` deterministic `GrayBoxSafetyShield` (dead-link pruning, hard `<= 92%` capacity projection, and hold-down flap damping).
  - Keep LLM natural-language intent parsing **optional** with deterministic air-gapped offline fallback.
- **Why:** Ensures single-command cross-platform installs, zero-shot SLA steering without retraining, guaranteed hard safety bounds, and zero external API lock-in for air-gapped carrier NOCs.

### ADR-07: Clean-Slate v2 Packaging & v1 Preservation
- **Decision:** Preserve v1 untouched on git branch/tag `v1.0-academic`, then rebuild `main` as a modular `src/garro/` PEP 621 package with `tests/` (80%+ coverage gate), Ruff linting, GitHub Actions CI, and a MkDocs Material documentation site.
- **Why:** Eliminates root clutter (`.docx`, `.pptx`, duplicate papers/notebooks, unwired prototypes) and matches top-tier open-source AI/systems community standards.

### ADR-08: Unified Topology-Agnostic NOC Studio
- **Decision:** Merge v1's two disconnected dashboards (`:8080` OS-Ken UI and `:8090` Fat-Tree-only Arena) into one FastAPI + SVG/JS **Unified NOC Studio** (`garro studio`) supporting topology switching, live click-to-cut links, Shadow Advisor governance, OpenFlow group plan inspection, and CSV What-If uploads.

---

## 3. Bugs Caught & Hardening Applied During Implementation

1. **1,500× Path-Precomputation Speedup (`src/garro/twin/env.py`):** Replaced repeated weighted Yen's $K$-shortest path enumeration on uniform-delay Clos fabrics ($k=8$ had 992 pairs taking >120s) with unweighted BFS `nx.all_shortest_paths` + module-level read-only `_TOPOLOGY_PATH_CACHE` (`<50 ms` startup).
2. **Workload Load Calibration (`src/garro/twin/workloads.py`):** Initial traffic scaling omitted demand-pair hop length and unbounded Pareto tails, saturating 100% of links at 150% MLU. Recalibrated using demand-node-only average hop length and bounded Pareto elephants so nominal utilization lands in the realistic congestion-sensitive regime (~50–68%).
3. **On-Policy PPO Transition Alignment (`src/garro/models/safe_ppo.py`):** Caught and fixed a rollout buffer ordering bug where post-step state $s_{t+1}$ was appended instead of pre-step state $s_t$; storing exact `snap_cpu` before `twin.step()` guarantees exact importance ratios $\pi_\theta(a_t|s_t) / \pi_{\theta_{\text{old}}}(a_t|s_t)$.
4. **Multi-Elephant Per-Tick Orchestration (`src/garro/replay/evaluator.py`):** Upgraded evaluation and trace replay from steering 1 flow pair per tick (leaving 90% of elephant volume untouched on static OSPF) to scheduling all top active elephant trunks per control interval, matching real SDN/Equinix Fabric controllers.
5. **Anti-Flap Hysteresis & Coastal Subsea Diversity (`safety_shield.py`, `wa_interconnect.py`):** Added `ACE-2Africa-WestCoast` (`Accra <-> Dakar`) coastal redundancy so cutting `MainOne` Abidjan–Dakar doesn't permanently island Dakar, and tightened Safety Shield hysteresis so alive routes never churn unless congestion improves by `>= 3%`.
6. **Security Hardening (`safe_ppo.py`, `trace_loader.py`, `index.html`, `translator.py`):** Enforced `torch.load(..., weights_only=True)`, `25 MiB` CSV upload size ceiling + strict schema validation, explicit DOM HTML escaping (`escHtml`) across all NOC Studio dynamic fields, and zero hardcoded secrets.
7. **Post-Kaggle Training & Credit-Assignment Deep Patch (2026-12-22):**
   - **Persistent Episode Counter (`safe_ppo.py`):** Added `total_episodes_trained` (checkpoint-persisted) and persistent `_train_rng` so multi-block training calls (`6 × 50` episodes) advance across unique seeds instead of replaying episodes `0..49`.
   - **Active-Flow Lagrangian SLA Cost (`safe_ppo.py`, `env.py`):** Switched SLA violation cost from global untouched-flow loss to controllable active-flow loss/latency, capped `lambda_sla` in `[0.0, 2.5]`, and focused reward credit assignment (`80%` active flow + `20%` global MLU) so preference rewards are never drowned out.
   - **Relative Candidate Path Prior & Bounded Residual (`actor_critic.py`):** Normalized candidate path delay/loss/MLU/cost across valid paths in `dim=1` and bounded neural residuals with `3.5 * tanh(...)`, unlocking strong zero-shot preference shifts (`low_latency`: `67.0%` direct vs `subsea_emergency`: `41.8%` direct / `58.2%` diversified backups).
   - **Demand-Weighted Post-Failover KPIs (`env.py`):** Evaluated P95/P99 latency and packet loss strictly on traffic-weighted, post-failover forwarding allocations, fixing the `496 ms` phantom dead-link P99 artifact.
   - **Brownout-Aware Safety Shield (`safety_shield.py`):** Added `brownout_loss_diversion` (`>0.8%` link loss) and dual-threshold hysteresis (`>= 3%` MLU gain OR `>= 0.5%` loss reduction), cutting DCN route flaps by **66%** vs greedy Hedera (`32.7` vs `95.7`) while achieving **0.178%** packet loss (within `0.05%` of omniscient `LP-Oracle`).
   - **WA Dual-Ring Northern Diversity & Calibration (`wa_interconnect.py`, `workloads.py`):** Added Kano's dual terrestrial fiber (`NG-WestNorth-Ring`, `IBA-POP <-> KAN-POP`, 12 Gbps) and calibrated elephant burst scales so fault recovery is physically solvable.
   - **Kaggle Notebook `sys.path` Fix (`notebooks/garro_v2_cloud_gpu_training.ipynb`):** Added `sys.path.insert(0, "/kaggle/working/GARRO/src")` + `importlib.invalidate_caches()` so editable installs work immediately inside running Jupyter kernels without restart.

---

## 4. Complete Module Inventory Built (`src/garro/`)

| Module | Path | Responsibility | Coverage |
| :--- | :--- | :--- | :---: |
| **Config** | `src/garro/config.py` | Frozen Pydantic schemas, YAML loader, 5D `SLAPreference` presets & Dirichlet sampler | 96% |
| **CLI** | `src/garro/cli.py` | Unified `garro` CLI (`version`, `presets`, `topologies`, `validate-config`, `train`, `eval`, `replay`, `studio`, `emulate`) | 92% |
| **Topologies** | `src/garro/topologies/` | `wa_interconnect` (18 PoPs), `leaf_spine` ($k=4..16$), `geant2`, `nsfnet`, immutable fault scenarios | 90–100% |
| **Digital Twin** | `src/garro/twin/` | Vectorized `M/M/1/K` queueing, bimodal workloads, stateful multi-flow env with telemetry lag | 95–100% |
| **AI & Shield** | `src/garro/models/` | Pure-PyTorch `SpatialGraphTransformer`, `PreferenceConditionedPathActorCritic`, `SafeLagrangianPPOAgent`, `GrayBoxSafetyShield` | 90–100% |
| **Baselines** | `src/garro/routing/baselines.py` | `OSPF`, `ECMP`, `Hedera`, `SSDO-NSDI26`, and HiGHS `LP-Oracle` | 92% |
| **Telemetry Replay** | `src/garro/replay/` | Validated CSV/JSON loader + synchronized multi-policy evaluator & Markdown audit generator | 81–99% |
| **Intent Layer** | `src/garro/intent/translator.py` | Air-gapped semantic/preset parser + optional Groq/Gemini/OpenAI/Ollama supervisory LLM | 63% |
| **SDN Bridge** | `src/garro/sdn/` | OpenFlow 1.3 `OFPGT_SELECT` quantized bucket compiler, REST bridge, OS-Ken app & Mininet runner | 73% |
| **NOC Studio** | `src/garro/studio/` | Thread-safe multi-policy session, FastAPI server, XSS-hardened interactive web console | 85–90% |

---

## 5. Verified Benchmark Summary (Kaggle Tesla T4 GPU — 300 Episodes)

All 5 reports and both training curves are archived in `docs/assets/` and documented in full in `docs/benchmarks.md` and `docs/engineering_notes.md`.

- **Cloud Leaf-Spine ($k=4$, `spine_optic_failure`, 10 ep / 640 ticks, 2-tick lag):** `GARRO-v2` (`garro_dcn_k4_v2_best.pt`, `ep50`, `lambda_sla=0.0081`) achieved **`70.5%` MLU** (vs `67.1%` omniscient 0-lag `LP-Oracle`), **`0.144%` packet loss** (**-96.8% vs OSPF [4.452%]**, **-47.3% vs ECMP [0.273%]**, **-43.1% vs Hedera [0.253%]**, **-51.5% vs SSDO-NSDI26 [0.297%]**), **`1.9%` SLA violations** (**-96.4% vs OSPF [52.3%]**, **-65.5% vs ECMP [5.5%]**), **lowest P99 latency (`2.25 ms`, beating `LP-Oracle`'s `2.38 ms`)**, and **`66.2` flaps/run** (**-61.8% vs LP-Oracle [173.4]**, **-61.1% vs Hedera [170.0]**, **-71.8% vs SSDO-NSDI26 [234.9]**).
- **Zero-Shot Generalization ($k=4 \to 80$-switch $k=8$ Clos, 240 ticks, zero retraining):** `GARRO-v2` matched optimal loss at **`17.123%`** (beating `Hedera` `19.179%` and `OSPF` `19.321%`) while cutting flaps to **`55.0`** (**-61.5% vs LP-Oracle [142.8]**, **-52.2% vs Hedera [115.0]**).
- **Zero-Shot Preference Conditioning (`LOS-MDXI -> LON-EQX`, `garro_wa_v2_best.pt`, `<9 ms` inference):**
  - `low_latency`: `[0.653, 0.151, 0.139, 0.057]` (`8.68 ms`)
  - `ixpn_cost_saver`: `[0.560, 0.049, 0.338, 0.053]` (`+19.9 pp` shift onto lower-cost `2Africa` trunk, `7.20 ms`)
  - `subsea_emergency`: `[0.398, 0.220, 0.227, 0.156]` (`60.2%` diversified backup subsea allocation, `6.83 ms`)
- **West-Africa 24h CSV Replay (`data/sample_traces/wa_equinix_ixpn_24h_sample.csv`, `ixpn_cost_saver`):** `GARRO-v2` achieved **#1 lowest transit cost (`$184.93`)**, tied **#1 lowest peak MLU (`69.4%`)**, `100%` IXPN localization, and **`13.0` flaps** (**-27.8% vs Hedera [18.0]**, **-51.9% vs SSDO-NSDI26 [27.0]**).
- **West-Africa Domestic Fiber Cut (`lagos_abuja_fiber_cut`, 10 ep / 640 ticks):** `GARRO-v2` matched `LP-Oracle` on P99 latency (`65.51 ms`) and packet loss (`6.874%` vs `6.872%`, beating `ECMP` `7.019%` and `OSPF` `7.278%`) with **fewer flaps (`43.8`) than `LP-Oracle` (`48.9`), `Hedera` (`64.2`), and `SSDO-NSDI26` (`158.8`, -72.4%)**.
- **West-Africa Quadruple Subsea Cut (`march_2024_subsea_cut`, 10 ep / 640 ticks):** Under physical cutset saturation (`150.0%` MLU / `14.462%` LP-Oracle floor), `GARRO-v2` tracked within `0.12 pp` (`14.586%`) while cutting flaps **-28.4% vs Hedera (`55.6` vs `77.6`)** and **-65.5% vs SSDO-NSDI26 (`161.2`)**.

---

## 6. Literature Grounding (`literature-search-arxiv`)

- **MATE** (Nov 2026): https://arxiv.org/abs/2611.01831v1 — Burst-risk volatility & partial-SDN/SRv6 control lag.
- **Caerus** (Dec 2026, APAC '26): https://arxiv.org/abs/2612.16766v1 — Data-plane localized fast-failover synergy.
- **NeuroRisk** (May 2026): https://arxiv.org/abs/2605.12862v1 — Physics-informed risk-aware TE under correlated failures.
- **SSDO** (USENIX NSDI '26): https://arxiv.org/abs/2504.04027v3 — Solver-free balanced split-ratio DCN/WAN TE baseline.
- **LMTE** (IEEE INFOCOM '26): https://arxiv.org/abs/2602.00941v1 — Supervisory LLM reasoning in WAN TE.
- **DPQ** (IEEE JIoT '26): https://arxiv.org/abs/2505.00918v5 — Lipschitz-continuous dynamic preference multi-objective RL routing.
- **DTAR** (Apr 2026): https://arxiv.org/abs/2604.12382v1 — Action-masked GAT-PPO under link faults.
- **Geminet** (Jun 2025) & **TELGEN** (Mar 2025): https://arxiv.org/abs/2506.23640v2, https://arxiv.org/abs/2503.24203v3 — Zero-shot topology scale generalization.
- **CMADR** (2024) & **Teal** (SIGCOMM '23): https://arxiv.org/abs/2401.09455v1, https://arxiv.org/abs/2210.13763v4 — Lagrangian CMDP & gray-box projection guardrails.

---

## 7. Recommended Next Milestones

1. **Publish Pre-Trained Weights in GitHub Release (`v2.0.0`):** Commit updated Tesla T4 benchmark docs + plots, tag `v2.0.0`, and attach `garro_wa_v2_best.pt` and `garro_dcn_k4_v2_best.pt` (`2.33 MB` each) to the GitHub Release (keeping `.pt` binaries out of git history).
2. **Live NOC Studio Visual Demo:** Run `garro studio --checkpoint checkpoints/garro_wa_v2_best.pt --port 8090` and record a 90-second demo showing click-to-cut subsea failover, live Gate 4 preset switching, and Shadow Advisor approval.
3. **WSL2 Live Emulation Verification:** Run `osken-manager src/garro/sdn/osken_app.py --observe-links` + `sudo garro emulate --topology wa_interconnect` on Ubuntu/WSL2 to verify live OpenFlow 1.3 `OFPGT_SELECT` group tables.
4. **Enable GitHub Pages & Industry Outreach:** Enable GitHub Pages (GitHub Actions source) for live MkDocs docs, then use `docs/industry/equinix_mainone_ixpn_brief.md` + live demo clip to reach out to engineering teams at **MainOne (Equinix)**, **IXPN**, **Rack Centre**, **MTN**, and **Airtel**.
