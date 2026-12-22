# GARRO v2 — Complete Engineering, Research & Debugging Study Notes

*Author Reference Copy — Compiled 2026-12-22 for Daniel Agbeni (`DanielAgbeni/GARRO`)*  
*Current Branch: `main` | Preserved v1 Academic Archive: branch & tag `v1.0-academic` (`3e542a5`)*

> **How to Read This File:** Open this Markdown document in **VS Code Preview** (`Ctrl+Shift+V`), **Obsidian**, **GitHub**, or **`mkdocs serve`** to see all diagrams and Kaggle training curve images rendered inline. Because it is plain UTF-8 text, it is also readable in Notepad or any terminal editor.

---

## 1. The Big Picture: Why We Rebuilt GARRO From v1 to v2

### What GARRO v1 Did — and Its 4 Forensic Gaps
Before touching a single file, we audited the original HND thesis codebase (now archived untouched on `v1.0-academic`, commit `3e542a5`). GARRO v1 demonstrated promising early ideas (`M/M/1/K` queueing environment, Graph Transformer prototype, OS-Ken OpenFlow controller, and a Fat-Tree web arena), but four honest engineering limitations prevented it from standing up to modern 2026 open-source AI standards or real Nigerian carrier scrutiny:

1. **Saturated Academic Benchmarks:** Classical 14-node NSFNET under smooth static traffic is largely solved — GARRO v1 tied plain OSPF (`499.6073`) on NSFNET and barely edged greedy Hedera (`+0.16%`) on Fat-Tree.
2. **Stateless Single-Flow Twin Resets:** Every step in v1 sampled a single flow on a freshly reset link load vector with zero control-plane telemetry lag. In a zero-lag stateless world, simple greedy heuristics look artificially near-optimal because they never suffer from route flapping or stale counters.
3. **Unconditioned Intent Layer:** The v1 actor-critic did not actually take the operator's SLA/cost preference vector into its neural network layers — meaning changing operator intent could not steer paths without retraining.
4. **Repository Sprawl & Unwired Prototypes:** 35+ root scripts, `.docx`/`.pptx` thesis files, duplicate papers, two disconnected UI servers (`:8080` and `:8090`), and unwired safety/trace modules made the repo hard for external engineers to install, test, or trust.

### The 8 Architecture Decisions That Defined GARRO v2
Through a structured 8-branch design interview (`/grill-me`), we locked in a production-grounded identity:

1. **Real-World Domain Focus:** Pivot primary focus to **West-African Carrier-Neutral Interconnection** (`wa_interconnect`, modeled on **MainOne / Equinix MDXi Lekki**, **IXPN Lagos & Abuja**, **Medallion VI**, **Rack Centre**, **OADC**, **ADC**, **Qua Iboe 2Africa**, **Accra**, **Abidjan**, **Dakar**, **Equinix Lisbon**, **Equinix London**) AND **Cloud / AI Leaf-Spine Data Center Fabrics** (`cloud_leaf_spine`, $k=4\dots16$), keeping NSFNET/GEANT2 only as legacy sanity checks.
2. **Operator KPIs Over Abstract RL Points:** Measure what real NOCs care about — **Mean & P99 Latency (ms)**, **Peak MLU (%)**, **Packet Loss (%)**, **SLA Violation Rate (%)**, **Route Flaps / Run**, **Metered Transit Cost (USD)**, and **IXPN Peering Localization (%)**.
3. **Two-Tier Hybrid SDN Southbound:** Never spam core switches with per-flow hop-by-hop OpenFlow rules. Keep ~90% short "mice" flows on line-rate hardware **ECMP**, and steer only heavy "elephant" trunks / SLA aggregates at ingress switches via **OpenFlow 1.3 `OFPGT_SELECT` weighted split groups** backed by hardware **`watch_port` fast-failover**.
4. **Stateful Multi-Flow Digital Twin:** Model persistent multi-step link loads, exponential smoothing, bimodal mice + heavy-tailed elephant traffic, **2-tick stale control-plane telemetry lag**, rolling burst volatility (`MATE`), partial optical brownouts (interface stays `UP` while dropping packets at 25–40% capacity), hard fiber cuts, and peering (`$0`) vs international subsea transit economics.
5. **Progressive Trust Operator Workflow:**
   - **Mode 1 (`garro replay`):** Offline Bring-Your-Own-Telemetry CSV/JSON What-If SLA & Cost Audit (zero network access required).
   - **Mode 2 (`garro studio` — Shadow Advisor):** Interactive human-in-the-loop web console requiring explicit Approve/Reject clicks before applying route changes.
   - **Mode 3 (`garro emulate` + OS-Ken):** Live closed-loop Linux/WSL2 Mininet + OpenFlow 1.3 `OFPGT_SELECT` execution.
6. **Pure-PyTorch Gray-Box Safe DRL:** Zero custom C++ `torch-scatter`/`torch-sparse` wheels (so `uv pip install -e .` works seamlessly on Windows, Linux, WSL2, macOS, Colab, and Kaggle), explicit 5D preference conditioning $\pi_\theta(a \mid s, \boldsymbol{\alpha})$, Lagrangian SLA constraints, a `<1 ms` deterministic `GrayBoxSafetyShield`, and air-gapped offline NOC presets (with optional Groq/Gemini/OpenAI/Ollama LLM parsing).
7. **Community-Standard Open-Source Packaging:** Clean PEP 621 `src/garro/` layout, strict frozen Pydantic schemas, `pytest` suite enforcing `>=80%` coverage (**currently 92.78%**), Ruff linting, GitHub Actions CI, and a MkDocs Material documentation site.
8. **Unified Topology-Agnostic NOC Studio:** One FastAPI + SVG/JS console (`garro studio`) handling topology switching, live click-to-cut links, Shadow Advisor governance, OpenFlow bucket inspection, and drag-and-drop CSV What-If audits.

---

## 2. Literature Grounding (2023–2026 Research)

Every major design choice in GARRO v2 is grounded in peer-reviewed / arXiv systems networking literature retrieved via `literature-search-arxiv` (arXiv API Terms recorded in `.licenses/literature_search_arxiv_LICENSE.txt`):

| Paper | Venue / Year | Link | Concrete Concept Adopted in GARRO v2 |
| :--- | :--- | :--- | :--- |
| **MATE** | arXiv Nov 2026 | https://arxiv.org/abs/2611.01831v1 | Rolling link burst volatility (`burst_volatility`) feature + realistic control-plane telemetry lag modeling. |
| **Caerus** | APAC '26 / Dec 2026 | https://arxiv.org/abs/2612.16766v1 | Localized data-plane fast-failover (`watch_port` / `OFPGT_FF`) paired with centralized traffic engineering. |
| **NeuroRisk** | arXiv May 2026 | https://arxiv.org/abs/2605.12862v1 | Physics-informed risk-aware residual routing under correlated multi-link outages. |
| **SSDO** | USENIX NSDI '26 | https://arxiv.org/abs/2504.04027v3 | Implemented directly as our competitive `SSDO-NSDI26` solver-free water-filling split-ratio baseline. |
| **LMTE** | IEEE INFOCOM '26 | https://arxiv.org/abs/2602.00941v1 | Supervisory LLM intent translation separated strictly from the sub-10 ms forwarding loop. |
| **DPQ** | IEEE JIoT '26 | https://arxiv.org/abs/2505.00918v5 | Dynamic multi-objective preference-conditioned policy $\pi_\theta(a \mid s, \boldsymbol{\alpha})$ across a simplex of operator priorities. |
| **DTAR** | arXiv Apr 2026 | https://arxiv.org/abs/2604.12382v1 | Action-masked graph-attention PPO for fault-tolerant dynamic routing. |
| **Geminet** & **TELGEN** | 2025 | https://arxiv.org/abs/2506.23640v2, https://arxiv.org/abs/2503.24203v3 | Topology-agnostic graph encoders enabling zero-shot generalization across unseen graph sizes ($k=4 \to k=8$). |
| **CMADR** & **Teal** | 2024 / SIGCOMM '23 | https://arxiv.org/abs/2401.09455v1, https://arxiv.org/abs/2210.13763v4 | Constrained MDP Lagrangian dual ascent + deterministic gray-box capacity projection guardrails. |

---

## 3. How the AI & Safety Architecture Works

### Model Footprint
- **Total Parameters:** `576,420` (compact, fast, production-deployable)
- **Saved Checkpoint Size:** `2.33 MB` per `.pt` file (`weights_only=True` safe — no arbitrary pickle execution)
- **Inference Latency:** `6.8–8.7 ms` per elephant corridor decision (including Graph Transformer forward pass + deterministic Safety Shield)

### Four-Layer Decision Pipeline

1. **Spatial Graph Transformer (`src/garro/models/graph_encoder.py`):**
   - Encodes every network node and directed link (`capacity`, `observed_utilization`, `delay`, `observed_loss`, `burst_volatility`, `transit_cost`, `link_up`) using pure PyTorch message passing (`scatter_reduce_` + `scatter_add_`) augmented with a **Virtual Star Node** so global network state propagates across distant PoPs in 2 layers.
   - Because all layers operate over arbitrary edge lists and node degrees without fixed adjacency matrix sizes, a checkpoint trained on a **20-node $k=4$ Leaf-Spine pod runs zero-shot on an 80-switch $k=8$ fabric** without changing a single weight.

2. **Preference-Conditioned Path Actor-Critic (`src/garro/models/actor_critic.py`):**
   - Takes the live 5-dimensional operator preference vector $\boldsymbol{\alpha} = [\alpha_{\text{lat}}, \alpha_{\text{loss}}, \alpha_{\text{mlu}}, \alpha_{\text{cost}}, \alpha_{\text{flap}}] \in \Delta^5$.
   - Scores up to $K=4$ edge-disjoint / lowest-delay candidate paths by combining:
     - **Physics-Informed Relative Candidate Prior:** Normalizes each candidate path's delay, loss, utilization+burst risk, and transit cost *relative to the other valid candidate paths* (`_rel_norm`), scaled by a learnable temperature (`prior_scale`).
     - **Bounded Neural Graph-Attention Residual:** `3.5 * tanh((attn_logits + mlp_logits) / 3.5)` adds learned temporal/topological congestion foresight on top of the physics prior without ever swamping operator priorities.
   - Dual critics predict both expected preference reward $V_R(s, \boldsymbol{\alpha})$ and expected SLA constraint cost $V_C(s)$.

3. **Safe Lagrangian PPO (`src/garro/models/safe_ppo.py`):**
   - Trains across diverse randomized Dirichlet preferences (`SLAPreference.sample_dirichlet`) and `45%` mid-episode fault injections.
   - Computes separate Generalized Advantage Estimates (GAE) for reward (`adv_r`) and controllable active-flow SLA violations (`adv_c`), combining them via an adaptive Lagrange multiplier $\lambda_{\text{SLA}} \in [0.0, 2.5]$.

4. **Deterministic `<1 ms` Gray-Box Safety Shield (`src/garro/models/safety_shield.py`):**
   - Runs deterministically after every neural decision (even if a future model misbehaves):
     - **Dead-Link Guard:** Immediately zeroes out any path traversing a down link (`OFPGT_FF` parity).
     - **Brownout Loss Diversion:** Detects degraded paths (`>0.8%` observed packet loss) and diverts weight to healthier surviving trunks.
     - **Capacity Guardrail:** Projects split weights so projected link utilization stays at or below `max_safe_utilization` (`92%`).
     - **Dual-Threshold Anti-Flap Hysteresis:** Blocks tiny non-urgent split shifts during the hold-down window unless the new split reduces peak MLU by `>= 3%` OR reduces path loss by `>= 0.5%`.

---

## 4. Complete Engineering Post-Mortem: Every Bug We Encountered & Fixed

This section is intentionally thorough — keeping an honest record of every bug and how we diagnosed it is one of the most valuable references for interviews, architecture reviews, and future iterations.

### Part A: 6 Local Engineering & Security Bugs Caught Before Cloud Training

| # | Bug / Bottleneck Discovered | Root Cause | Exact Fix Applied |
| :---: | :--- | :--- | :--- |
| **1** | **$k=8$ Clos startup hung (`>120s`)** | `nx.shortest_simple_paths` (Yen's algorithm with weights) ran across all 992 node pairs on a uniform-delay Fat-Tree. | Replaced uniform-delay Clos path enumeration with unweighted BFS `nx.all_shortest_paths` + module-level read-only `_TOPOLOGY_PATH_CACHE` -> **`<50 ms` startup (1,500× speedup)** (`src/garro/twin/env.py`). |
| **2** | **100% link saturation (`150%` MLU) at nominal load** | Traffic generator used average graph hop count instead of demand-pair hop count and unbounded Pareto elephant tails. | Calibrated scaling using demand-node-only hop lengths + bounded Pareto elephants so normal load sits in the realistic congestion-sensitive zone (`~50–68%` MLU) (`src/garro/twin/workloads.py`). |
| **3** | **Off-by-one PPO state alignment (`s_{t+1}` stored instead of `s_t`)** | Rollout buffer captured the encoded graph snapshot *after* calling `twin.step()`, corrupting importance ratios $\pi_\theta(a_t|s_t)/\pi_{\theta_{\text{old}}}(a_t|s_t)$. | Captured exact pre-step `snap_cpu` before `twin.step()` (`src/garro/models/safe_ppo.py`). |
| **4** | **Evaluator only steered 1 flow per tick** | Steering 1 elephant pair per tick left ~90% of aggregate elephant volume stuck on static OSPF, masking algorithmic differences. | Upgraded `evaluator.py` to schedule all top active elephant trunks per control interval, matching real carrier/DCN SDN controllers. |
| **5** | **Dakar islanding & naive shield churn** | Cutting `MainOne` Abidjan–Dakar isolated Dakar with zero alternate subsea path; initial shield churned on `<1%` load noise. | Added `ACE-2Africa-WestCoast` (`ACC-MDXI <-> DKR-CLS`) coastal redundancy (`wa_interconnect.py`) and enforced hold-down hysteresis (`safety_shield.py`). |
| **6** | **Security & XSS audit findings** | Unescaped dynamic topology/audit strings in NOC Studio HTML (`index.html`), plus default PyTorch pickle risk on checkpoint load. | Added strict `escHtml()` across all DOM templates, enforced `torch.load(..., weights_only=True)`, and capped CSV trace uploads at `25 MiB` with Pydantic schema checks. |

---

### Part B: Kaggle GPU Environment Observations (Not Bugs — Important Lessons!)

1. **Kaggle Cell 3 `ModuleNotFoundError: No module named 'garro'`:**
   - **Why it happened:** Running `!pip install -e .` in Cell 1 writes a `.pth` editable finder hook into `site-packages`, which a live, already-started Jupyter kernel does not automatically re-read unless `importlib.invalidate_caches()` is called or `src/` is added to `sys.path`.
   - **Fix baked into `notebooks/garro_v2_cloud_gpu_training.ipynb`:** Explicitly prepended `sys.path.insert(0, "/kaggle/working/GARRO/src")` and `importlib.invalidate_caches()` at the top of training/eval cells.

2. **Why Kaggle GPU Utilization Sat at `8–19%` While CPU Hit `100%`:**
   - **Why it happened:** Our graph has `18–20` nodes and `32` links (`576k` parameters). A Tesla T4 GPU executes a forward pass on a 20-node graph in microseconds, then sits idle waiting on the single-threaded Python/NumPy Digital Twin (`twin.step()`, `M/M/1/K` queueing, candidate-path book-keeping) to generate the next transition!
   - **Why this is actually GOOD NEWS for real operators:** In production deployment, a carrier NOC server or SDN controller **does not even need an expensive GPU** — GARRO v2 runs inference on standard server CPUs in **`<9 ms`** using only `2.33 MB` of model weights!

---

### Part C: The 7-Bug Post-Run-1 Deep Forensic Audit (Before vs. After Visual Evidence)

After our very first 300-episode Kaggle Tesla T4 training run (commit `8f4f1bd`), we refused to accept the numbers at face value. Inspecting the Run 1 training plot and terminal tables immediately revealed glaring anomalies:

![GARRO v2 Run 1 Buggy Training Curve — Showing 50-Episode Repeating Sawtooth and 20-43% Loss](assets/wa_training_curve_run1_buggy.jpg)

Look closely at the **Run 1 plot above** — every engineer should know how to spot these red flags:
- The reward curve **repeated the exact same wave 6 times** (`ep 10, 60, 110, 160, 210, 260` were near-identical copies!).
- Packet loss stayed trapped between **`20%` and `43%`** on *every* episode (even non-fault episodes!).
- Validation printed `lambda_sla = 20.000` (pinned permanently at the hard ceiling), `P99 = 496 ms` on fiber cut, and Gate 4 zero-shot preference steering was **completely frozen** (`[0.0, 0.07, 0.81, 0.12]` regardless of whether you selected `low_latency`, `ixpn_cost_saver`, or `subsea_emergency`).

We traced every single symptom down to **7 concrete root causes** and fixed all 7 together in **commit `1d7fd0d`**:

1. **Bug 1 — Repeating 50-Episode Seed Loop (`src/garro/models/safe_ppo.py`):**
   - *Cause:* The notebook called `agent.train_episodes(twin, episodes=50)` inside a 6-block loop (`6 × 50 = 300`), and `train_episodes` reset `ep_seed = self.cfg.seed + ep` (`42..91`) and re-instantiated a fresh RNG on every call! So blocks 2–6 literally replayed the exact same 50 episodes over and over.
   - *Fix:* Added persistent `self.total_episodes_trained` (saved & restored in checkpoints) and persistent `self._train_rng`, so every episode across blocks gets a unique seed (`42..341`).

2. **Bug 2 — `lambda_sla = 20.0` Ceiling Saturation Drowning Out Rewards (`safe_ppo.py`, `env.py`):**
   - *Cause:* The Lagrangian SLA cost penalized *global* untouched background packet loss (`>0.5%`), which was permanently nonzero during oversubscribed episodes. Dual ascent climbed straight to the ceiling `20.0`, multiplying `adv_c` by `20×` and completely obliterating the preference reward gradient `adv_r`.
   - *Fix:* Evaluated SLA violation cost strictly on **controllable active-flow outcomes** (`active_flow_loss_pct` and `active_flow_latency_ms`), capped `lambda_sla` cleanly in `[0.0, 2.5]`, and focused reward credit assignment (`80%` active flow + `20%` global MLU).

3. **Bug 3 — Unbounded Neural Logits Swamping the $\boldsymbol{\alpha}$ Preference Prior (`actor_critic.py`):**
   - *Cause:* Raw `attn_logits + mlp_logits` grew to `±10` while unnormalized `path_delay`/`path_cost` differences between candidate paths were tiny (`~0.08`), so switching $\boldsymbol{\alpha}$ barely nudged the softmax (`<1%` shift in Gate 4).
   - *Fix:* Added per-candidate relative normalization `_rel_norm(metric)` across valid paths (`dim=1`) giving crisp `O(1)` preference contrast, and smoothly bounded the neural residual with `3.5 * tanh((attn_logits + mlp_logits) / 3.5)`.

4. **Bug 4 — Phantom `496 ms` Dead-Link P99 & Unweighted Loss Averaging (`env.py`):**
   - *Cause:* Even after the Safety Shield or hardware fast-failover zeroed out a cut link, `env.py` still computed unweighted averages over all link entries including cut links carrying `0 Mbps` (which held a `500 ms` sentinel delay!).
   - *Fix:* Computed P95/P99 latency and packet loss strictly as **demand-weighted, post-failover metrics** over surviving active allocations — immediately dropping `lagos_abuja_fiber_cut` P99 from `496 ms` to the true physical `65.51 ms`.

5. **Bug 5 — Oversubscribed Subsea Bursts + Single-Homed Kano Bottleneck (`wa_interconnect.py`, `workloads.py`):**
   - *Cause:* `KAN-POP` (Kano) only had one uplink (`ABV-IXPN <-> KAN-POP`), so cutting Abuja or surging Northern traffic created an unsolvable physical drop; simultaneously, subsea burst multipliers exceeded total cable capacity even on non-fault ticks (`20–43%` baseline loss).
   - *Fix:* Added Kano's dual terrestrial ring (`NG-WestNorth-Ring`: `IBA-POP <-> KAN-POP`, 12 Gbps, raising WA topology from `31 -> 32` links) and calibrated elephant burst factors so healthy episodes sit near `0.0%–0.3%` loss.

6. **Bug 6 — Brownout-Blind Safety Shield (`safety_shield.py`):**
   - *Cause:* The shield checked `link_up` and `utilization <= 92%`, but ignored partial optical brownouts where a link stayed `UP` at `50%` utilization while suffering `2–5%` FEC packet loss.
   - *Fix:* Added `brownout_loss_diversion` (`>0.8%` observed link loss) and dual-threshold hysteresis (`>= 3%` MLU reduction OR `>= 0.5%` packet loss reduction).

7. **Bug 7 — Seed-Flaky Persistence Unit Test (`tests/test_topologies_and_twin.py`):**
   - *Cause:* After calibrating workloads, one random seed in the persistence test happened to pick a light mice pair instead of a heavy elephant corridor.
   - *Fix:* Pinned the test explicitly to the guaranteed Tier-2 elephant corridor `(0, 17)` (`LOS-MDXI -> LON-EQX`).

---

## 5. Final Kaggle Tesla T4 GPU Run Results (Commit `1d7fd0d`)

After pushing commit `1d7fd0d` and re-running the full 300-episode Kaggle Tesla T4 notebook for both topologies, **every single fix held cleanly**:

### Verified Checkpoint Artifacts (Extracted Locally in `checkpoints/`)

| Checkpoint File | Topology | Best Epoch | Parameters | File Size | Final `lambda_sla` | Local `weights_only=True` Load |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `checkpoints/garro_wa_v2_best.pt` | `wa_interconnect` (18 PoPs, 32 links) | `ep150` / 300 | `576,420` | `2.33 MB` | `0.1851` | Verified OK |
| `checkpoints/garro_dcn_k4_v2_best.pt` | `cloud_leaf_spine` $k=4$ (20 switches, 32 links) | `ep50` / 300 | `576,420` | `2.33 MB` | `0.0081` | Verified OK |

### Run 2 Training Curves (Compare Directly With Run 1 Above!)

![GARRO v2 West-Africa Interconnect Training Curve — Fixed Run 2](assets/wa_training_curve.png)

![GARRO v2 Leaf-Spine k=4 Training Curve — Fixed Run 2](assets/dcn_training_curve.png)

**How to Interpret These Two Plots Confidently:**
1. **No Repeating Wave:** The 50-episode periodic sawtooth from Run 1 is completely gone — all 300 episodes show genuine stochastic diversity.
2. **Healthy Loss Baseline:** Normal (non-fault) episodes sit right at **`0.00%–0.3%` packet loss** (down from `20–43%` in Run 1!). The sharp vertical spikes (`~9–10%` on WA, `~3–6%` on DCN) correspond to the `45%` of training episodes where a severe mid-episode physical outage (`march_2024_subsea_cut` or `spine_optic_failure`) was injected.
3. **Why Reward Starts High (`~700` WA / `~860–975` DCN) Instead of Starting at Zero:** Because GARRO v2 uses a **Residual-RL + Physics-Informed Prior** architecture, Episode 1 already routes intelligently instead of taking blind random walks. PPO learns Graph Transformer residual adjustments on top of the prior (notice the DCN `MA-15` curve peaking near **`~980`** around episodes `280–290`).

---

### Complete 5-Benchmark & Gate 4 Summary Table (Exact Tesla T4 Outputs)

*(Full untruncated source `.md` reports are stored in `GARRO Outputs/` and rendered in full in [benchmarks.md](benchmarks.md).)*

#### 1. Flagship Result — Cloud Leaf-Spine DCN (`k=4`, `spine_optic_failure`, 640 ticks)
| Policy | Mean Lat | P99 Lat | Peak MLU | Packet Loss | SLA Viol | Flaps / Run |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LP-Oracle** *(0-lag ceiling)* | 1.50 ms | 2.38 ms | 67.1% | 0.111% | 0.2% | 173.4 |
| **GARRO-v2** *(2-tick lag + shield)* | **1.53 ms** | **2.25 ms** | **70.5%** | **0.144%** | **1.9%** | **66.2** |
| **ECMP** | 1.66 ms | 2.25 ms | 78.2% | 0.273% | 5.5% | 22.5 |
| **Hedera** *(greedy NSDI)* | 1.51 ms | 2.53 ms | 76.5% | 0.253% | 7.5% | 170.0 |
| **SSDO-NSDI26** *(NSDI '26)* | 1.59 ms | 2.37 ms | 78.9% | 0.297% | 9.2% | 234.9 |
| **OSPF** | 1.56 ms | 2.66 ms | 100.7% | 4.452% | 52.3% | 52.9 |

- **-96.8% loss** & **-96.4% SLA violations** vs OSPF; **-47.3% loss** & **-65.5% SLA violations** vs ECMP; **-61.1% fewer flaps** vs Hedera; **-71.8% fewer flaps** vs SSDO-NSDI26; **better P99 (`2.25` vs `2.38 ms`)** and **-61.8% fewer flaps** than even the omniscient `LP-Oracle`!

#### 2. Zero-Shot Topology Transfer ($k=4 \to 80$-Switch $k=8$ Clos, 240 ticks, Zero Retraining)
- **`GARRO-v2`** matched the best achievable loss at **`17.123%`** (beating `Hedera` `19.179%` and `OSPF` `19.321%`) with only **`55.0` flaps** vs **`142.8` (`LP-Oracle`, -61.5%)**, **`115.0` (`Hedera`, -52.2%)**, and **`111.8` (`OSPF`, -50.8%)**.

#### 3. West-Africa Domestic Fiber Cut (`lagos_abuja_fiber_cut`, 640 ticks)
- **`GARRO-v2`** matched `LP-Oracle` (`6.874%` vs `6.872%` loss, `65.51 ms` P99, beating `ECMP` `7.019%` and `OSPF` `7.278%`) while achieving **fewer flaps (`43.8`) than `LP-Oracle` (`48.9`), `Hedera` (`64.2`, -31.8%), and `SSDO-NSDI26` (`158.8`, -72.4%)**.

#### 4. West-Africa Quadruple Subsea Cut (`march_2024_subsea_cut`, 640 ticks)
- Even `LP-Oracle` hit the physical cutset floor (`150.0%` MLU, `14.462%` loss — mirroring the real March 2024 quadruple West-Africa cable outage where surviving fiber cannot carry 100% of peak load). `GARRO-v2` tracked within `0.12 pp` (`14.586%`), kept **100% IXPN local**, saved `USD 14.79` vs `SSDO-NSDI26`, and cut flaps to **`55.6`** vs `77.6` (`Hedera`, -28.4%) and `161.2` (`SSDO-NSDI26`, -65.5%).

#### 5. West-Africa 24h NOC CSV What-If Replay (`wa_equinix_ixpn_24h_sample.csv`, `ixpn_cost_saver`)
- **`GARRO-v2`** achieved **#1 lowest transit spend (`USD 184.93`)**, tied **#1 lowest peak MLU (`69.4%`)**, `100%` IXPN localization, and **`13.0` flaps** vs `16.0` (`LP-Oracle`), `18.0` (`Hedera`), and `27.0` (`SSDO-NSDI26`).

#### 6. Gate 4 Zero-Shot SLA/Cost Preference Steering (`LOS-MDXI -> LON-EQX`, `<9 ms` Inference)
| Live Operator Preset | Path Split Weights `[P1, P2, P3, P4]` | Latency | Instant Zero-Shot Behavior |
| :--- | :--- | ---: | :--- |
| `low_latency` | `[0.653, 0.151, 0.139, 0.057]` | `8.68 ms` | Pins `65.3%` on fastest corridor. |
| `ixpn_cost_saver` | `[0.560, 0.049, 0.338, 0.053]` | `7.20 ms` | Shifts `+19.9 pp` to cheaper `2Africa` trunk. |
| `subsea_emergency` | `[0.398, 0.220, 0.227, 0.156]` | `6.83 ms` | Spreads `60.2%` across all 3 backup subsea paths. |

---

## 6. Quick Reference: Commands to Run Anytime

Activate your local Python 3.12 virtual environment first (`c:\Users\Daniel Agbeni\Documents\DevProject\GARRO`):

```powershell
.\.venv\Scripts\Activate.ps1
```

### Launch Unified NOC Studio With Your Trained Tesla T4 Models
```powershell
# West-Africa Subsea + IXPN NOC Studio (with trained ep150 checkpoint)
garro studio --topology wa_interconnect --checkpoint checkpoints/garro_wa_v2_best.pt --port 8090

# Cloud Leaf-Spine Data Center NOC Studio (with trained ep50 checkpoint)
garro studio --topology cloud_leaf_spine --checkpoint checkpoints/garro_dcn_k4_v2_best.pt --port 8090
```

### Run Mode 1 Offline CSV What-If Replay Audit
```powershell
garro replay `
  --trace data/sample_traces/wa_equinix_ixpn_24h_sample.csv `
  --topology wa_interconnect `
  --checkpoint checkpoints/garro_wa_v2_best.pt `
  --preset ixpn_cost_saver
```

### Run All Local Quality Gates & Preview Docs Site
```powershell
ruff check src tests
pytest --cov=garro --cov-fail-under=80
mkdocs build --strict
mkdocs serve   # Opens live MkDocs Material docs at http://127.0.0.1:8000
```

---

## 7. Remaining Roadmap (To Ship & Pitch Publicly)

1. **Git Commit & GitHub Release `v2.0.0`:** Push the updated docs and `docs/assets/` training plots, tag `v2.0.0`, and attach the two `2.33 MB` `.pt` weights (`garro_wa_v2_best.pt` and `garro_dcn_k4_v2_best.pt`) to the GitHub Release assets (keeping `.pt` files out of git commits).
2. **Record a 90-Second NOC Studio Demo Clip:** Run `garro studio` with `garro_wa_v2_best.pt`, click to cut a subsea cable, switch presets (`low_latency` -> `ixpn_cost_saver` -> `subsea_emergency`), approve a Shadow Advisor split plan, and inspect the OpenFlow 1.3 `OFPGT_SELECT` bucket output.
3. **Optional WSL2 Live OpenFlow Emulation Proof:** Run `osken-manager src/garro/sdn/osken_app.py --observe-links` alongside `sudo garro emulate --topology wa_interconnect` on WSL2 Ubuntu.
4. **Enable GitHub Pages & Start Nigerian Industry Outreach:** Enable GitHub Pages (Actions source) in repository settings so `https://danielagbeni.github.io/GARRO/` goes live automatically, then use [equinix_mainone_ixpn_brief.md](industry/equinix_mainone_ixpn_brief.md) to initiate engineering conversations with **MainOne / Equinix**, **IXPN**, **Rack Centre**, **MTN**, and **Airtel**.
