# Quickstart Guide

GARRO v2 installs as a clean PEP 621 Python package (`garro`) with **zero custom C++ PyG wheel compilation** required—working natively on **Windows**, **Linux**, **WSL2**, **macOS (Apple Silicon MPS)**, **Google Colab**, and **Kaggle GPUs**.

---

## 1. Installation (60 Seconds)

=== "Using `uv` (Recommended)"

    ```bash
    git clone https://github.com/DanielAgbeni/GARRO.git
    cd GARRO
    uv venv --python 3.12 .venv
    # Activate (.venv\Scripts\activate on Windows, or source .venv/bin/activate on Linux/macOS)
    uv pip install -e ".[dev,docs]"
    ```

=== "Using `pip`"

    ```bash
    git clone https://github.com/DanielAgbeni/GARRO.git
    cd GARRO
    python -m venv .venv
    source .venv/bin/activate  # Windows: .venv\Scripts\activate
    pip install -e ".[dev,docs]"
    ```

Verify your installation:

```bash
garro version
garro topologies
garro presets
```

---

## 2. Launch the Unified NOC Studio (Interactive Web Console)

Run the cross-platform FastAPI NOC Studio (no root privileges or Mininet required):

```bash
garro studio --topology wa_interconnect --port 8090
```

Open **`http://127.0.0.1:8090`** in your browser to:

- Inspect live utilization heatmaps across the **18-PoP West-Africa Subsea + IXPN + Equinix/MainOne** fabric or switch live to the **MDXi Cloud Leaf-Spine Pod**.
- Trigger the **March 2024 Multi-Cable Subsea Cut** or click any link to simulate an instant fiber cut.
- Toggle between **Mode 3 (Autonomous Closed-Loop)** and **Mode 2 (NOC Shadow Advisor)** with human-in-the-loop Approve/Reject governance.
- Upload a CSV trace in **Mode 1 (BYO Telemetry Replay)** to generate an instant What-If Audit.

---

## 3. Run a "Bring-Your-Own-Telemetry" CSV Replay Audit

Replay the included 24-hour West-Africa subsea brownout & IXPN peering sample trace:

```bash
garro replay \
  --trace data/sample_traces/wa_equinix_ixpn_24h_sample.csv \
  --topology wa_interconnect \
  --preset ixpn_cost_saver \
  --report-out artifacts/wa_replay_audit.md
```

---

## 4. Train & Benchmark Checkpoints

Train a Preference-Conditioned Safe Lagrangian PPO model across randomized Dirichlet SLA/cost profiles:

```bash
# Train on West-Africa Interconnection Fabric
garro train --topology wa_interconnect --episodes 80 --output checkpoints/garro_wa.pt

# Evaluate against OSPF, ECMP, Hedera, SSDO-NSDI26, and LP-Oracle under subsea brownout
garro eval \
  --topology wa_interconnect \
  --checkpoint checkpoints/garro_wa.pt \
  --fault march_2024_subsea_cut \
  --episodes 10 \
  --report-out artifacts/wa_subsea_benchmark.md
```

---

## 5. Live Linux / WSL2 Mininet + OS-Ken OpenFlow 1.3 Emulation

On Ubuntu 22.04+ or Windows WSL2 with `mininet` and `openvswitch-switch` installed:

```bash
pip install -e ".[sdn]"

# Terminal 1: Launch OS-Ken OpenFlow 1.3 Select-Group Controller
osken-manager src/garro/sdn/osken_app.py --observe-links

# Terminal 2: Launch Mininet Emulated Topology
sudo garro emulate --topology wa_interconnect
```
