# GARRO v2: Gray-Box Graph-Attention Safe DRL for SDN Traffic Engineering

**GARRO v2** (*Graph-Attention Reinforcement Routing Orchestrator*) is an open-source, operator-first Traffic Engineering (TE) platform for **Carrier-Neutral Interconnection Fabrics** (Subsea + IXP + Metro) and **Cloud / AI Leaf-Spine Data Center Networks**.

Traditional routing protocols (**OSPF**, **BGP shortest-path**, and **Hardware ECMP**) are blind to transient microbursts, partial subsea cable brownouts, elephant-flow hash collisions, and peering-vs-transit economics. Meanwhile, naive greedy congestion-aware heuristics (**Hedera**) oscillate violently under realistic control-plane telemetry lag (0.5s–5s).

GARRO v2 bridges academic Safe Deep Reinforcement Learning and production NOC workflows through a **Gray-Box Architecture**:

1. **Spatial Graph Transformer + Virtual Star Node** — Zero-shot topology generalization across variable graph sizes and link cuts (100% pure PyTorch, zero C++ extension wheel friction).
2. **Preference-Conditioned Path-Attention Policy $\pi_\theta(a \mid s, \boldsymbol{\alpha})$** — Adapts multi-path traffic splits in `<3 ms` across 5 live NOC priorities (**Latency, Loss, Max Link Utilization, Transit Cost, and Flap Damping**) without retraining.
3. **Deterministic Gray-Box Safety Shield (`<1 ms`)** — Prunes dead/blackholed links, projects split weights below hard link capacity ceilings ($U_{\max} \le 0.92$), and enforces hold-down hysteresis to eliminate route flapping.
4. **Two-Tier Hybrid SDN Forwarding** — Leaves ~90% short "mice" flows on line-rate hardware ECMP while steering heavy elephant/critical SLA demands via OpenFlow 1.3 `OFPGT_SELECT` weighted groups with `watch_port` fast-failover.

---

## Progressive Trust Operator Pipeline

Production network operators never allow an untested AI agent to push live router configurations on Day 1. GARRO v2 ships with three progressive deployment modes:

| Trust Stage | Command / Surface | Operator Workflow |
| :--- | :--- | :--- |
| **Mode 1: Offline Trace Replay** | `garro replay --trace your_logs.csv` | Drop anonymized CSV/JSON interface or demand logs into GARRO to generate a **What-If SLA & Transit-Cost Savings Audit Report** with zero live-network contact. |
| **Mode 2: NOC Shadow Advisor** | `garro studio` (*Advisor Mode*) | Streams telemetry into the Unified NOC Studio, explains candidate path splits and Safety Shield checks, and waits for **1-click human NOC approval**. |
| **Mode 3: Closed-Loop SDN** | `garro emulate` + OS-Ken Bridge | Installs quantized OpenFlow 1.3 `OFPGT_SELECT` group buckets with hardware `watch_port` fast-failover on Open vSwitch / Mininet testbeds. |

---

## Built-In Reference Topologies

- **`wa_interconnect` (West-Africa Subsea, IXPN & Equinix/MainOne Metro — 18 PoPs, 30 Links):** Models Lagos carrier-neutral colocation campuses (**MDXi Lekki**, **Medallion VI**, **Rack Centre**, **OADC**, **ADC**), **IXPN Lagos & Abuja** zero-transit peering, **Qua Iboe 2Africa** southern landing + 600 km terrestrial diversity ring, regional West African PoPs (**Accra**, **Abidjan**, **Dakar**), and international subsea trunks (**MainOne, 2Africa, Equiano, WACS**) to **Lisbon** and **London**.
- **`cloud_leaf_spine` (MDXi Cloud & AI Clos Fabric — $k=4 \dots 16$):** Models Leaf-Spine data center pods under bimodal mice/elephant workloads, distributed GPU AllReduce waves, storage incast microbursts, and asymmetric spine transceiver brownouts.
- **`geant2` & `nsfnet`:** Retained for external academic reproducibility and unit sanity checks.
