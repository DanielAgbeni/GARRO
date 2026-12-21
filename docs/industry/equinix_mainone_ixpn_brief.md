# Industry Technical Brief: MainOne (an Equinix Company), IXPN & Nigerian Carrier Outreach

*Prepared for Network Architecture, Interconnection, and NOC Engineering Teams in Nigeria & West Africa.*

---

## 1. Operational Problem Statement

West African digital infrastructure sits at the intersection of **carrier-neutral data centers** (MDXi Lekki, Digital Realty/Medallion VI, Rack Centre, OADC, ADC), **local peering** (**IXPN** Lagos & Abuja), **terrestrial backhaul rings**, and **international subsea gateways** (**MainOne, 2Africa, Equiano, WACS** terminating in Lisbon and London).

During everyday operations and major fault events—such as the **March 2024 multi-cable West African subsea disruptions**, partial optical brownouts (elevated FEC/packet loss without hard BGP link-down), domestic road-construction fiber cuts on the Lagos–Ibadan–Abuja corridor, or fintech/CDN flash crowds—static shortest-path routing and blind ECMP hashing struggle in three ways:

1. **Brownout Blindness:** When a subsea or terrestrial span degrades to 25–40% effective capacity with 1.5–3.5% packet loss, BGP/OSPF keep pinning critical traffic onto the degraded path because the interface remains `UP`.
2. **Control-Loop Oscillation:** Naive congestion-triggered scripts react to 1–5 second sFlow/SNMP counter snapshots by shifting entire bulk flows at once, causing route flapping across backup cables.
3. **Peering vs. Transit Cost Leakage:** Suboptimal multipath splits inadvertently spill domestic or cache-eligible bursts across metered international transit rather than keeping eligible flows localized across **IXPN** and metro DCI rings.

---

## 2. How GARRO v2 Fits Existing Carrier & Data Center Fabrics

GARRO v2 does **not** require replacing core routers or installing per-flow OpenFlow rules across every hop:

- **Ingress / Border Split-Weight Control:** Operates exclusively on high-volume aggregates ("elephant" trunks and SLA classes) at border PoPs or ToR/Leaf ingress switches, outputting multi-path split weights compatible with **OpenFlow 1.3 `OFPGT_SELECT` groups**, **WCMP next-hop groups**, or **SRv6 / SD-WAN ingress policies**.
- **5-Axis Real-Time NOC Governance:** A single trained Graph-Transformer model adapts in `<3 ms` to live operator priorities (`ixpn_cost_saver`, `subsea_emergency`, `low_latency`, `balanced`, `bulk_dc_sync`) without retraining.
- **Deterministic `<1 ms` Gray-Box Safety Shield:** Enforces hard link-utilization ceilings (`<= 92%`), immediate pruning of down paths, and hold-down hysteresis so no neural recommendation can ever blackhole traffic or trigger route flapping.

---

## 3. Reference 18-PoP West-Africa Topology (`wa_interconnect`)

| Tier | Modeled PoPs (`code`) | Modeled Links & Economics |
| :--- | :--- | :--- |
| **Lagos Peering & Colocation Core** | `LOS-MDXI` (MDXi Lekki), `LOS-IXPN` (IXPN Core), `LOS-MED` (Medallion VI), `LOS-RACK` (Rack Centre), `LOS-OADC` (Equiano Campus), `LOS-ADC` (Eko Atlantic), `LOS-CLS` | Zero-transit IXPN peering (`$0/Gbps`, `<1.2 ms`) + metro dark-fiber DCI rings. |
| **Nigerian Regional & Coastal Diversity** | `QIB-CLS` (Qua Iboe 2Africa Landing), `PHC-POP` (Port Harcourt), `IBA-POP` (Ibadan), `BEN-POP` (Benin/Asaba), `ABV-IXPN` (Abuja Wuse 2), `KAN-POP` (Kano) | Dual West/East domestic terrestrial rings + 600 km Southern diversity backhaul to Qua Iboe. |
| **West-Africa & European Gateways** | `ACC-MDXI` (Accra), `ABJ-MDXI` (Abidjan), `DKR-CLS` (Dakar), `LIS-EQX` (Equinix LS1 Lisbon), `LON-EQX` (Equinix LD8 / LINX London) | Distinct `MainOne`, `2Africa`, `Equiano`, and `WACS` subsea trunks (`~85–105 ms` RTT). |

---

## 4. Zero-Risk 3-Step Pilot Proposal for Engineering Teams

1. **Stage 1 — Offline Anonymized CSV Trace Replay (Zero Network Access):**
   Export 24 hours of anonymized PoP-to-PoP or interface utilization CSV counters (`timestamp,src,dst,demand_mbps`) and run `garro replay`. GARRO produces an offline **What-If SLA & Transit-Cost Savings Audit** quantifying P99 latency, MLU, and brownout loss improvements.
2. **Stage 2 — Read-Only NOC Shadow Advisor:**
   Feed read-only sFlow/NetFlow/SNMP aggregates into `garro studio` (*Advisor Mode*) so NOC engineers can inspect path explanations and Safety Shield audits side-by-side with existing routing.
3. **Stage 3 — Lab / Staging Ingress Group Validation:**
   Validate multi-path split updates in an isolated staging pod or Open vSwitch / SONiC / SRv6 lab topology.

---

## 5. Outreach Note Template (Email / LinkedIn)

> **Subject:** Open-Source SDN Traffic Engineering PoC for West-Africa Subsea Resilience & IXPN Peering (`GARRO v2`)
>
> Hello [Name / Network Architecture Team],
>
> I am a networking & AI software engineer based in Nigeria working on **GARRO v2** (https://github.com/DanielAgbeni/GARRO), an open-source Gray-Box Graph-Attention Traffic Engineering engine modeled specifically around West African interconnection challenges—including multi-cable subsea brownouts (MainOne / 2Africa / Equiano / WACS), IXPN peering localization, and Leaf-Spine colocation fabrics.
>
> Because production NOCs require strict safety and progressive validation, I built an offline **"Bring-Your-Own-Telemetry" CSV Replay Auditor** (`garro replay`) and a **Human-in-the-Loop NOC Studio** (`garro studio`) backed by a sub-millisecond deterministic capacity & anti-flapping safety shield.
>
> I would value 15 minutes of feedback from your engineering team on whether our 18-PoP West-Africa interconnection & brownout assumptions match the operational realities you see in production—or to test an anonymized sample trace format together.
>
> Best regards,  
> **Daniel Oluwafemi Agbeni**
