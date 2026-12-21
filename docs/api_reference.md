# CLI & REST API Reference

---

## 1. Command-Line Interface (`garro`)

| Command | Summary | Example |
| :--- | :--- | :--- |
| `garro version` | Print installed GARRO package version. | `garro version` |
| `garro topologies` | List reference topologies, node/link counts, and built-in fault profiles. | `garro topologies` |
| `garro presets` | Display the 5 built-in offline NOC SLA/cost preference vectors. | `garro presets` |
| `garro validate-config` | Validate a YAML configuration file against Pydantic schemas. | `garro validate-config -c configs/wa_interconnect.yaml` |
| `garro train` | Train Preference-Conditioned Safe Lagrangian PPO in the Digital Twin. | `garro train -t wa_interconnect -e 80 -o checkpoints/wa.pt` |
| `garro eval` | Run synchronized 6-way benchmark (GARRO-v2 vs OSPF, ECMP, Hedera, SSDO-NSDI26, LP-Oracle). | `garro eval -t wa_interconnect -f march_2024_subsea_cut` |
| `garro replay` | Replay an operator CSV/JSON telemetry trace and emit a What-If NOC Audit. | `garro replay --trace data/sample_traces/wa_equinix_ixpn_24h_sample.csv` |
| `garro studio` | Launch the Unified FastAPI + Web NOC Studio console. | `garro studio --port 8090` |
| `garro emulate` | Launch live Mininet + Open vSwitch topology on Linux / WSL2. | `sudo garro emulate -t cloud_leaf_spine` |

---

## 2. Unified NOC Studio REST API (`garro.studio.server`)

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/api/health` | Health probe returning active topology, version, and trust mode. |
| `GET` | `/api/topology` | Full node coordinates, link capacities/costs, and fault scenario catalog. |
| `GET` | `/api/state` | Current tick snapshot, 5-policy NOC KPIs, link heatmaps, and OpenFlow group plan. |
| `POST` | `/api/tick` | Advance `{"steps": 1..25}` synchronized simulation ticks. |
| `POST` | `/api/mode` | Switch operator governance mode (`{"mode": "autonomous" \| "advisor"}`). |
| `POST` | `/api/advisor/approve` | Approve pending Shadow Advisor split-weight recommendation. |
| `POST` | `/api/advisor/reject` | Reject pending Shadow Advisor update and hold current weights. |
| `POST` | `/api/topology` | Switch active topology (`wa_interconnect`, `cloud_leaf_spine`, `geant2`, `nsfnet`). |
| `POST` | `/api/fault` | Inject a named fault scenario (e.g., `{"scenario": "march_2024_subsea_cut"}`). |
| `POST` | `/api/fault/clear` | Restore all physical links to nominal capacity. |
| `POST` | `/api/link/toggle` | Toggle fiber/subsea cut on edge `{"u": int, "v": int}`. |
| `POST` | `/api/intent` | Apply preset, natural-language intent, or explicit 5D `SLAPreference`. |
| `POST` | `/api/replay/upload` | Multipart upload of `.csv` / `.json` trace returning instant What-If Audit JSON + Markdown. |
