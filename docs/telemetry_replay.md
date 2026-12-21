# Bring-Your-Own-Telemetry (CSV / JSON) Replay Guide

Mode 1 (`garro replay`) lets network engineers evaluate GARRO v2 on **historical anonymized traffic logs** without touching production routers.

---

## 1. CSV Trace Format

Provide a UTF-8 CSV file (up to 25 MiB) with the following columns:

| Column | Required | Type | Description |
| :--- | :---: | :--- | :--- |
| `timestamp` | Yes | ISO-8601 string | Time slice key; rows sharing a timestamp form one synchronized traffic matrix slice. |
| `src` | Yes | PoP code or int | Source PoP code (e.g., `LOS-MDXI`, `TOR-P1-1`) or integer node ID (`0`). |
| `dst` | Yes | PoP code or int | Destination PoP code (e.g., `LON-EQX`, `ABV-IXPN`) or integer node ID (`17`). |
| `demand_mbps` | Yes | Float `[0, 1e6]` | Offered traffic demand in Mbps for `(src, dst)` during this interval. |
| `is_elephant` | Optional | Boolean | `true` / `false` (demands `>= 1000 Mbps` automatically qualify for Tier-2 steering). |
| `fault_event` | Optional | Scenario ID | Optional fault profile active during this slice (e.g., `march_2024_subsea_cut`). |

### Example CSV (`data/sample_traces/wa_equinix_ixpn_24h_sample.csv`)

```csv
timestamp,src,dst,demand_mbps,is_elephant,fault_event
2026-03-14T08:00:00Z,LOS-MDXI,LOS-RACK,4200.0,true,
2026-03-14T08:00:00Z,LOS-MDXI,LON-EQX,5100.0,true,
2026-03-14T12:00:00Z,LOS-MDXI,LON-EQX,7800.0,true,march_2024_subsea_cut
2026-03-14T12:00:00Z,PHC-POP,LIS-EQX,4400.0,true,march_2024_subsea_cut
```

---

## 2. JSON Trace Format

JSON traces wrap the exact same records inside a `"records"` array:

```json
{
  "records": [
    {
      "timestamp": "2026-03-14T12:00:00Z",
      "src": "LOS-MDXI",
      "dst": "LON-EQX",
      "demand_mbps": 7800.0,
      "is_elephant": true,
      "fault_event": "march_2024_subsea_cut"
    }
  ]
}
```

---

## 3. Running the Replay Audit via CLI or Web Studio

```bash
garro replay \
  --trace data/sample_traces/wa_equinix_ixpn_24h_sample.csv \
  --topology wa_interconnect \
  --preset subsea_emergency \
  --report-out artifacts/noc_whatif_audit.md
```

Or upload `.csv` / `.json` directly in the left panel of `garro studio` (`http://127.0.0.1:8090`) to compare **GARRO-v2**, **OSPF**, **ECMP**, **Hedera**, **SSDO-NSDI26**, and **LP-Oracle** side by side.
