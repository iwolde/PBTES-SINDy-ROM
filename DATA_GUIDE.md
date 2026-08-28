# ALTAYR Experimental Dataset Guide & Instrumentation Layout

This guide provides technical specifications, sensor coordinate layouts, physical calibration formulas, and data access conventions for the **ALTAYR Packed-Bed Thermal Energy Storage (PBTES)** experimental repository from Plataforma Solar de Almería (PSA-CIEMAT).

---

## 🏛️ Experimental Facility Overview

The ALTAYR pilot facility is a high-temperature packed-bed thermal energy storage system operating with air as the heat transfer fluid (HTF) and spherical ceramic/alumina packing.

| Parameter | Value | Physical Unit | Description |
|:---|:---|:---|:---|
| **Vessel Internal Radius ($R$)** | $25.0$ | $\text{cm}$ ($0.25\text{ m}$) | Cylindrical storage chamber radius |
| **Vessel Height ($L$)** | $50.0$ | $\text{cm}$ ($0.50\text{ m}$) | Active bed axial height |
| **Cross-Sectional Area ($A_{\text{tot}}$)** | $625\pi \approx 1963.5$ | $\text{cm}^2$ ($0.19635\text{ m}^2$) | Total internal cross section |
| **Operating Fluid** | Air | HTF | Atmospheric forced convection |
| **Porous Bed Material** | Ceramic / Alumina | Solid matrix | In `Ensayos con relleno` configurations |
| **Maximum Operating Temperature** | Up to $750.0$ | $^\circ\text{C}$ ($1023.15\text{ K}$) | Concentrated solar/electric heating |
| **Air Mass Flow Rate Range ($\dot{m}$)** | $0.0\text{ to }1200.0$ | $\text{kg/h}$ ($0.0\text{ to }0.333\text{ kg/s}$) | Blower-driven operational airflow |

---

## 📡 Sensor Network & Column Layout

Raw data files are tab-separated text files (`.txt`) with decimal commas (e.g. `19,785` $\to 19.785$). Each data row corresponds to a $1\text{ s}$ sampling acquisition.

```text
Row Structure (111 Raw Columns -> 110 Usable Signals):
┌───────────────────────────┬───────────────────────────┬───────────────────────────┐
│ Columns 0 to 54           │ Columns 55 to 104         │ Columns 105 to 109        │
│ 55 Interior Thermocouples │ 50 Surface Thermocouples  │ 5 Process Variables       │
│ Type-K (Ch 1001-2015)     │ Type-T (Ch B10-B59)       │ Col 105: Air Mass Flow    │
└───────────────────────────┴───────────────────────────┴───────────────────────────┘
```

### 1. Interior Thermocouples (Columns 0–54)
55 mineral-insulated K-type thermocouple probes distributed across **11 axial heights (A0 to A10)** and **4 concentric radial zones**:
- **Axial Heights:** $z \in \{0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50\}\text{ cm}$ ($\Delta z = 5.0\text{ cm}$).
- **Radial Rings:**
  - **Ring 0 (Center Core, $r = 0.0\text{ cm}$):** SP1001 probes at even levels.
  - **Ring 1 (Core / INT-MID, $r = 10.0\text{ cm}$):** 4-probe quadrants across all levels.
  - **Ring 2 (Intermediate, $r = 19.0\text{--}22.0\text{ cm}$):** Outer probes at odd levels.
  - **Ring 3 (Near-Wall, $r = 24.5\text{ cm}$):** Near-shell boundary probes at odd levels.

### 2. Surface & Shell Thermocouples (Columns 55–104)
50 surface-mounted T-type thermocouples attached along the external metallic shell and insulation layers. Used to monitor wall boundary losses and evaluate $T_{\mathrm{wall}}(t) = \frac{1}{N_{\mathrm{surf}}} \sum_{j} T_{\mathrm{surf}, j}(t)$.

### 3. Process Variables (Columns 105–109)
Per official PSA-CIEMAT instrumentation documentation, only **Column 105** is active at the Almería facility:

| Absolute Column | Process Variable | Engineering Unit | Physical Conversion Formula |
|:---|:---|:---|:---|
| **Column 105** | **Air Mass Flow Rate ($\dot{m}$)** | $\text{mA} \to \text{kg/h}$ | $\dot{m}_{\mathrm{kg/h}} = 10000 \times \text{val}_{\mathrm{mA}} - 40$ |
| Column 106 | Bypass Ambient | Discarded | Not installed at PSA facility |
| Column 107 | Pump Outlet Temperature | Discarded | Not installed at PSA facility |
| Column 108 | External Flow | Discarded | Not installed at PSA facility |
| Column 109 | Unassigned Channel | Discarded | Unused channel |

> **Flow State Flag:** The blower is actively circulating fluid if `val_mA > 0.001` (i.e. $\dot{m} > 0$). In Path D Weak WENDy pipelines, mass flow is converted to SI units: $u = \dot{m}_{\mathrm{kg/h}} / 3600\text{ [kg/s]}$.

---

## 📐 Radial Annular Partition & Cross-Sectional Weights

Because the vessel is cylindrical, equal radial steps correspond to quadratically expanding cross-sectional areas. The cross-section is partitioned into 4 concentric annular shells centered on the physical sensor positions:

| Ring $i$ | Radial Domain $r$ [cm] | Sensor Probes | Annular Area $A_i$ [$\text{cm}^2$] | Exact Weight $w_i = A_i / A_{\text{tot}}$ | Cross-Section Share |
|:---|:---|:---|:---|:---|:---|
| **0** | $[0.0, 5.0]$ | Center Core (SP1001) | $25\pi$ | **0.0400** | 4.00% |
| **1** | $(5.0, 15.0]$ | Core / INT-MID ($r = 10.0\text{ cm}$) | $200\pi$ | **0.3200** | 32.00% |
| **2** | $(15.0, 23.0]$ | Intermediate ($r = 22.0\text{ cm}$) | $304\pi$ | **0.4864** | 48.64% |
| **3** | $(23.0, 25.0]$ | Near-Wall ($r = 24.5\text{ cm}$) | $96\pi$ | **0.1536** | 15.36% |
| **Total** | $[0.0, 25.0]$ | All 55 interior sensors | $625\pi$ | **1.0000** | **100.00%** |

### Dynamic Weight Renormalization
To prevent spatial bias when outer rings are uninstrumented at even levels (or when transient sensor faults occur), the area-weighted axial temperature $\langle T \rangle(z_k, t)$ is evaluated as:
$$\bar{T}_{\mathrm{ring}\,i}(z_k, t) = \frac{1}{|\mathcal{S}_{i,k,\mathrm{valid}}(t)|} \sum_{j \in \mathcal{S}_{i,k,\mathrm{valid}}(t)} T_j(t)$$
$$\langle T \rangle(z_k, t) = \frac{\sum_{i \in \mathcal{I}_{\mathrm{valid}}(z_k, t)} w_i \, \bar{T}_{\mathrm{ring}\,i}(z_k, t)}{\sum_{i \in \mathcal{I}_{\mathrm{valid}}(z_k, t)} w_i}$$

---

## 🗄️ Experimental Campaign Catalog (22 Valid + 3 Skipped Files)

The raw experimental repository is located in `Ensayos ALTAYR Colab Chile/`:

```text
Ensayos ALTAYR Colab Chile/
├── Ensayos con relleno/         # 10 Packed-Bed test runs (9 valid + 1 0-byte file)
└── Ensayos sin relleno/         # 15 Fluid-Bed test runs (13 valid + 2 short checks)
```

### Packed-Bed Campaigns (`Ensayos con relleno/`)
| File Identifier | Duration [h] | Peak $T$ [$^\circ\text{C}$] | Operational Notes |
|:---|:---|:---|:---|
| `20260513-105548-.txt` | 23.0 | 446.2 | Initial thermal cycle |
| `20260514-102739-.txt` ★ | 94.9 | 606.0 | **Primary Headline Benchmark Campaign (In-Sample)** |
| `20260518-115141-.txt` | 664.1 | 707.2 | **Multi-Week Continuous Testing (239,076 time steps)** |
| `20260617-134803-.txt` | --- | --- | *Skipped (0-byte unrecorded file)* |
| `20260629-104003-.txt` | 167.7 | 303.5 | Long low-temperature cycle ($\text{RMSE}_T = 29.15\text{ K}$) |
| `20260708-103001-.txt` | 45.3 | 520.8 | Medium temperature cycling |
| `20260710-081410-.txt` | 71.4 | 505.0 | Multi-phase charge/discharge |
| `20260713-082053-.txt` | 47.7 | 704.1 | High-temperature severe cycling ($704^\circ\text{C}$) |
| `20260715-082821-.txt` | 46.7 | 404.0 | Controlled discharge test |
| `20260717-073639-.txt` | 168.6 | 489.6 | 7-day extended standby cooling test |

### Fluid-Bed Campaigns (`Ensayos sin relleno/`)
| File Identifier | Duration [h] | Peak $T$ [$^\circ\text{C}$] | Operational Notes |
|:---|:---|:---|:---|
| `20251201-130538-.txt` | 22.9 | 684.0 | Standby cooling test ($\text{RMSE}_T = 12.31\text{ K}$) |
| `20251202-123148-.txt` | 22.0 | 246.1 | Low-temperature fluid test |
| `20251203-110242-.txt` | 167.0 | 418.5 | Extended 7-day cycle |
| `20251210-115052-.txt` | 2.1 | 557.2 | Fast transient test |
| `20251212-105417-.txt` | 70.0 | 749.9 | Maximum temperature run ($749.9^\circ\text{C}$) |
| `20251217-100722-.txt` | --- | --- | *Skipped ($n_t = 78 < 100$)* |
| `20251217-103256-.txt` | 5.8 | 673.2 | Rapid charge cycle |
| `20251217-162605-.txt` | 41.0 | 638.4 | Standby thermal relaxation |
| `20251219-100353-.txt` | 6.0 | 653.8 | Forced discharge transient |
| `20260114-112302-.txt` | 2.5 | 322.7 | Short cycle test |
| `20260121-105016-.txt` | 0.9 | 300.0 | Rapid verification test |
| `20260126-101615-carga.txt`| 3.3 | 643.1 | Explicitly labeled charge test |
| `20260126-133702-.txt` ★ | 166.4 | 641.5 | **Primary Fluid Bed Benchmark Campaign** |
| `20260211-131801-.txt` | 4.2 | 337.5 | Intermediate thermal cycle |
| `20260212-183256-.txt` | --- | --- | *Skipped ($n_t = 39 < 100$)* |

---

## 🛠️ Loading API & Python Usage

The canonical data ingestion module is [`src/load_altayr.py`](src/load_altayr.py):

```python
from src.load_altayr import load_experiment, extract_area_weighted_profile

# Ingest packed-bed reference campaign with automatic NaN/error cleaning
exp = load_experiment(
    "Ensayos ALTAYR Colab Chile/Ensayos con relleno/20260514-102739-.txt",
    subsample=10,        # Subsample every 10 seconds
    filter_errors=True   # Replace 9.9e37 and negative spikes with NaNs
)

# Extract structured outputs
T_interior = exp["T_interior"]         # shape: (nt, 55) [deg C]
T_surface = exp["T_surface"]           # shape: (nt, 50) [deg C]
mass_flow = exp["mass_flow_kg_h"]      # shape: (nt,)     [kg/h]

# Extract exact 1D area-weighted profile <T>(z, t)
T_weighted, z_levels = extract_area_weighted_profile(exp)
print(f"Loaded {T_weighted.shape[0]} time steps across {len(z_levels)} axial levels.")
```
