# CT Body-Composition Analysis Dashboard

[![CI](https://github.com/Oshin-09/ct-bodycomp-dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/Oshin-09/ct-bodycomp-dashboard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end platform for exploring whole-body **CT body-composition data** —
from raw CT scans through AI segmentation to an interactive multi-tab analytics
dashboard with machine learning and an LLM assistant.

The dashboard was originally built around [DAFS](https://www.voronoihealthanalytics.com)
(Voronoi Health Analytics) segmentation output, whose columns follow a
`slab;tissue;metric` naming convention. A bundled **open-data pipeline** lets you
generate the same format from public CT scans using open-source segmentation
tools, so the dashboard is no longer tied to a single export.

> ⚠️ **Research / educational project — not a medical device.** It is not cleared
> by the FDA or CE-marked and must not be used for diagnosis or clinical decisions.
> See [`docs/Regulatory_Roadmap.md`](docs/Regulatory_Roadmap.md) for what regulated
> clinical use would require.

---

## What it does

A Plotly **Dash** app with three top-level tabs:

**1. CT Scan HU Analysis** — 13 linked visualizations over an uploaded cohort:

| Tab | Shows |
|-----|-------|
| Data preview | First rows + cohort stat cards (patients, slabs, tissues, metrics) |
| Body composition | VAT/SAT, liver & muscle HU, myosteatosis, L3 SKM area, Agatston tiers; violin + bar charts; PDF export |
| Coverage matrix | % of patients with valid data per slab × tissue |
| HU distribution | Histogram with clinical reference bands + per-patient box plots |
| Z-score | Standardized deviation heatmap + outlier table |
| Clustering | KMeans patient segmentation + elbow curve |
| L–R symmetry | Left vs right scatter for bilateral tissue pairs + asymmetry index |
| Cohort stats | Mean/SD/IQR per tissue + Welch t-test with Benjamini–Hochberg FDR |
| Outlier inspector | All (patient, tissue, value) rows above a Z threshold |
| Vertebrae count | Patients with valid data per vertebral level |
| Tissue presence | Which tissues appear at which scan regions |
| Slice thickness | Mean ± 95% CI per slab, grouped by sex |
| Missing data | Null % per column |

**2. Machine Learning** — point-and-click supervised learning (Random Forest,
Gradient Boosting, Linear/Logistic, SVM, KNN) over selected body-composition
features, with MICE/KNN/median imputation, feature importance, and correlation.

**3. LLM Assistant** — a CT-specialist chat assistant (local via Ollama by
default) that receives a cohort summary as context.

**Open-data pipeline (`pipeline/`)** — converts public CT scans into the
dashboard's `slab;tissue;metric` CSV format via TotalSegmentator / Comp2Comp,
so you can analyze datasets like TotalSegmentator-v2, SAROS, or VerSe.

---

## Screenshots

> _Add screenshots once you've run the app with data._ Drop PNGs into
> `docs/screenshots/` and reference them here, e.g.
> `![Body composition tab](docs/screenshots/body-composition.png)`.

Good ones to capture: the **Body composition** tab (cards + violin plot), the
**Coverage matrix** heatmap, and the **Clustering** view.

---

## Architecture

![Architecture diagram](docs/architecture.svg)

```
                ┌─────────────────────────────────────────────┐
 Public CT ───▶ │ pipeline/  TotalSegmentator/Comp2Comp →      │
 (DICOM/NIfTI)  │            dafs_bridge → slab;tissue;metric   │──┐
                └─────────────────────────────────────────────┘  │
                                                                  ▼
 DAFS export (CSV/XLSX) ─────────────────────────────────▶  Upload → parse_file()
                                                                  │
                                                   ingest_cohort() │  (DuckDB, columnar)
                                                                  ▼
   app.py (tabs/routing) ── ct_scan_dashboard.py (13 charts) ── ML.py (models)
                  │
                  └── HTTP → llm.py (FastAPI) → Ollama (local LLM)
```

The single source of truth for an uploaded cohort is a DuckDB table; the browser
holds only a short `table_id`. Column names are parsed by `parse_column_name()`
in `utils.py` into `(slab, tissue, metric)`.

---

## Repository layout

```
ct-bodycomp-dashboard/
├── app.py                  # Dash entry point, tab routing, LLM chat UI
├── ct_scan_dashboard.py    # CT analysis layout + 13 chart callbacks
├── ML.py                   # Supervised-learning tab
├── llm.py                  # FastAPI LLM sidecar (Ollama proxy)
├── database.py             # DuckDB ingest/query engine
├── utils.py                # Column parsing, tissue taxonomy, exact column resolution
├── requirements.txt        # Core app dependencies
├── pipeline/               # Open-data → DAFS-format bridge
│   ├── dafs_bridge.py       #   masks + CT → slab;tissue;metric
│   ├── generate_cohort.py   #   CLI orchestrator
│   ├── test_dafs_bridge.py  #   synthetic verification (run this first)
│   ├── requirements.txt
│   └── README.md
└── docs/
    ├── Regulatory_Roadmap.md            # FDA/EU/HIPAA/clinical-validation requirements
    └── OpenData_and_Canada_Positioning.md  # public datasets + career positioning
```

---

## Quick start

```bash
# 1. Environment
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Run the dashboard
python app.py            # → http://127.0.0.1:8050

# 3. (optional) LLM assistant — install Ollama, then:
ollama serve && ollama pull llama3
# app.py auto-starts llm.py on launch; or run it manually: python llm.py
```

Upload a DAFS Publish CSV/XLSX (or a CSV produced by the pipeline below) on the
**CT Scan HU Analysis** tab.

### Generate data from open-source scans

```bash
pip install -r pipeline/requirements.txt
pip install TotalSegmentator            # heavy; GPU recommended

python pipeline/test_dafs_bridge.py     # verify the converter (no downloads)
python pipeline/generate_cohort.py --in ./ct_scans --out cohort_from_open_data.csv
```

Then upload `cohort_from_open_data.csv` like any DAFS file. See
[`pipeline/README.md`](pipeline/README.md) for details and dataset suggestions.

---

## Input data format

Measurement columns are named `slab;tissue;metric`:

- **slab** — anatomical region / vertebral level: `FULL_SCAN`, `L3mid`, `T1start-L5end`, `C1start-C1end` …
- **tissue** — `ALLSKM` (skeletal muscle), `VAT`, `SAT`, `IMAT`, `LIV`, `SPL`, `LKID`, `RKID`, `AOC`, `CAAC`, `TRBCLR` …
- **metric** — `HU_mean`, `HU_std`, `HU_median`, `volume_cm3`, `cross_sectional_area_cm2`, `agatston` …

Plus patient metadata columns (`PatientID`, `PatientSex`, `PatientAge`, `Manufacturer`, …).

---

## Status, limitations & roadmap

This is a research prototype. Known limitations and the path to real-world use are
documented in [`docs/`](docs/):

- **Clinical thresholds** (e.g. myosteatosis < 41 HU, fatty liver, Agatston tiers)
  should be treated as cited, population-specific reference values — see the
  regulatory roadmap. They are not validated for general-population use here.
- **The ML tab** is for exploration; with small cohorts (≈100 scans) it is prone to
  overfitting and should report cross-validated, leakage-free metrics.
- **VAT from TotalSegmentator is approximate** (`torso_fat`); use Comp2Comp for
  accurate VAT/SAT.
- **Not a medical device** — see the disclaimer above.

Roadmap highlights: DICOM ingest + de-identification, validated/version-controlled
thresholds, leak-free ML with honest metrics, and the SaMD compliance path (FDA
510(k) / EU MDR Class IIa + AI Act). Full detail in
[`docs/Regulatory_Roadmap.md`](docs/Regulatory_Roadmap.md).

---

## Testing & development

```bash
make help            # list all targets
make install         # runtime dependencies
make dev             # test dependencies (pytest)
make test            # run the unit suite
make pipeline-test   # bridge self-test (no downloads)
make run             # launch the dashboard
```

Tests live in [`tests/`](tests/) and cover the column parser, exact tissue
resolution (the VAT/SAT fix), patient-id logic, slab pivoting, and the open-data
bridge. **CI** runs the full suite on Python **3.9 and 3.11** on every push
(see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

```bash
pytest -q            # 27 tests
```

---

## Tech stack

Python · Plotly Dash · Pandas · NumPy · DuckDB · scikit-learn · SciPy · statsmodels ·
FastAPI · Flask-Caching · Ollama (LLM) · TotalSegmentator / Comp2Comp (pipeline) · nibabel

## License

MIT — see [`LICENSE`](LICENSE).
