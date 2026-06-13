# Pipeline — Open-source CT → DAFS-format CSV (the "bridge")

This folder makes the dashboard **data-agnostic**: it turns any public CT scan into
the same `slab;tissue;metric` CSV your dashboard already understands, so you are no
longer tied to a single DAFS export. Nothing in the dashboard changes — you just
upload the generated CSV like any DAFS file.

```
CT (DICOM/NIfTI)
  → TotalSegmentator (total + tissue_types)  → per-structure masks (.nii.gz)
  → [optional] Comp2Comp                      → VAT/SAT + Agatston
  → dafs_bridge.scan_to_dafs_row              → DAFS wide row
  → dafs_bridge.rows_to_csv                   → cohort CSV  → Upload in dashboard
```

## Files

| File | Role |
|------|------|
| `dafs_bridge.py` | Tool-agnostic converter: CT array + masks → DAFS `slab;tissue;metric` columns. The core logic; depends only on numpy/pandas. |
| `generate_cohort.py` | CLI orchestrator: runs the segmentation tools on a folder of scans and calls the bridge. |
| `test_dafs_bridge.py` | Synthetic, dependency-free test proving the metric math and DAFS-format/ingest compatibility. Run it first. |
| `_synth_cohort.csv` | Example bridge output (one synthetic scan) — shows the exact column format. |

## Install

```bash
pip install TotalSegmentator nibabel pandas numpy
pip install comp2comp        # optional: accurate VAT/SAT + Agatston
```

## Use

```bash
# verify the conversion layer (no GPU, no downloads):
python test_dafs_bridge.py

# end-to-end on a folder of scans (each a DICOM dir or .nii.gz):
python generate_cohort.py --in ./ct_scans --out ../cohort_from_open_data.csv

# bridge-only, if masks already exist:
python generate_cohort.py --ct scan.nii.gz --seg-dir ./segmentations \
    --scan-id scan_001 --out ../one_scan.csv
```

Then open the dashboard and upload the resulting CSV.

## What maps cleanly — and what to watch

- **Vertebral slabs** (`L3mid`, `L3start-L3end`, …) are derived from TotalSegmentator's
  per-vertebra masks (C1–L5), so the dashboard's vertebrae/slab features work.
- **Organs** (LIV, SPL, LKID, RKID, PANC, HRT, AO, lungs, …) map 1:1 from the `total` task.
- **Muscle / fat:** `skeletal_muscle → ALLSKM`, `subcutaneous_fat → SAT`, `intermuscular_fat → IMAT`.
- ⚠️ **VAT is approximate.** TotalSegmentator's `torso_fat` is internal fat, not pure
  visceral fat. For accurate VAT/SAT at L3, use **Comp2Comp** and feed its values in
  (extend `parse_comp2comp_agatston`/add a VAT/SAT parser). The bridge maps `torso_fat → VAT`
  only as a placeholder.
- **Agatston** (AOC/CAAC) is not computed here — pass it through from Comp2Comp via the
  `agatston=` argument.

## License note

TotalSegmentator's `tissue_types` task (muscle/subcutaneous/torso/intermuscular fat) is
**non-commercial**. Fine for a research/portfolio build; for a commercial product, either
license it or compute fat/muscle from the Apache-2.0 `total` masks with HU thresholding +
pyradiomics. The bridge code itself is yours to license as you wish.

## Metric definitions (match the DAFS Publish dictionary)

`volume_voxels` = ROI voxel count · `volume_cm3` = voxels × voxel_mm³ / 1000 ·
`cross_sectional_area_pixels` = voxels / slices-in-slab · `cross_sectional_area_cm2` =
csa_pixels × pixel_mm² / 100 · `HU_mean/std/median/min/max` over ROI voxels.
