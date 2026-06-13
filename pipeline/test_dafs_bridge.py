"""
Synthetic verification for dafs_bridge.

Builds a tiny CT with KNOWN geometry/HU, runs the bridge, and asserts the DAFS
metrics equal hand-computed values. Then round-trips the CSV and confirms it
parses exactly like a DAFS export (parse_column_name → 3 parts, PatientID present,
no defined_slab so parse_file treats it as a scan-level file).

Run:  python test_dafs_bridge.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                # pipeline/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (utils.py)

from dafs_bridge import scan_to_dafs_row, rows_to_csv
from utils import parse_column_name

# ── Build synthetic scan ─────────────────────────────────────────────────────
# shape (X=10, Y=10, Z=20); spacing 1×1×2 mm → voxel=2 mm³, pixel=1 mm²
X, Y, Z = 10, 10, 20
spacing = (1.0, 1.0, 2.0)
ct = np.full((X, Y, Z), -1000.0)            # air background

# skeletal muscle: 4×4 block over z 5..14 (10 slices) = 160 voxels @ 50 HU
muscle = np.zeros((X, Y, Z), bool); muscle[0:4, 0:4, 5:15] = True
ct[muscle] = 50.0
# subcutaneous fat: 4×4 block, full height z 0..19 (20 slices) = 320 voxels @ -100 HU
sat = np.zeros((X, Y, Z), bool); sat[6:10, 6:10, :] = True
ct[sat] = -100.0
# vertebrae for slab definition
vL3 = np.zeros((X, Y, Z), bool); vL3[4:6, 4:6, 8:12] = True    # z 8..11
vL1 = np.zeros((X, Y, Z), bool); vL1[4:6, 4:6, 14:18] = True   # z 14..17

raw_masks = {
    "skeletal_muscle": muscle,
    "subcutaneous_fat": sat,
    "vertebrae_L3": vL3,
    "vertebrae_L1": vL1,
}

row = scan_to_dafs_row(ct, raw_masks, spacing,
                       scan_folder="synth_001", patient_id="synth_001",
                       agatston={"CAAC": 123.4})

# ── Assertions: hand-computed expectations ───────────────────────────────────
def approx(a, b, t=1e-6): return abs(a - b) <= t

checks = {
    # FULL_SCAN muscle: 160 vox; vol_cm3=160*2/1000; csa=160/20 slices
    "FULL_SCAN;ALLSKM;volume_voxels": 160,
    "FULL_SCAN;ALLSKM;volume_cm3": 0.32,
    "FULL_SCAN;ALLSKM;cross_sectional_area_pixels": 8.0,
    "FULL_SCAN;ALLSKM;cross_sectional_area_cm2": 0.08,
    "FULL_SCAN;ALLSKM;HU_mean": 50.0,
    "FULL_SCAN;ALLSKM;HU_std": 0.0,
    "FULL_SCAN;ALLSKM;HU_min": 50.0,
    "FULL_SCAN;ALLSKM;HU_max": 50.0,
    # L3 slab (z8..11, 4 slices): muscle 4 slices × 16 = 64 vox; csa=64/4=16
    "L3start-L3end;ALLSKM;volume_voxels": 64,
    "L3start-L3end;ALLSKM;cross_sectional_area_pixels": 16.0,
    # L3mid (z=9, single slice): 16 vox; csa=16
    "L3mid;ALLSKM;volume_voxels": 16,
    "L3mid;ALLSKM;cross_sectional_area_pixels": 16.0,
    # SAT full height: 320 vox; csa=320/20=16
    "FULL_SCAN;SAT;volume_voxels": 320,
    "FULL_SCAN;SAT;cross_sectional_area_pixels": 16.0,
    "FULL_SCAN;SAT;HU_mean": -100.0,
    # Agatston passthrough
    "FULL_SCAN;CAAC;agatston": 123.4,
}

failures = []
for col, expected in checks.items():
    if col not in row:
        failures.append(f"MISSING {col}"); continue
    if not approx(float(row[col]), float(expected)):
        failures.append(f"{col}: got {row[col]}, expected {expected}")

# VAT must be absent (no torso_fat mask provided)
if any(c.startswith("FULL_SCAN;VAT;") for c in row):
    failures.append("VAT columns should be absent (no torso_fat mask)")

# meta: two vertebrae, superior L1, inferior L3
assert row["verts_in_scan"] == 2, row.get("verts_in_scan")
assert row["most_superior_vert_in_scan"] == "L1", row.get("most_superior_vert_in_scan")
assert row["most_inferior_vert_in_scan"] == "L3", row.get("most_inferior_vert_in_scan")

# ── DAFS-format / dashboard-ingest compatibility ─────────────────────────────
out_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_synth_cohort.csv")
rows_to_csv([row], out_csv)
df = pd.read_csv(out_csv)                      # comma-delimited, names contain ';'

assert "defined_slab" not in df.columns, "must be scan-level (no defined_slab)"
assert "PatientID" in df.columns, "PatientID required for resolve_patient_id"

meas_cols = [c for c in df.columns if c.count(";") == 2]
parsed_ok = 0
for c in meas_cols:
    s, t, m = parse_column_name(c)
    if s and t and m:
        parsed_ok += 1
assert parsed_ok == len(meas_cols), "every measurement column must parse to (slab,tissue,metric)"

# spot-check the parser on one column
s, t, m = parse_column_name("L3mid;ALLSKM;HU_mean")
assert (s, t, m) == ("L3mid", "ALLSKM", "HU_mean"), (s, t, m)

print("=" * 60)
if failures:
    print("FAILURES:")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print(f"ALL CHECKS PASSED")
print(f"  measurement columns generated : {len(meas_cols)}")
print(f"  all parse to slab;tissue;metric: yes ({parsed_ok}/{len(meas_cols)})")
print(f"  slabs present: {sorted({c.split(';')[0] for c in meas_cols})}")
print(f"  tissues present: {sorted({c.split(';')[1] for c in meas_cols})}")
print(f"  CSV written: {out_csv}")
print("=" * 60)
