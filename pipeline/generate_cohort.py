"""
generate_cohort.py — Orchestrate: public CT → segmentation → DAFS-format CSV.

Pipeline:
    CT (DICOM dir or NIfTI)
      → TotalSegmentator  (total + tissue_types tasks)   → per-structure masks
      → [optional] Comp2Comp                             → VAT/SAT + Agatston
      → dafs_bridge.scan_to_dafs_row                     → DAFS wide row
      → dafs_bridge.rows_to_csv                          → cohort CSV

The resulting CSV loads directly in the dashboard (Upload → parse_file), because
its columns are named `slab;tissue;metric` exactly like a DAFS Publish export.

INSTALL (heavy; needs a GPU for reasonable speed):
    pip install TotalSegmentator nibabel pandas numpy
    # optional, for accurate VAT/SAT + Agatston:
    pip install comp2comp

USAGE
    # A) run end-to-end on a folder of scans (each a DICOM dir or .nii.gz):
    python generate_cohort.py --in ./ct_scans --out ./cohort_from_open_data.csv

    # B) bridge only, if you already have TotalSegmentator masks:
    python generate_cohort.py --seg-dir ./segmentations --ct scan.nii.gz \
        --scan-id scan_001 --out ./one_scan.csv

Note: TotalSegmentator's `tissue_types` task (skeletal_muscle / subcutaneous_fat
/ torso_fat / intermuscular_fat) is licensed NON-COMMERCIAL. Fine for a research
/ portfolio build; obtain a license before any commercial use.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

from dafs_bridge import (
    TOTALSEG_TISSUE_GROUPS,
    VERTEBRA_LABELS,
    load_nifti,
    scan_to_dafs_row,
    rows_to_csv,
)

# Every tool label the bridge might need = tissue-group labels + vertebrae.
NEEDED_LABELS = sorted(
    {l for labels in TOTALSEG_TISSUE_GROUPS.values() for l in labels}
    | set(VERTEBRA_LABELS)
)


def run_totalsegmentator(ct_path: str, out_dir: str) -> None:
    """Run TotalSegmentator's `total` and `tissue_types` tasks into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    base = ["TotalSegmentator", "-i", ct_path, "-o", out_dir]
    # `total` gives organs + vertebrae; `tissue_types` gives muscle/fat compartments.
    subprocess.run(base, check=True)
    subprocess.run(base + ["--task", "tissue_types"], check=True)


def load_masks(seg_dir: str, labels: list[str]) -> dict:
    """Load each <label>.nii.gz in seg_dir as a binary mask array."""
    masks = {}
    for label in labels:
        for ext in (".nii.gz", ".nii"):
            path = os.path.join(seg_dir, label + ext)
            if os.path.exists(path):
                arr, _ = load_nifti(path)
                masks[label] = (arr > 0)
                break
    return masks


def parse_comp2comp_agatston(c2c_dir: str) -> dict:
    """
    Best-effort parse of Comp2Comp aortic-calcium output for AOC/CAAC Agatston.
    Returns {} if not found. (Comp2Comp writes CSVs under <out>/metrics/.)
    """
    import pandas as pd
    out = {}
    for csv in glob.glob(os.path.join(c2c_dir, "**", "*.csv"), recursive=True):
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        cols = {c.lower(): c for c in df.columns}
        agcol = next((cols[c] for c in cols if "agatston" in c), None)
        if agcol is not None and len(df):
            # heuristic: a single aggregate aortic calcium score
            out["AOC"] = float(pd.to_numeric(df[agcol], errors="coerce").dropna().sum())
            break
    return out


def process_one(ct_path: str, work_dir: str, scan_id: str,
                seg_dir: str | None, c2c_dir: str | None) -> dict | None:
    if seg_dir is None:
        seg_dir = os.path.join(work_dir, scan_id + "_seg")
        run_totalsegmentator(ct_path, seg_dir)

    masks = load_masks(seg_dir, NEEDED_LABELS)
    if not masks:
        print(f"[warn] no usable masks for {scan_id} in {seg_dir}", file=sys.stderr)
        return None

    ct_hu, spacing = load_nifti(ct_path)
    agatston = parse_comp2comp_agatston(c2c_dir) if c2c_dir else None
    return scan_to_dafs_row(ct_hu, masks, spacing,
                            scan_folder=scan_id, patient_id=scan_id,
                            agatston=agatston)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_dir",
                    help="Folder of scans (each a DICOM dir or .nii.gz).")
    ap.add_argument("--ct", help="Single CT NIfTI (use with --seg-dir).")
    ap.add_argument("--seg-dir", help="Pre-computed TotalSegmentator masks dir "
                    "(skip running the tool).")
    ap.add_argument("--c2c-dir", help="Comp2Comp output dir (for Agatston).")
    ap.add_argument("--scan-id", default="scan_001",
                    help="Scan id when using --ct/--seg-dir.")
    ap.add_argument("--work", default="./_seg_work", help="Scratch dir for masks.")
    ap.add_argument("--out", required=True, help="Output cohort CSV path.")
    args = ap.parse_args()

    rows = []
    if args.seg_dir:                      # single-scan bridge-only mode
        if not args.ct:
            ap.error("--ct is required with --seg-dir")
        row = process_one(args.ct, args.work, args.scan_id, args.seg_dir, args.c2c_dir)
        if row:
            rows.append(row)
    elif args.in_dir:                     # batch mode
        entries = sorted(glob.glob(os.path.join(args.in_dir, "*")))
        for i, ct_path in enumerate(entries):
            scan_id = f"scan_{i:04d}_" + os.path.basename(ct_path).split(".")[0]
            try:
                row = process_one(ct_path, args.work, scan_id, None, args.c2c_dir)
                if row:
                    rows.append(row)
                    print(f"[ok] {scan_id}: {len([c for c in row if ';' in c])} measurement cols")
            except subprocess.CalledProcessError as e:
                print(f"[fail] {scan_id}: TotalSegmentator error {e}", file=sys.stderr)
    else:
        ap.error("provide --in <folder>  OR  --ct <nifti> --seg-dir <masks>")

    if not rows:
        print("No scans processed.", file=sys.stderr)
        sys.exit(1)
    path = rows_to_csv(rows, args.out)
    print(f"\nWrote {len(rows)} scan(s) → {path}")
    print("Upload this CSV in the dashboard exactly like a DAFS export.")


if __name__ == "__main__":
    main()
