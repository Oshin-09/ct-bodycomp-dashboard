"""
dafs_bridge.py — Convert open-source CT segmentation output into the DAFS
`slab;tissue;metric` CSV schema consumed by ct_scan_dashboard.parse_file().

This module is DECOUPLED from the dashboard: it depends only on numpy/pandas
(nibabel optional, for loading NIfTI). It takes a CT volume in Hounsfield Units
plus a dict of binary segmentation masks and emits one wide row per scan whose
columns are named exactly like a DAFS Publish "by_scan" export:

    <slab>;<tissue>;<metric>

so the existing dashboard ingests the result with zero changes.

----------------------------------------------------------------------------
DAFS metric definitions reproduced here (per the DAFS Publish CSV Dictionary):
  volume_voxels               total voxels in the ROI within the slab
  volume_cm3                  volume_voxels * voxel_volume_mm3 / 1000
  cross_sectional_area_pixels mean voxels-per-slice across the slab's slices
                              ( = volume_voxels / n_slices_in_slab )
  cross_sectional_area_cm2    cross_sectional_area_pixels * pixel_area_mm2 / 100
  HU_mean / HU_std / HU_median / HU_min / HU_max   over CT voxels in the ROI
  agatston                    coronary/aortic calcium score (passthrough only —
                              compute with Comp2Comp; see generate_cohort.py)

NOTE on axes: the CT array is assumed (X, Y, Z) with Z = the axial-slice axis
(nibabel's default for axial CT). `spacing` is (sx, sy, sz) in mm.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

# ── Label map: segmentation-tool label → DAFS tissue code ────────────────────
# Each DAFS tissue maps to a list of tool labels that are OR-ed (unioned) into a
# single mask. This lets us combine, e.g., TotalSegmentator's split lung lobes
# into a single LLUNG/RLUNG, or every bone label into ALLBONE.

TOTALSEG_TISSUE_GROUPS: dict[str, list[str]] = {
    # Soft tissue / body composition (from TotalSegmentator `tissue_types` task)
    "ALLSKM": ["skeletal_muscle"],
    "SAT":    ["subcutaneous_fat"],
    "VAT":    ["torso_fat"],            # APPROXIMATE: torso_fat ≈ internal fat,
                                        # not pure VAT. Prefer Comp2Comp VAT/SAT.
    "IMAT":   ["intermuscular_fat"],
    # Organs (from `total` task)
    "LIV":    ["liver"],
    "SPL":    ["spleen"],
    "LKID":   ["kidney_left"],
    "RKID":   ["kidney_right"],
    "PANC":   ["pancreas"],
    "GB":     ["gallbladder"],
    "HRT":    ["heart"],
    "AO":     ["aorta"],
    "BRAIN":  ["brain"],
    "BLADDER": ["urinary_bladder"],
    "LLUNG":  ["lung_upper_lobe_left", "lung_lower_lobe_left"],
    "RLUNG":  ["lung_upper_lobe_right", "lung_middle_lobe_right",
               "lung_lower_lobe_right"],
    "TRACH":  ["trachea"],
}

# Vertebra labels in superior→inferior order, used to define anatomical slabs.
VERTEBRA_LABELS: list[str] = (
    [f"vertebrae_C{i}" for i in range(1, 8)]
    + [f"vertebrae_T{i}" for i in range(1, 13)]
    + [f"vertebrae_L{i}" for i in range(1, 6)]
)

# DAFS metric names (order preserved in output columns).
METRICS = [
    "cross_sectional_area_pixels", "cross_sectional_area_cm2",
    "volume_voxels", "volume_cm3",
    "HU_mean", "HU_std", "HU_median", "HU_min", "HU_max",
]


# ── NIfTI loading (optional dependency) ──────────────────────────────────────

def load_nifti(path: str) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load a NIfTI file → (array, (sx, sy, sz) mm). Requires nibabel."""
    import nibabel as nib
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj)
    zooms = img.header.get_zooms()[:3]
    return arr, (float(zooms[0]), float(zooms[1]), float(zooms[2]))


# ── Core metric computation ──────────────────────────────────────────────────

def _slice_axis_counts(mask: np.ndarray) -> np.ndarray:
    """Voxels per axial slice (sum over the in-plane X,Y axes)."""
    return mask.sum(axis=(0, 1))


def structure_metrics(
    ct_hu: np.ndarray,
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    z_range: tuple[int, int] | None = None,
) -> dict[str, float] | None:
    """
    Compute the DAFS metric set for one binary mask within an optional slab
    z-range [z0, z1] inclusive. Returns None if the ROI is empty.
    """
    sx, sy, sz = spacing
    voxel_mm3 = sx * sy * sz
    pixel_mm2 = sx * sy

    m = mask.astype(bool)
    if z_range is not None:
        z0, z1 = z_range
        sub = np.zeros_like(m)
        sub[:, :, z0:z1 + 1] = m[:, :, z0:z1 + 1]
        m = sub
        n_slices = max(1, z1 - z0 + 1)
    else:
        n_slices = m.shape[2]

    n_vox = int(m.sum())
    if n_vox == 0:
        return None

    hu = ct_hu[m].astype(np.float64)
    csa_pixels = n_vox / n_slices            # mean voxels-per-slice across slab

    return {
        "cross_sectional_area_pixels": round(csa_pixels, 2),
        "cross_sectional_area_cm2":    round(csa_pixels * pixel_mm2 / 100.0, 4),
        "volume_voxels":               n_vox,
        "volume_cm3":                  round(n_vox * voxel_mm3 / 1000.0, 4),
        "HU_mean":                     round(float(hu.mean()), 2),
        "HU_std":                      round(float(hu.std()), 2),
        "HU_median":                   round(float(np.median(hu)), 2),
        "HU_min":                      round(float(hu.min()), 2),
        "HU_max":                      round(float(hu.max()), 2),
    }


# ── Slab definition from vertebra masks ──────────────────────────────────────

def build_slabs(
    masks: dict[str, np.ndarray],
    n_z: int,
) -> dict[str, tuple[int, int] | None]:
    """
    Return a dict {slab_name: (z0, z1) | None}. FULL_SCAN spans the whole volume
    (None = no restriction). Each vertebra present yields a `<V>start-<V>end`
    full-height slab and a `<V>mid` single mid-slice slab, matching DAFS naming
    and the dashboard's slab dropdown groups.
    """
    slabs: dict[str, tuple[int, int] | None] = {"FULL_SCAN": None}
    for vlabel in VERTEBRA_LABELS:
        if vlabel not in masks:
            continue
        zc = _slice_axis_counts(masks[vlabel].astype(bool))
        zidx = np.nonzero(zc)[0]
        if zidx.size == 0:
            continue
        z0, z1 = int(zidx.min()), int(zidx.max())
        vname = vlabel.replace("vertebrae_", "")          # e.g. "L3"
        slabs[f"{vname}start-{vname}end"] = (z0, z1)
        zmid = (z0 + z1) // 2
        slabs[f"{vname}mid"] = (zmid, zmid)
    return slabs


# ── Tissue mask assembly (apply the label-group union) ───────────────────────

def assemble_tissue_masks(
    raw_masks: dict[str, np.ndarray],
    groups: dict[str, list[str]] = TOTALSEG_TISSUE_GROUPS,
) -> dict[str, np.ndarray]:
    """Union tool labels into DAFS tissue masks. Missing labels are skipped."""
    out: dict[str, np.ndarray] = {}
    for dafs_tissue, labels in groups.items():
        present = [raw_masks[l] for l in labels if l in raw_masks]
        if not present:
            continue
        combined = present[0].astype(bool)
        for extra in present[1:]:
            combined = combined | extra.astype(bool)
        out[dafs_tissue] = combined
    return out


# ── Top-level: one scan → DAFS wide row ──────────────────────────────────────

def scan_to_dafs_row(
    ct_hu: np.ndarray,
    raw_masks: dict[str, np.ndarray],
    spacing: tuple[float, float, float],
    scan_folder: str,
    patient_id: str | None = None,
    extra_meta: dict | None = None,
    agatston: dict[str, float] | None = None,
) -> dict:
    """
    Build a single DAFS-format row (dict {column: value}) for one scan.

    raw_masks : {tool_label: binary_array}, including vertebra labels.
    agatston  : optional {"AOC": score, "CAAC": score} from Comp2Comp.
    """
    sx, sy, sz = spacing
    row: dict = {
        "scan_folder": scan_folder,
        "PatientID": patient_id or scan_folder,
        "voxel_size_WxLxH": f"{sx:g}x{sy:g}x{sz:g}",
    }
    if extra_meta:
        row.update(extra_meta)

    slabs = build_slabs(raw_masks, ct_hu.shape[2])
    tissue_masks = assemble_tissue_masks(raw_masks)

    # report which vertebrae were found (DAFS-style meta)
    verts = [v.replace("vertebrae_", "") for v in VERTEBRA_LABELS
             if v in raw_masks and raw_masks[v].astype(bool).any()]
    row["verts_in_scan"] = len(verts)
    if verts:
        row["most_superior_vert_in_scan"] = verts[0]
        row["most_inferior_vert_in_scan"] = verts[-1]

    for slab_name, z_range in slabs.items():
        for tissue, mask in tissue_masks.items():
            stats = structure_metrics(ct_hu, mask, spacing, z_range)
            if stats is None:
                continue
            for metric, value in stats.items():
                row[f"{slab_name};{tissue};{metric}"] = value

    # Agatston passthrough (only meaningful at FULL_SCAN for AOC/CAAC)
    if agatston:
        for tissue, score in agatston.items():
            row[f"FULL_SCAN;{tissue};agatston"] = round(float(score), 2)

    return row


def rows_to_csv(rows: list[dict], out_path: str) -> str:
    """Write a list of scan rows to a DAFS-style wide CSV (comma-delimited)."""
    df = pd.DataFrame(rows)
    # Meta columns first, then sorted measurement columns (nice for inspection).
    meta = [c for c in df.columns if ";" not in c]
    meas = sorted(c for c in df.columns if ";" in c)
    df = df[meta + meas]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path
