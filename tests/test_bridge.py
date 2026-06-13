"""Unit tests for pipeline/dafs_bridge.py — synthetic CT with known geometry."""
import numpy as np
import pytest

from dafs_bridge import scan_to_dafs_row, structure_metrics, build_slabs


@pytest.fixture
def synthetic_scan():
    # (X=10, Y=10, Z=20); spacing 1x1x2 mm -> voxel=2 mm3, pixel=1 mm2
    X, Y, Z = 10, 10, 20
    spacing = (1.0, 1.0, 2.0)
    ct = np.full((X, Y, Z), -1000.0)
    muscle = np.zeros((X, Y, Z), bool); muscle[0:4, 0:4, 5:15] = True   # 160 vox @ 50 HU
    ct[muscle] = 50.0
    sat = np.zeros((X, Y, Z), bool); sat[6:10, 6:10, :] = True          # 320 vox @ -100 HU
    ct[sat] = -100.0
    vL3 = np.zeros((X, Y, Z), bool); vL3[4:6, 4:6, 8:12] = True         # z 8..11
    vL1 = np.zeros((X, Y, Z), bool); vL1[4:6, 4:6, 14:18] = True        # z 14..17
    masks = {"skeletal_muscle": muscle, "subcutaneous_fat": sat,
             "vertebrae_L3": vL3, "vertebrae_L1": vL1}
    return ct, masks, spacing


def test_full_scan_muscle_metrics(synthetic_scan):
    ct, masks, spacing = synthetic_scan
    s = structure_metrics(ct, masks["skeletal_muscle"], spacing)   # FULL_SCAN
    assert s["volume_voxels"] == 160
    assert s["volume_cm3"] == pytest.approx(0.32)
    assert s["cross_sectional_area_pixels"] == pytest.approx(8.0)  # 160 / 20 slices
    assert s["HU_mean"] == pytest.approx(50.0)
    assert s["HU_std"] == pytest.approx(0.0)


def test_vertebra_slabs_detected(synthetic_scan):
    ct, masks, spacing = synthetic_scan
    slabs = build_slabs(masks, ct.shape[2])
    assert slabs["FULL_SCAN"] is None
    assert slabs["L3start-L3end"] == (8, 11)
    assert slabs["L3mid"] == (9, 9)


def test_row_columns_and_distinct_tissues(synthetic_scan):
    ct, masks, spacing = synthetic_scan
    row = scan_to_dafs_row(ct, masks, spacing, scan_folder="t1",
                           patient_id="t1", agatston={"CAAC": 123.4})
    # produces DAFS-style columns
    assert row["FULL_SCAN;ALLSKM;volume_voxels"] == 160
    assert row["FULL_SCAN;SAT;volume_voxels"] == 320
    assert row["L3mid;ALLSKM;volume_voxels"] == 16
    assert row["FULL_SCAN;CAAC;agatston"] == pytest.approx(123.4)
    # VAT absent (no torso_fat mask supplied)
    assert not any(c.startswith("FULL_SCAN;VAT;") for c in row)
    # meta
    assert row["verts_in_scan"] == 2
    assert row["most_superior_vert_in_scan"] == "L1"
    assert row["most_inferior_vert_in_scan"] == "L3"


def test_empty_mask_returns_none(synthetic_scan):
    ct, _, spacing = synthetic_scan
    empty = np.zeros_like(ct, dtype=bool)
    assert structure_metrics(ct, empty, spacing) is None
