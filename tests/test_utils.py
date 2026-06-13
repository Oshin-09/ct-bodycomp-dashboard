"""Unit tests for utils.py — column parsing, tissue resolution, patient-id, slab pivot."""
import pandas as pd
import pytest

from utils import (
    parse_column_name,
    bare_tissue,
    classify_tissue,
    classify_vertebrae,
    build_exact_lookup,
    resolve_columns,
    resolve_patient_id,
    normalise_slab_csv,
)


# ── parse_column_name ────────────────────────────────────────────────────────

def test_parse_three_part():
    assert parse_column_name("FULL_SCAN;ALLSKM;HU_mean") == ("FULL_SCAN", "ALLSKM", "HU_mean")


def test_parse_hu_range_strips_to_tissue():
    slab, tissue, metric = parse_column_name("L3mid;ALLSKM[-29,150];HU_mean")
    assert (slab, tissue, metric) == ("L3mid", "ALLSKM", "HU_mean")


def test_parse_union_kept_whole():
    slab, tissue, metric = parse_column_name("FULL_SCAN;VAT[-150,-50]-U-SAT[-190,-30];volume_cm3")
    assert slab == "FULL_SCAN"
    assert tissue == "VAT[-150,-50]-U-SAT[-190,-30]"
    assert metric == "volume_cm3"


def test_parse_two_and_one_part():
    assert parse_column_name("height_mm;FULL_SCAN") == ("height_mm", None, "FULL_SCAN")
    assert parse_column_name("PatientID") == (None, None, "PatientID")


# ── bare_tissue ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ("ALLSKM[-29,150]", "ALLSKM"),
    ("VAT[-150,-50]-U-SAT[-190,-30]", "VAT-U-SAT"),
    ("VAT", "VAT"),
])
def test_bare_tissue(raw, expected):
    assert bare_tissue(raw) == expected


# ── classification ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("tissue,group", [
    ("ALLSKM", "Muscle Group"),
    ("VAT", "Adipose Tissue"),
    ("LIV", "Organ Metrics"),
    ("TRBCLR", "Bones"),
    ("ZZZ_unknown", "Other"),
])
def test_classify_tissue(tissue, group):
    assert classify_tissue(tissue) == group


@pytest.mark.parametrize("slab,region", [
    ("L3mid", "Lumbar"),
    ("T5start-T5end", "Thoracic"),
    ("C1start-C1end", "Cervical"),
    ("FULL_SCAN", "Other"),
])
def test_classify_vertebrae(slab, region):
    assert classify_vertebrae(slab) == region


# ── exact resolution (regression test for the VAT/SAT union-leak bug) ─────────

COLS = [
    "FULL_SCAN;VAT;volume_cm3",
    "FULL_SCAN;VAT[-150,-50]-U-SAT[-190,-30];volume_cm3",   # union — must NOT match "VAT"
    "FULL_SCAN;SAT;volume_cm3",
    "FULL_SCAN;ALLSKM;HU_mean",
    "FULL_SCAN;ALLSKM[-29,150];HU_mean",
    "L3mid;ALLSKM;cross_sectional_area_cm2",
    "PatientID",                                            # meta — ignored
]


def test_resolve_columns_excludes_union_leak():
    got = resolve_columns(COLS, slabs=["FULL_SCAN"], tissues=["VAT"], metrics=["volume_cm3"])
    assert got == ["FULL_SCAN;VAT;volume_cm3"]
    assert all("-U-" not in c for c in got)


def test_resolve_columns_bare_tissue_groups_hu_range_variants():
    # "ALLSKM" should match both the plain and the HU-windowed variant (same dropdown value)
    got = resolve_columns(COLS, slabs=["FULL_SCAN"], tissues=["ALLSKM"], metrics=["HU_mean"])
    assert set(got) == {"FULL_SCAN;ALLSKM;HU_mean", "FULL_SCAN;ALLSKM[-29,150];HU_mean"}


def test_build_exact_lookup_resolves_standalone_not_union():
    lut = build_exact_lookup(COLS)
    assert lut[("FULL_SCAN", "VAT", "volume_cm3")] == "FULL_SCAN;VAT;volume_cm3"
    assert lut[("FULL_SCAN", "SAT", "volume_cm3")] == "FULL_SCAN;SAT;volume_cm3"
    # VAT and SAT must resolve to DIFFERENT columns (the original bug returned the same union col)
    assert lut[("FULL_SCAN", "VAT", "volume_cm3")] != lut[("FULL_SCAN", "SAT", "volume_cm3")]


# ── patient id resolution ────────────────────────────────────────────────────

def test_resolve_patient_id_prefers_patientid():
    df = pd.DataFrame({"PatientID": ["a", "b"], "scan_folder": ["s1", "s2"]})
    out = resolve_patient_id(df.copy())
    assert list(out["PatientID"]) == ["a", "b"]


def test_resolve_patient_id_falls_back_to_scan_folder():
    df = pd.DataFrame({"scan_folder": ["s1", "s2"]})
    out = resolve_patient_id(df.copy())
    assert list(out["PatientID"]) == ["s1", "s2"]


def test_resolve_patient_id_generates_when_absent():
    df = pd.DataFrame({"some_measure": [1, 2, 3]})
    out = resolve_patient_id(df.copy())
    assert list(out["PatientID"]) == ["scan_0000", "scan_0001", "scan_0002"]


# ── slab CSV long→wide ───────────────────────────────────────────────────────

def test_normalise_slab_csv_pivots_to_wide():
    long_df = pd.DataFrame({
        "defined_slab": ["FULL_SCAN", "L3mid"],
        "scan_folder":  ["s1", "s1"],
        "PatientID":    ["p1", "p1"],
        "ALLSKM;HU_mean": [50.0, 55.0],
    })
    wide = normalise_slab_csv(long_df)
    assert len(wide) == 1
    assert wide.iloc[0]["FULL_SCAN;ALLSKM;HU_mean"] == 50.0
    assert wide.iloc[0]["L3mid;ALLSKM;HU_mean"] == 55.0
