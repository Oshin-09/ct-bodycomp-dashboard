"""
utils.py — Shared parsing and classification utilities for the CT Scan Dashboard.

Imported by ct_scan_dashboard.py and ML.py.
"""
from __future__ import annotations

import re
import pandas as pd


# ── Tissue taxonomy ────────────────────────────────────────────────────────────

def _lr(base):
    """Return left/right variants of a tissue name."""
    return [f"L{base}", f"R{base}"]


TISSUE_DEFINITIONS = {
    "Muscle Group": {
        "Major Muscles": ["ALLSKM", "SKM", "ALLSKM_NOARMS"]
                         + _lr("PECMJR") + _lr("PECMNR"),
        "Head Muscles":  _lr("TEMPORALIS") + _lr("MASSETER"),
        "Arm Muscles":   _lr("ASKM") + _lr("ASKM"),
        "Leg Muscles":   _lr("UPLGSKM") + _lr("LWLGSKM") + _lr("ILIOPSOAS"),
    },
    "Adipose Tissue": ["VAT", "EpAT", "PaAT", "ThAT", "SAT", "LASAT", "RASAT"],
    "IMAT": {
        "All IMAT":         ["ALLIMAT", "ALLIMAT_NOARMS", "IMAT"],
        "Upper/Lower IMAT": (_lr("UPLGIMAT") + _lr("LWLGIMAT")
                             + _lr("UPLGMAT") + _lr("LWLGMAT")),
        "Arm IMAT":         _lr("AIMAT"),
    },
    "Organ Metrics": {
        "Liver/Kidney":         ["LIV", "SPL", "LKID", "RKID"],
        "Heart/Pancreas/Brain": ["HRT", "PANC", "BRAIN"],
        "Other Organs":         ["GB", "BLADDER", "PROSTATE", "Prostate",
                                 "AO", "LLUNG", "RLUNG", "TRACH"],
    },
    "Fluid Build-up":  ["ASCITES", "LUNG_EFFUSION", "LUNGEFFUSION"],
    "Cardiovascular":  ["AOC", "CAAC", "AOC-U-CAAC"],
    "Bones": {
        "Full Bone":       ["ALLBONE", "ALLBONE_NOARMS", "Bone"],
        "Femur":           _lr("FMRHEAD") + _lr("FMRNECK") + _lr("FMRSHAFT"),
        "Hip Bones":       _lr("HPBONE"),
        "Arm Bones":       _lr("ABONE"),
        "Trabecular Bone": ["TRBCLR"],
    },
}

TISSUE_COLOR_MAP = {
    "Muscle Group":    "#1565C0",
    "Adipose Tissue":  "#2E7D32",
    "IMAT":            "#C62828",
    "Organ Metrics":   "#6A1B9A",
    "Fluid Build-up":  "#E65100",
    "Cardiovascular":  "#4E342E",
    "Bones":           "#546E7A",
    "Other":           "#212121",
}


def _flatten(d, top=None):
    """Recursively flatten TISSUE_DEFINITIONS → {tissue_key: top_level_group}.

    The stored value is always the OUTERMOST group key (e.g. "Muscle Group"),
    never a nested sub-group (e.g. "Major Muscles"), so it matches
    TISSUE_COLOR_MAP and the dropdown's top-level group headers. (A previous
    version stored the sub-group, which silently dropped muscle/organ/bone
    tissues from the dropdown and broke their colours.)
    """
    out = {}
    for group, val in d.items():
        top_group = top if top is not None else group
        if isinstance(val, dict):
            out.update(_flatten(val, top=top_group))
        else:
            for t in val:
                out[t] = top_group
    return out


TISSUE_MAP: dict[str, str] = _flatten(TISSUE_DEFINITIONS)

_SORTED_TISSUE_ITEMS: list[tuple[str, str]] = sorted(
    TISSUE_MAP.items(), key=lambda kv: len(kv[0]), reverse=True
)


def classify_tissue(tissue_name: str) -> str:
    """Return the top-level tissue group for a tissue string."""
    for key, group in _SORTED_TISSUE_ITEMS:
        if key in tissue_name:
            return group
    return "Other"


# ── Column parsing ─────────────────────────────────────────────────────────────

_UNION_PAT  = re.compile(r"[\w]+\[-?\d+,-?\d+\]-U-[\w]+\[-?\d+,-?\d+\]")
_SINGLE_PAT = re.compile(r"([\w]+)\[-?\d+,-?\d+\]")


def parse_column_name(col_name: str) -> tuple[str | None, str | None, str | None]:
    """
    Split a CT scan column name into (slab, tissue, metric).
    """
    parts = col_name.split(";")

    if len(parts) == 1:
        return None, None, parts[0].strip()

    if len(parts) == 2:
        return parts[0].strip(), None, parts[1].strip()

    if len(parts) == 3:
        slab           = parts[0].strip()
        tissue_raw     = parts[1].strip()
        metric         = parts[2].strip()

        m = _UNION_PAT.search(tissue_raw)
        if m:
            tissue = m.group(0)
        else:
            m = _SINGLE_PAT.search(tissue_raw)
            if m:
                tissue = m.group(1)
            else:
                tissue = re.sub(r"\[.*?\]|-U-.*", "", tissue_raw).strip()

        return slab, tissue, metric

    return None, None, None


# ── Exact column resolution (replaces fragile substring matching) ────────────────

def bare_tissue(tissue: str | None) -> str | None:
    """Strip HU-range brackets from a parsed tissue so it matches dropdown values.

    'ALLSKM[-29,150]' -> 'ALLSKM';  the union 'VAT[-150,-50]-U-SAT[-190,-30]'
    -> 'VAT-U-SAT'.  Standalone tissues ('VAT', 'LIV') are returned unchanged.
    This mirrors the normalisation used when the tissue dropdown is built.
    """
    if not tissue:
        return tissue
    return re.sub(r"\[.*?\]", "", tissue).rstrip("-").strip()


def build_exact_lookup(columns) -> dict:
    """Map (slab, tissue, metric) -> exact column name via parse_column_name.

    Uses the *raw* parsed tissue (brackets / union preserved) so a standalone
    tissue like 'VAT' is never confused with the unionised
    'VAT[-150,-50]-U-SAT[-190,-30]' segment or an HU-range-restricted variant.
    First occurrence wins for duplicate keys.
    """
    lookup: dict = {}
    for col in columns:
        if str(col).count(";") != 2:
            continue
        slab, tissue, metric = parse_column_name(col)
        if slab is None or tissue is None or metric is None:
            continue
        lookup.setdefault((slab, tissue, metric), col)
    return lookup


def resolve_columns(columns, slabs=None, tissues=None, metrics=None) -> list:
    """Return measurement columns matching the given selections.

    Tissues match on the *bare* name (HU-range brackets stripped) — what the
    tissue dropdown emits — so 'VAT' matches 'FULL_SCAN;VAT;...' but NOT the
    unionised 'VAT[..]-U-SAT[..]' segment, and 'AO' (aorta) no longer leaks into
    'AOC' (aortic calcification).  Replaces .str.contains substring matching.
    """
    slabs   = set(slabs)   if slabs   else None
    tissues = set(tissues) if tissues else None
    metrics = set(metrics) if metrics else None
    out = []
    for col in columns:
        if str(col).count(";") != 2:
            continue
        slab, tissue, metric = parse_column_name(col)
        if slab is None or tissue is None or metric is None:
            continue
        if slabs   is not None and slab not in slabs:
            continue
        if tissues is not None and bare_tissue(tissue) not in tissues:
            continue
        if metrics is not None and metric not in metrics:
            continue
        out.append(col)
    return out


# ── Vertebrae classification ───────────────────────────────────────────────────

def classify_vertebrae(slab: str) -> str:
    """Classify a slab string into Cervical / Thoracic / Lumbar / Sacral / Other."""
    if any(v in slab for v in ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]):
        return "Cervical"
    if any(v in slab for v in ["T1", "T2", "T3", "T4", "T5", "T6",
                                "T7", "T8", "T9", "T10", "T11", "T12"]):
        return "Thoracic"
    if any(v in slab for v in ["L1", "L2", "L3", "L4", "L5"]):
        return "Lumbar"
    if "SACRUM" in slab or "LSTV" in slab:
        return "Sacral"
    return "Other"


# ── Patient ID resolution ──────────────────────────────────────────────────────

_PATIENT_ID_CANDIDATES = [
    "PatientID",
    "MRN",
    "ClinicalTrialSubjectID",
    "AccessionNumber",
    "scan_folder",
]


def _strip_common_prefix(series: pd.Series) -> pd.Series:
    """Remove the longest common prefix shared by all non-null string values.

    Trims back to the last word-boundary character (underscore, hyphen, space)
    so that the remainder still reads as a meaningful token.
    """
    vals = series.dropna().astype(str).tolist()
    if len(vals) < 2:
        return series
    prefix = vals[0]
    for v in vals[1:]:
        while not v.startswith(prefix):
            prefix = prefix[:-1]
            if not prefix:
                return series
    if len(prefix) < 4:
        return series
    # Trim prefix back to the second-to-last word boundary so the remainder
    # still starts with a meaningful token (e.g. keeps "scan-21" not just "21")
    core = prefix.rstrip("_- ")  # remove trailing separators
    idx = max(core.rfind("_"), core.rfind("-"), core.rfind(" "))
    if idx > 3:
        prefix = core[: idx + 1]  # strip up to and including that separator
    return series.str.removeprefix(prefix)


def resolve_patient_id(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee df has a 'PatientID' column by walking a priority list.

    Also stores a short display label in 'PatientID_short' by stripping
    the longest common prefix (e.g. 'PlasmocytomaWholeBodyCT_scan-21'
    becomes 'scan-21').
    """
    for col in _PATIENT_ID_CANDIDATES:
        if col not in df.columns:
            continue
        non_null = df[col].notna().sum()
        if non_null == 0:
            continue
        if df[col].nunique() >= 1:
            df["PatientID"] = df[col].astype(str)
            df["PatientID_short"] = _strip_common_prefix(df["PatientID"])
            return df

    df["PatientID"] = [f"scan_{i:04d}" for i in range(len(df))]
    df["PatientID_short"] = df["PatientID"]
    return df


# ── Slab CSV normalisation ─────────────────────────────────────────────────────

def normalise_slab_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the by-slab CSV from long to wide format."""
    if "defined_slab" not in df.columns:
        return df

    if "scan_folder" not in df.columns:
        return df

    meta_cols   = [c for c in df.columns if ";" not in c and c != "defined_slab"]
    tissue_cols = [c for c in df.columns if ";" in c]

    result_rows: dict[str, dict] = {}

    for scan_folder, grp in df.groupby("scan_folder", sort=False):
        scan_folder = str(scan_folder)
        row_dict: dict = {}

        for col in meta_cols:
            row_dict[col] = grp[col].iloc[0]

        for _, slab_row in grp.iterrows():
            slab_name = str(slab_row["defined_slab"])
            for tissue_col in tissue_cols:
                new_col = f"{slab_name};{tissue_col}"
                row_dict[new_col] = slab_row[tissue_col]

        result_rows[scan_folder] = row_dict

    result_df = pd.DataFrame.from_dict(result_rows, orient="index").reset_index(drop=True)
    return result_df


# ── Column index builder ───────────────────────────────────────────────────────

SLAB_GROUP_ORDER = [
    ("Whole-body", ["FULL_SCAN", "Scanstart-Scanend"]),
    ("Multi-level", ["T1start-L5end", "L4start-Scanend", "L1mid-L5mid"]),
    ("Lumbar", ["L3mid", "L3mid-avg[2]", "L5mid", "L4mid", "L3start-L3end",
                "L4start-L4end", "L5start-L5end"]),
    ("Thoracic", ["T1start-T1end", "T2start-T2end", "T3start-T3end",
                  "T4start-T4end", "T5start-T5end", "T6start-T6end",
                  "T7start-T7end", "T8start-T8end", "T9start-T9end",
                  "T10start-T10end", "T11start-T11end", "T12start-T12end"]),
    ("Cervical", ["C1start-C1end", "C2start-C2end", "C3start-C3end",
                  "C4start-C4end", "C5start-C5end", "C6start-C6end",
                  "C7start-C7end"]),
    ("Other", []),
]

METRIC_LABELS = {
    "HU_mean":                    "HU Mean",
    "HU_median":                  "HU Median",
    "HU_std":                     "HU Std Dev",
    "HU_min":                     "HU Min",
    "HU_max":                     "HU Max",
    "volume_cm3":                 "Volume (cm³)",
    "volume_voxels":              "Volume (voxels)",
    "cross_sectional_area_cm2":   "Cross-sectional Area (cm²)",
    "cross_sectional_area_pixels": "Cross-sectional Area (px)",
    "agatston":                   "Agatston Score",
    "height_mm":                  "Height (mm)",
    "num_slices":                 "Num Slices",
    "img_size_WxLxH":             "Image Size",
}


def build_column_index(df: pd.DataFrame) -> pd.DataFrame:
    """Parse every measurement column and return a lookup DataFrame."""
    rows = []
    for col in df.columns:
        if ";" not in col:
            continue
        slab, tissue, metric = parse_column_name(col)
        if metric is None:
            continue
        null_pct     = round(df[col].isna().mean() * 100, 1)
        tissue_group = classify_tissue(tissue) if tissue else "—"
        rows.append(dict(col_name=col, slab=slab, tissue=tissue,
                         metric=metric, null_pct=null_pct,
                         tissue_group=tissue_group))
    return pd.DataFrame(rows)


def slab_dropdown_options(available_slabs: set[str]) -> list[dict]:
    """Return grouped option list for a Dash dcc.Dropdown showing slabs."""
    placed  = set()
    options = []
    for group_label, members in SLAB_GROUP_ORDER:
        group_opts = []
        for s in members:
            if s in available_slabs:
                group_opts.append({"label": s, "value": s})
                placed.add(s)
        if group_label == "Other":
            for s in sorted(available_slabs - placed):
                group_opts.append({"label": s, "value": s})
        if group_opts:
            options.append({"label": f"── {group_label} ──",
                            "value": f"__header_{group_label}__",
                            "disabled": True})
            options.extend(group_opts)
    return options


def tissue_dropdown_options(available_tissues: set[str],
                            index_df: pd.DataFrame | None = None) -> list[dict]:
    """Return grouped option list for a Dash dcc.Dropdown showing tissues."""
    group_to_tissues: dict[str, list[str]] = {}
    for t in sorted(available_tissues):
        grp = classify_tissue(t)
        group_to_tissues.setdefault(grp, []).append(t)

    options = []
    for grp in ["Muscle Group", "Adipose Tissue", "IMAT",
                "Organ Metrics", "Cardiovascular", "Bones",
                "Fluid Build-up", "Other"]:
        members = group_to_tissues.get(grp, [])
        if not members:
            continue
        options.append({"label": f"── {grp} ──",
                        "value": f"__header_{grp}__",
                        "disabled": True})
        for t in members:
            label = t
            if index_df is not None and not index_df.empty:
                avg_null = index_df[index_df["tissue"] == t]["null_pct"].mean()
                if not pd.isna(avg_null):
                    label = f"{t}  ({avg_null:.0f}% null)"
            options.append({"label": label, "value": t})
    return options


def metric_dropdown_options(available_metrics: set[str]) -> list[dict]:
    """Return labelled options for the metric dropdown."""
    return [
        {"label": METRIC_LABELS.get(m, m), "value": m}
        for m in sorted(available_metrics)
    ]


def resolve_feature_columns(
    index_df: pd.DataFrame,
    selected_slabs:   list[str] | None,
    selected_tissues: list[str] | None,
    selected_metrics: list[str] | None,
) -> tuple[list[str], float]:
    """Return (matching_column_names, avg_null_pct) for given selections."""
    mask = pd.Series([True] * len(index_df), index=index_df.index)

    if selected_slabs:
        mask &= index_df["slab"].isin(selected_slabs)
    if selected_tissues:
        mask &= index_df["tissue"].isin(selected_tissues)
    if selected_metrics:
        mask &= index_df["metric"].isin(selected_metrics)

    matched  = index_df[mask]
    cols     = matched["col_name"].tolist()
    avg_null = matched["null_pct"].mean() if len(matched) else 0.0
    return cols, round(float(avg_null), 1)