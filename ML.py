"""
ML.py — Supervised learning tab for the CT Scan Dashboard.
"""
from __future__ import annotations

import os
import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html, ctx
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, f1_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR

# Advanced Imputation
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer

from utils import (
    build_column_index,
    classify_tissue,
    metric_dropdown_options,
    resolve_feature_columns,
    slab_dropdown_options,
    tissue_dropdown_options,
    METRIC_LABELS,
    TISSUE_COLOR_MAP,
)

# ── Constants ──────────────────────────────────────────────────────────────────

MODEL_OPTIONS = [
    {"label": "Random Forest",           "value": "rf"},
    {"label": "Gradient Boosting",       "value": "gb"},
    {"label": "Logistic / Linear Reg.",  "value": "lr"},
    {"label": "SVM",                     "value": "svm"},
    {"label": "K-Nearest Neighbors",     "value": "knn"},
]

IMPUTATION_OPTIONS = [
    {"label": "Iterative Imputation (MICE) ⭐ Clinical Standard", "value": "mice"},
    {"label": "K-Nearest Neighbors (KNN)",                        "value": "knn"},
    {"label": "Median  (Fast baseline)",                          "value": "median"},
    {"label": "Mean",                                             "value": "mean"},
    {"label": "Zero fill  ⚠ 0 HU = water in CT",                 "value": "zero"},
    {"label": "Drop rows with any missing value",                 "value": "drop"},
]

TARGET_META_COLS = [
    "PatientSex", "PatientAge", "PatientPosition",
    "Manufacturer", "ManufacturerModelName", "KVP",
    "most_superior_vert_in_scan", "most_inferior_vert_in_scan",
]

QUICK_STARTS = [
    {
        "label": "Body Comp (FULL_SCAN)",
        "slabs":   ["FULL_SCAN"],
        "tissues": ["ALLSKM", "SAT", "VAT", "IMAT"],
        "metrics": ["volume_cm3", "HU_mean"],
    },
    {
        "label": "L3 Muscle Index",
        "slabs":   ["L3mid"],
        "tissues": ["ALLSKM", "SAT", "VAT"],
        "metrics": ["cross_sectional_area_cm2", "HU_mean"],
    },
    {
        "label": "Bone Density",
        "slabs":   ["FULL_SCAN", "T1start-L5end"],
        "tissues": ["TRBCLR", "Bone"],
        "metrics": ["HU_mean", "volume_cm3"],
    },
    {
        "label": "Organ HU",
        "slabs":   ["FULL_SCAN"],
        "tissues": ["LIV", "SPL", "PANC", "LKID", "RKID"],
        "metrics": ["HU_mean", "HU_median"],
    },
]

# ── Shared style helpers ───────────────────────────────────────────────────────

def _card(children, **style_overrides):
    base = {
        "background": "#ffffff",
        "border":     "1px solid #e0e0e0",
        "borderRadius": "8px",
        "padding":    "16px 20px",
        "marginBottom": "16px",
        "boxShadow":  "0 1px 3px rgba(0,0,0,.08)",
    }
    base.update(style_overrides)
    return html.Div(children, style=base)

def _section_title(text):
    return html.H4(text, style={
        "margin": "0 0 10px 0",
        "fontSize": "14px",
        "fontWeight": "600",
        "color": "#1565C0",
        "letterSpacing": ".3px",
        "textTransform": "uppercase",
    })

def _label(text):
    return html.Label(text, style={
        "fontWeight": "600",
        "fontSize": "13px",
        "marginBottom": "4px",
        "display": "block",
        "color": "#333",
    })

def _badge(text, color="#1565C0"):
    return html.Span(text, style={
        "background": color,
        "color": "white",
        "borderRadius": "12px",
        "padding": "2px 10px",
        "fontSize": "12px",
        "marginRight": "6px",
        "marginBottom": "4px",
        "display": "inline-block",
    })

# ── Layout ─────────────────────────────────────────────────────────────────────

ML_layout = html.Div([

    html.H3("Supervised Learning — Prediction",
            style={"textAlign": "center", "marginBottom": "4px",
                   "color": "#1a237e"}),
    html.P(
        "Pick a body region, tissue type, and measurement — "
        "the feature builder resolves them to CT columns automatically.",
        style={"textAlign": "center", "color": "#666",
               "fontSize": "13px", "marginBottom": "20px"},
    ),

    dcc.Store(id="ml-column-index-store",   storage_type="memory"),
    dcc.Store(id="ml-resolved-cols-store",  storage_type="memory"),
    dcc.Store(id="ml-model-result-store",   storage_type="memory"),

    _card([
        _section_title("Quick start presets"),
        html.Div([
            html.Button(
                q["label"],
                id={"type": "ml-quickstart-btn", "index": i},
                n_clicks=0,
                style={
                    "marginRight": "8px", "marginBottom": "4px",
                    "padding": "6px 14px",
                    "background": "#e3f2fd", "color": "#1565C0",
                    "border": "1px solid #90caf9", "borderRadius": "20px",
                    "cursor": "pointer", "fontSize": "13px",
                },
            )
            for i, q in enumerate(QUICK_STARTS)
        ]),
    ]),

    _card([
        _section_title("Feature builder  (X — predictors)"),

        html.Div([
            html.Div([
                _label("① Body region / Slab"),
                dcc.Dropdown(
                    id="ml-slab-dropdown",
                    multi=True,
                    placeholder="e.g. FULL_SCAN, L3mid…",
                    style={"fontSize": "13px"},
                ),
            ], style={"flex": "1", "marginRight": "12px"}),

            html.Div([
                _label("② Tissue type"),
                dcc.Dropdown(
                    id="ml-tissue-dropdown",
                    multi=True,
                    placeholder="e.g. ALLSKM, SAT, Bone…",
                    style={"fontSize": "13px"},
                ),
            ], style={"flex": "1", "marginRight": "12px"}),

            html.Div([
                _label("③ Measurement metric"),
                dcc.Dropdown(
                    id="ml-metric-dropdown",
                    multi=True,
                    placeholder="e.g. HU_mean, volume_cm³…",
                    style={"fontSize": "13px"},
                ),
            ], style={"flex": "1"}),

        ], style={"display": "flex", "marginBottom": "12px"}),

        html.Div(id="ml-feature-coverage",
                 style={"fontSize": "13px", "minHeight": "22px"}),
    ]),

    _card([
        _section_title("Target & model"),
        html.Div([

            html.Div([
                _label("Target column (y)"),
                dcc.Dropdown(
                    id="ml-target-dropdown",
                    placeholder="Select target variable…",
                    style={"fontSize": "13px"},
                ),
                html.Div(id="ml-target-info",
                         style={"fontSize": "12px", "color": "#888",
                                "marginTop": "4px"}),
            ], style={"flex": "1.5", "marginRight": "16px"}),

            html.Div([
                _label("Model"),
                dcc.Dropdown(
                    id="ml-model-dropdown",
                    options=MODEL_OPTIONS,
                    value="rf",
                    clearable=False,
                    style={"fontSize": "13px"},
                ),
            ], style={"flex": "1", "marginRight": "16px"}),

            html.Div([
                _label("Missing-value strategy"),
                dcc.RadioItems(
                    id="ml-imputation-radio",
                    options=IMPUTATION_OPTIONS,
                    value="mice",
                    labelStyle={
                        "display": "block",
                        "fontSize": "12px",
                        "marginBottom": "3px",
                    },
                ),
            ], style={"flex": "1.5"}),

        ], style={"display": "flex", "alignItems": "flex-start"}),
    ]),

    html.Div(id="ml-missing-info",
             style={"fontSize": "13px", "color": "#555",
                    "fontStyle": "italic", "marginBottom": "10px",
                    "paddingLeft": "4px"}),

    html.Div([
        html.Button(
            "▶  Train & Predict",
            id="ml-train-btn",
            n_clicks=0,
            style={"padding": "9px 24px", "background": "#1565C0",
                   "color": "white", "border": "none",
                   "borderRadius": "6px", "cursor": "pointer",
                   "fontSize": "14px", "fontWeight": "600"},
        ),
        html.Button(
            "🤖  Explain with AI",
            id="ml-explain-btn",
            n_clicks=0,
            style={"marginLeft": "10px", "padding": "9px 18px",
                   "background": "#e3f2fd", "border": "1px solid #90caf9",
                   "borderRadius": "6px", "cursor": "pointer",
                   "fontSize": "13px", "color": "#1565C0"},
        ),
    ], style={"marginBottom": "16px"}),

    html.Div(id="ml-results-div",
             style={"whiteSpace": "pre-line", "fontSize": "14px",
                    "color": "#333", "marginBottom": "8px",
                    "fontFamily": "monospace"}),

    html.Div(
        id="ml-ai-panel",
        children=[],
        style={"display": "none", "padding": "14px 18px",
               "background": "#e8f4fd", "borderRadius": "8px",
               "border": "1px solid #90caf9", "fontSize": "14px",
               "marginBottom": "20px"},
    ),

    dcc.Graph(id="ml-feature-importance-graph"),
    dcc.Graph(id="ml-actual-predicted-graph"),
    dcc.Graph(id="ml-correlation-graph"),

], style={"padding": "24px", "maxWidth": "1400px", "margin": "0 auto"})

# ── DAFS-specific column parsers ───────────────────────────────────────────────

_DICOM_AGE_RE = re.compile(r"^(\d+)([YMWD])$", re.IGNORECASE)

_AGE_UNIT_DAYS = {"Y": 365.25, "M": 30.44, "W": 7, "D": 1}


def _parse_dicom_age(series: pd.Series) -> pd.Series:
    """
    Convert DICOM age strings like '059Y', '06M', '002W' to age in years (float).
    Non-matching values become NaN.
    """
    def _cvt(v):
        if pd.isna(v):
            return np.nan
        m = _DICOM_AGE_RE.match(str(v).strip())
        if not m:
            # Try plain numeric fallback
            try:
                return float(v)
            except (ValueError, TypeError):
                return np.nan
        n, unit = int(m.group(1)), m.group(2).upper()
        return round(n * _AGE_UNIT_DAYS[unit] / 365.25, 2)

    return series.apply(_cvt)


_SEX_MAP = {"m": 0, "male": 0, "f": 1, "female": 1, "0": 0, "1": 1}


def _parse_sex(series: pd.Series) -> pd.Series:
    """
    Normalise PatientSex to 0 (male) / 1 (female) / NaN (unknown).
    Handles string codes ('M', 'F'), numeric (0/1), and DICOM codes.
    """
    return series.apply(
        lambda v: _SEX_MAP.get(str(v).strip().lower(), np.nan)
        if pd.notna(v) else np.nan
    )


def _preprocess_meta_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Apply DAFS-aware parsing to known meta columns in-place."""
    if "PatientAge" in df.columns:
        df["PatientAge"] = _parse_dicom_age(df["PatientAge"])
    if "PatientSex" in df.columns:
        df["PatientSex"] = _parse_sex(df["PatientSex"])
    return df


# ── Imputation helper ──────────────────────────────────────────────────────────

def _impute(X: pd.DataFrame, strategy: str) -> tuple[pd.DataFrame, str]:
    n_missing = int(X.isnull().sum().sum())
    affected  = X.columns[X.isnull().any()].tolist()

    if n_missing == 0:
        return X, "No missing values — imputation not needed."

    desc_prefix = (
        f"{n_missing} missing values across {len(affected)} column(s) "
        f"({', '.join(affected[:5])}{'…' if len(affected) > 5 else ''}). "
    )

    if strategy == "drop":
        before = len(X)
        X = X.dropna()
        return X, desc_prefix + f"Dropped {before - len(X)} rows → {len(X)} remain."

    if strategy == "zero":
        return X.fillna(0), desc_prefix + "Filled with 0. ⚠️ 0 HU = water in CT."

    if strategy == "mean":
        return X.fillna(X.mean()), desc_prefix + "Filled with column means."
        
    if strategy == "knn":
        imp = KNNImputer(n_neighbors=5)
        X_arr = imp.fit_transform(X)
        X_df = pd.DataFrame(X_arr, columns=X.columns, index=X.index)
        return X_df, desc_prefix + "Filled using KNN Imputation (k=5)."
        
    if strategy == "mice":
        imp = IterativeImputer(max_iter=10, random_state=42)
        X_arr = imp.fit_transform(X)
        X_df = pd.DataFrame(X_arr, columns=X.columns, index=X.index)
        return X_df, desc_prefix + "Filled using MICE (Iterative Imputer)."

    return X.fillna(X.median()), desc_prefix + "Filled with column medians."

# ── Model factory ──────────────────────────────────────────────────────────────

def _make_model(key: str, is_clf: bool):
    lookup = {
        "rf":  (RandomForestClassifier(n_estimators=100, random_state=42),
                RandomForestRegressor(n_estimators=100, random_state=42)),
        "gb":  (GradientBoostingClassifier(n_estimators=100, random_state=42),
                GradientBoostingRegressor(n_estimators=100, random_state=42)),
        "lr":  (LogisticRegression(max_iter=1000, random_state=42),
                LinearRegression()),
        "svm": (SVC(kernel="rbf", random_state=42, probability=True),
                SVR(kernel="rbf")),
        "knn": (KNeighborsClassifier(n_neighbors=5),
                KNeighborsRegressor(n_neighbors=5)),
    }
    clf_model, reg_model = lookup[key]
    return clf_model if is_clf else reg_model


def _importances(model, key, X_test, y_test):
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_.tolist()
    if hasattr(model, "coef_"):
        coef = model.coef_
        if coef.ndim > 1:
            coef = np.abs(coef).mean(axis=0)
        total = np.abs(coef).sum() + 1e-9
        return (np.abs(coef) / total).tolist()
    r   = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
    imp = np.clip(r.importances_mean, 0, None)
    return (imp / (imp.sum() + 1e-9)).tolist()

# ── Core training ──────────────────────────────────────────────────────────────

def _train(data, feature_cols, target_col, model_key, imputation):
    df = pd.DataFrame(data)

    # Apply DAFS-specific parsing to meta columns before anything else
    df = _preprocess_meta_columns(df)

    X = df[feature_cols].copy()

    short_names = []
    for col in feature_cols:
        parts = col.split(";")
        short_names.append(";".join(parts[1:]) if len(parts) > 1 else col)
    X.columns = short_names

    # Encode any remaining true string columns (after meta parsing, Sex/Age are numeric)
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    X = X.apply(pd.to_numeric, errors="coerce")
    X, impute_desc = _impute(X, imputation)

    # Parse target column too if it's a known meta column
    y_series = df[target_col].copy()
    if target_col == "PatientAge":
        y_series = _parse_dicom_age(y_series)
    elif target_col == "PatientSex":
        y_series = _parse_sex(y_series)

    y_raw = y_series.loc[X.index].dropna()
    X     = X.loc[y_raw.index]

    is_string = y_raw.dtype == object or y_raw.dtype.name == "category"
    # Treat as classification only when the column is non-numeric OR has very
    # few unique integer values relative to the dataset size (avoids silently
    # treating a continuous score as categorical just because it has 10 levels).
    is_clf = is_string or (
        pd.api.types.is_integer_dtype(y_raw)
        and y_raw.nunique() <= 10
        and y_raw.nunique() / max(len(y_raw), 1) < 0.2
    )
    if not is_string and y_raw.nunique() <= 10:
        print(f"[ML] Target '{target_col}' has {y_raw.nunique()} unique values — "
              f"treating as {'classification' if is_clf else 'regression'}.")

    le = LabelEncoder()
    if is_clf:
        y       = le.fit_transform(y_raw.astype(str))
        classes = le.classes_.tolist()
    else:
        y       = y_raw.values
        classes = None

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = _make_model(model_key, is_clf)
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)

    scoring = "accuracy" if is_clf else "r2"
    cv_n    = min(5, len(y))
    cv      = cross_val_score(_make_model(model_key, is_clf),
                              X_scaled, y, cv=cv_n, scoring=scoring)

    if is_clf:
        majority = pd.Series(y).value_counts(normalize=True).iloc[0]
        f1_arr   = f1_score(y_te, preds, average=None, zero_division=0)
        metrics  = {
            "type":         "classification",
            "accuracy":     round(accuracy_score(y_te, preds), 4),
            "baseline":     round(float(majority), 4),
            "cv_mean":      round(float(cv.mean()), 4),
            "cv_std":       round(float(cv.std()), 4),
            "f1_per_class": f1_arr.tolist(),
            "class_labels": [str(c) for c in (classes or range(len(f1_arr)))],
            "f1_macro":     round(f1_score(y_te, preds, average="macro",
                                           zero_division=0), 4),
        }
    else:
        metrics = {
            "type":    "regression",
            "mse":     round(mean_squared_error(y_te, preds), 4),
            "r2":      round(r2_score(y_te, preds), 4),
            "cv_mean": round(float(cv.mean()), 4),
            "cv_std":  round(float(cv.std()), 4),
        }

    model_label = {
        "rf": "Random Forest", "gb": "Gradient Boosting",
        "lr": "Logistic/Linear Regression",
        "svm": "SVM", "knn": "K-Nearest Neighbors",
    }.get(model_key, model_key)

    return {
        "model_type":    "classification" if is_clf else "regression",
        "model_name":    model_label,
        "metrics":       metrics,
        "feature_names": list(X.columns),
        "importances":   _importances(model, model_key, X_te, y_te),
        "y_test":        y_te.tolist(),
        "predictions":   preds.tolist(),
        "classes":       classes,
        "impute_desc":   impute_desc,
        "n_train":       len(X_tr),
        "n_test":        len(X_te),
        "target":        target_col,
    }


# ── Callbacks ──────────────────────────────────────────────────────────────────

def register_callback_ML(app):

    @app.callback(
        Output("ml-column-index-store", "data"),
        Input("ct-scan-data-store", "data"),
    )
    def build_index(table_id):
        if not table_id:
            return None
        from database import get_cohort_columns
        from utils import parse_column_name, classify_tissue
        cols = get_cohort_columns(table_id)
        rows = []
        for col in cols:
            if ";" not in col:
                continue
            slab, tissue, metric = parse_column_name(col)
            if metric is None:
                continue
            rows.append(dict(
                col_name=col, slab=slab, tissue=tissue,
                metric=metric, null_pct=0.0,
                tissue_group=classify_tissue(tissue) if tissue else "—",
            ))
        return rows

    @app.callback(
        [Output("ml-slab-dropdown",   "options"),
         Output("ml-tissue-dropdown", "options"),
         Output("ml-metric-dropdown", "options"),
         Output("ml-target-dropdown", "options")],
        Input("ml-column-index-store", "data"),
        State("ct-scan-data-store", "data"),
    )
    def populate_dropdowns(index_data, table_id):
        empty = [], [], [], []
        if not index_data or not table_id:
            return empty

        from database import get_cohort_columns, get_cohort_data
        idx = pd.DataFrame(index_data)

        slabs   = set(idx["slab"].dropna())
        tissues = set(idx["tissue"].dropna())
        metrics = set(idx["metric"].dropna())

        slab_opts   = slab_dropdown_options(slabs)
        tissue_opts = tissue_dropdown_options(tissues, idx)
        metric_opts = metric_dropdown_options(metrics)

        all_cols = get_cohort_columns(table_id)
        existing_meta = [c for c in TARGET_META_COLS if c in all_cols]

        # Fetch only the meta columns we need to describe them
        meta_opts = []
        if existing_meta:
            df_meta = get_cohort_data(table_id, columns=existing_meta)
            for col in existing_meta:
                if col not in df_meta.columns or df_meta[col].isna().all():
                    continue
                if col == "PatientAge":
                    parsed = _parse_dicom_age(df_meta[col]).dropna()
                    label = (f"PatientAge  (numeric yrs, n={len(parsed)})"
                             if len(parsed) else "PatientAge  (unparseable)")
                elif col == "PatientSex":
                    dist = df_meta[col].dropna().value_counts()
                    label = f"PatientSex  (M/F — {', '.join(f'{v}:{n}' for v,n in list(dist.items())[:3])})"
                else:
                    n_unique = df_meta[col].nunique()
                    dtype    = "categorical" if df_meta[col].dtype == object else "numeric"
                    label    = f"{col}  ({dtype}, {n_unique} unique)"
                meta_opts.append({"label": label, "value": col})

        measure_opts = [
            {"label": f"[measure] {c}", "value": c}
            for c in all_cols if ";" in c
        ][:200]

        target_opts = (
            [{"label": "── Patient metadata ──", "value": "__h1__", "disabled": True}]
            + meta_opts
            + [{"label": "── Measurement columns (regression) ──",
                "value": "__h2__", "disabled": True}]
            + measure_opts
        )

        return slab_opts, tissue_opts, metric_opts, target_opts

    @app.callback(
        [Output("ml-slab-dropdown",   "value"),
         Output("ml-tissue-dropdown", "value"),
         Output("ml-metric-dropdown", "value")],
        [Input({"type": "ml-quickstart-btn", "index": i}, "n_clicks")
         for i in range(len(QUICK_STARTS))],
        prevent_initial_call=True,
    )
    def apply_quickstart(*clicks):
        triggered = ctx.triggered_id
        if triggered is None:
            return None, None, None
        idx = triggered["index"]
        q   = QUICK_STARTS[idx]
        return q["slabs"], q["tissues"], q["metrics"]

    @app.callback(
        [Output("ml-resolved-cols-store", "data"),
         Output("ml-feature-coverage",    "children")],
        [Input("ml-slab-dropdown",   "value"),
         Input("ml-tissue-dropdown", "value"),
         Input("ml-metric-dropdown", "value")],
        State("ml-column-index-store", "data"),
        prevent_initial_call=True,
    )
    def resolve_features(slabs, tissues, metrics, index_data):
        if not index_data:
            return [], "Upload data first."

        idx           = pd.DataFrame(index_data)
        cols, avg_null = resolve_feature_columns(idx, slabs, tissues, metrics)

        if not cols:
            msg = html.Span(
                "⚠️ No columns match your selection — try broadening the filters.",
                style={"color": "#c62828"},
            )
            return [], msg

        null_color = (
            "#2e7d32" if avg_null < 20 else
            "#f57c00" if avg_null < 50 else
            "#c62828"
        )

        unique_tissues = idx[idx["col_name"].isin(cols)]["tissue"].dropna().unique()
        tissue_badges  = [
            _badge(t, TISSUE_COLOR_MAP.get(classify_tissue(t), "#666"))
            for t in sorted(unique_tissues)[:8]
        ]

        coverage = html.Div([
            html.Span(
                f"✓ {len(cols)} columns resolved",
                style={"fontWeight": "600", "color": "#1565C0",
                       "marginRight": "10px"},
            ),
            html.Span(
                f"avg null: {avg_null:.0f}%",
                style={"color": null_color, "fontWeight": "600",
                       "marginRight": "14px"},
            ),
            *tissue_badges,
        ], style={"display": "flex", "flexWrap": "wrap", "alignItems": "center"})

        return cols, coverage

    @app.callback(
        Output("ml-target-info", "children"),
        Input("ml-target-dropdown", "value"),
        State("ct-scan-data-store", "data"),
        prevent_initial_call=True,
    )
    def target_info(target, table_id):
        if not target or not table_id:
            return ""
        from database import get_cohort_data
        df = get_cohort_data(table_id, columns=[target])
        if target not in df.columns:
            return ""
        col = df[target].dropna()

        # DICOM age: parse before checking dtype
        if target == "PatientAge":
            col = _parse_dicom_age(col).dropna()
            if len(col):
                return (
                    f"Age (parsed from DICOM) — mean {col.mean():.1f} yrs, "
                    f"range [{col.min():.0f}, {col.max():.0f}] yrs, n={len(col)}"
                )
            return "PatientAge — no parseable values found"

        # Sex: show M/F breakdown
        if target == "PatientSex":
            raw_dist = df["PatientSex"].dropna().value_counts()
            parts = [f"{v}: {n}" for v, n in raw_dist.items()]
            parsed = _parse_sex(df["PatientSex"]).dropna()
            n_male = int((parsed == 0).sum())
            n_female = int((parsed == 1).sum())
            return (
                f"Sex (binary) — {n_male} M / {n_female} F "
                f"(raw: {', '.join(parts[:4])})"
            )

        col_numeric = pd.to_numeric(col, errors="coerce")
        if col_numeric.notna().sum() / max(len(col_numeric), 1) > 0.8:
            col_numeric = col_numeric.dropna()
            return (
                f"Numeric — mean {col_numeric.mean():.2f}, "
                f"range [{col_numeric.min():.2f}, {col_numeric.max():.2f}], "
                f"n={len(col_numeric)}"
            )

        dist  = col.value_counts()
        parts = [f"{v}: {n}" for v, n in dist.items()]
        return f"Categorical ({col.nunique()} classes) — {', '.join(parts[:5])}"

    @app.callback(
        Output("ml-missing-info", "children"),
        [Input("ml-resolved-cols-store", "data"),
         Input("ml-imputation-radio",    "value")],
        State("ct-scan-data-store", "data"),
        prevent_initial_call=True,
    )
    def missing_info(feature_cols, strategy, table_id):
        if not table_id or not feature_cols:
            return ""
        from database import get_cohort_data
        df      = get_cohort_data(table_id, columns=feature_cols)
        X       = df.apply(pd.to_numeric, errors="coerce")
        missing = int(X.isnull().sum().sum())
        if missing == 0:
            return "✅ No missing values in selected features."
        pct     = missing / (len(X) * max(len(feature_cols), 1)) * 100
        rows_affected = int(X.isnull().any(axis=1).sum())
        strategy_hint = {
            "mice":   "→ will perform iterative statistical predictions",
            "knn":    "→ will find 5 nearest patients to infer values",
            "median": "→ will fill with column medians",
            "mean":   "→ will fill with column means",
            "zero":   "→ will fill with 0  ⚠️ (0 HU = water)",
            "drop":   f"→ will drop {rows_affected} rows",
        }.get(strategy, "")
        return (
            f"⚠️  {missing} missing values ({pct:.1f}%) across "
            f"{len(feature_cols)} feature columns, {rows_affected} rows affected. "
            f"{strategy_hint}"
        )

    @app.callback(
        [Output("ml-model-result-store", "data"),
         Output("ml-results-div",        "children")],
        Input("ml-train-btn", "n_clicks"),
        [State("ct-scan-data-store",     "data"),
         State("ml-resolved-cols-store", "data"),
         State("ml-target-dropdown",     "value"),
         State("ml-model-dropdown",      "value"),
         State("ml-imputation-radio",    "value")],
        prevent_initial_call=True,
    )
    def train(n_clicks, table_id, feature_cols, target, model_key, imputation):
        if not table_id:
            return None, "Upload data first."
        if not feature_cols:
            return None, "⚠️  No features resolved — choose a slab, tissue, and metric above."
        if not target:
            return None, "⚠️  Select a target variable."
        if target in feature_cols:
            return None, "⚠️  Target column cannot also be a feature."

        from database import get_cohort_data
        df = get_cohort_data(table_id, columns=feature_cols + [target])
        valid_cols = [c for c in feature_cols if c in df.columns]
        
        if not valid_cols:
            return None, "⚠️  Resolved columns are not in the dataset."

        try:
            result = _train(df, valid_cols, target, model_key, imputation)
            m      = result["metrics"]

            if m["type"] == "classification":
                beat     = m["accuracy"] - m["baseline"]
                beat_str = f"+{beat*100:.1f}%" if beat >= 0 else f"{beat*100:.1f}%"
                f1_line  = "  ".join(
                    f"{lbl}: {v:.2f}"
                    for lbl, v in zip(m["class_labels"], m["f1_per_class"])
                )
                summary = (
                    f"Model        : {result['model_name']}  (Classifier)\n"
                    f"Target       : {result['target']}\n"
                    f"Features     : {result['n_train'] + result['n_test']} rows  "
                    f"→  {result['n_train']} train / {result['n_test']} test\n"
                    f"\n"
                    f"Accuracy     : {m['accuracy']*100:.1f}%\n"
                    f"Baseline     : {m['baseline']*100:.1f}%  "
                    f"(always-predict majority class)\n"
                    f"vs Baseline  : {beat_str}\n"
                    f"\n"
                    f"CV Accuracy  : {m['cv_mean']*100:.1f}% ± {m['cv_std']*100:.1f}%"
                    f"  (5-fold)\n"
                    f"F1 macro     : {m['f1_macro']:.3f}\n"
                    f"F1 per class : {f1_line}\n"
                    f"\n"
                    f"Imputation   : {result['impute_desc']}"
                )
            else:
                summary = (
                    f"Model        : {result['model_name']}  (Regressor)\n"
                    f"Target       : {result['target']}\n"
                    f"Features     : {result['n_train'] + result['n_test']} rows  "
                    f"→  {result['n_train']} train / {result['n_test']} test\n"
                    f"\n"
                    f"R² score     : {m['r2']:.3f}\n"
                    f"MSE          : {m['mse']:.3f}\n"
                    f"CV R²        : {m['cv_mean']:.3f} ± {m['cv_std']:.3f}"
                    f"  (5-fold)\n"
                    f"\n"
                    f"Imputation   : {result['impute_desc']}"
                )
            return result, summary

        except Exception as exc:
            return None, f"Error: {exc}"

    @app.callback(
        Output("ml-feature-importance-graph", "figure"),
        Input("ml-model-result-store", "data"),
    )
    def feature_importance_chart(result):
        if not result:
            return go.Figure(layout={"title": "Train a model to see feature importance."})

        imp_df = pd.DataFrame({
            "Feature":    result["feature_names"],
            "Importance": result["importances"],
        }).sort_values("Importance", ascending=False).head(30)

        imp_df["tissue"] = imp_df["Feature"].apply(
            lambda f: f.split(";")[0] if ";" in f else f
        )
        imp_df["group"] = imp_df["tissue"].apply(classify_tissue)
        imp_df["color"] = imp_df["group"].map(TISSUE_COLOR_MAP).fillna("#666")

        method = (
            "built-in tree importance"
            if result["model_name"] in ("Random Forest", "Gradient Boosting")
            else "permutation importance / |coef|"
        )

        fig = px.bar(
            imp_df, x="Feature", y="Importance",
            color="group",
            color_discrete_map=TISSUE_COLOR_MAP,
            title=(f"Top Feature Importances — {result['model_name']}"
                   f" ({result['model_type']}, {method})"),
            labels={"group": "Tissue group"},
        )
        fig.update_layout(
            xaxis_tickangle=-40,
            height=460,
            legend_title_text="Tissue group",
            margin=dict(b=120),
        )
        return fig

    @app.callback(
        Output("ml-actual-predicted-graph", "figure"),
        Input("ml-model-result-store", "data"),
    )
    def actual_vs_predicted(result):
        if not result:
            return go.Figure(layout={"title": "Train a model to see predictions."})

        y_te  = result["y_test"]
        preds = result["predictions"]
        df_p  = pd.DataFrame({"Actual": y_te, "Predicted": preds})

        if result["model_type"] == "regression":
            fig = px.scatter(
                df_p, x="Actual", y="Predicted",
                title=f"Actual vs. Predicted — {result['model_name']}",
                opacity=0.75,
            )
            lo = min(min(y_te), min(preds))
            hi = max(max(y_te), max(preds))
            fig.add_shape(
                type="line", x0=lo, y0=lo, x1=hi, y1=hi,
                line=dict(color="red", dash="dash"),
            )
            if len(y_te) >= 2:
                coef = np.polyfit(y_te, preds, 1)
                x_t  = [lo, hi]
                y_t  = [coef[0]*lo + coef[1], coef[0]*hi + coef[1]]
                fig.add_scatter(x=x_t, y=y_t, mode="lines",
                                line=dict(color="royalblue", dash="dot", width=2),
                                name="Trend")
        else:
            conf = pd.crosstab(
                pd.Series(y_te,   name="Actual"),
                pd.Series(preds,  name="Predicted"),
            )
            fig = px.imshow(
                conf, text_auto=True,
                color_continuous_scale="Blues",
                title=f"Confusion Matrix — {result['model_name']}",
            )

        fig.update_layout(height=460)
        return fig

    @app.callback(
        Output("ml-correlation-graph", "figure"),
        Input("ml-train-btn", "n_clicks"),
        [State("ct-scan-data-store",     "data"),
         State("ml-resolved-cols-store", "data")],
        prevent_initial_call=True,
    )
    def correlation_matrix(n_clicks, table_id, feature_cols):
        if not table_id or not feature_cols:
            return go.Figure(layout={"title": "Train to see feature correlations."})
        try:
            from database import get_cohort_data
            df      = get_cohort_data(table_id, columns=feature_cols)
            valid   = [c for c in feature_cols if c in df.columns]
            numeric = df[valid].apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
            if numeric.shape[1] < 2:
                return go.Figure(layout={"title": "Need at least 2 numeric features."})

            short = [";".join(c.split(";")[1:]) if ";" in c else c
                     for c in numeric.columns]
            numeric.columns = short

            corr = numeric.corr()
            fig  = go.Figure(go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.columns,
                colorscale="RdBu", zmid=0, showscale=True,
                text=corr.round(2).values.astype(str),
                hovertemplate="X: %{x}<br>Y: %{y}<br>r = %{z:.3f}<extra></extra>",
            ))
            fig.update_layout(
                title="Feature Correlation Matrix",
                height=max(400, 60 * len(corr)),
                xaxis_tickangle=-40,
                margin=dict(b=120, l=120),
            )
            return fig
        except Exception as exc:
            return go.Figure(layout={"title": f"Error: {exc}"})

    @app.callback(
        [Output("ml-ai-panel", "children"),
         Output("ml-ai-panel", "style")],
        Input("ml-explain-btn", "n_clicks"),
        [State("ml-model-result-store", "data"),
         State("ml-target-dropdown",    "value")],
        prevent_initial_call=True,
    )
    def ai_explain(n_clicks, result, target):
        visible = {
            "display": "block", "padding": "14px 18px",
            "background": "#e8f4fd", "borderRadius": "8px",
            "border": "1px solid #90caf9", "fontSize": "14px",
            "marginBottom": "20px",
        }
        hidden = {"display": "none"}

        if not result:
            return "⚠️ Train a model first, then click Explain.", visible

        m         = result["metrics"]
        top_feats = sorted(
            zip(result["feature_names"], result["importances"]),
            key=lambda x: x[1], reverse=True,
        )[:5]
        top_str   = ", ".join(f"{f} ({v:.2f})" for f, v in top_feats)
        metrics_str = (
            f"Accuracy {m['accuracy']*100:.1f}%, CV {m['cv_mean']*100:.1f}±{m['cv_std']*100:.1f}%"
            if m["type"] == "classification"
            else f"R²={m['r2']:.3f}, MSE={m['mse']:.3f}, CV R²={m['cv_mean']:.3f}"
        )

        n_total = result["n_train"] + result["n_test"]
        question = (
            f"I trained a {result['model_name']} {m['type']} model on whole-body CT scan "
            f"body-composition data to predict '{target}'. "
            f"Training: {result['n_train']} samples, test: {result['n_test']} samples "
            f"({n_total} total). "
            f"Results: {metrics_str}. "
            f"Top 5 features by importance: {top_str}. "
            f"Missing value handling: {result['impute_desc']}. "
            "Please briefly explain: (1) what these metrics mean clinically, "
            f"(2) whether this is good performance for medical imaging data with {n_total} patients, "
            "(3) what the top features suggest about body composition, "
            "(4) any caveats specific to this dataset size."
        )

        import requests as _req
        llm_url = os.getenv("LLM_API_URL", "http://127.0.0.1:8000/ask/")
        try:
            resp = _req.post(llm_url, json={"question": question}, timeout=120)
            if resp.status_code == 200:
                answer = resp.json().get("answer", "No response.")
                lines  = [
                    html.P(line.strip(), style={"margin": "4px 0"})
                    for line in answer.split("\n") if line.strip()
                ]
                return [html.Strong("🤖 AI Explanation:"), html.Br(), *lines], visible
            return f"⚠️ LLM error (HTTP {resp.status_code}).", visible
        except Exception as exc:
            return f"⚠️ Could not reach LLM server: {exc}", visible