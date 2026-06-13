# CT Scan Analysis Dashboard — DuckDB + Advanced Stats + PDF Export
from __future__ import annotations
import io
import base64
import numpy as np
import pandas as pd
import re

from dash import ALL, Input, Output, State, ctx, dcc, html
import plotly.graph_objects as go
import plotly.express as px
from dash.dash_table import DataTable
from plotly.subplots import make_subplots
from plotly.graph_objs import Histogram, Scatter

# Advanced Statistics
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

# PDF Generation
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader

# Database & Utils
from database import ingest_cohort, get_cohort_data, get_cohort_columns
from utils import (
    parse_column_name,
    classify_tissue,
    resolve_patient_id,
    normalise_slab_csv,
    slab_dropdown_options,
    tissue_dropdown_options,
    metric_dropdown_options,
    build_exact_lookup,
    resolve_columns,
    TISSUE_COLOR_MAP,
)

# ── Constants ──────────────────────────────────────────────────────────────────

GRAPH_CONFIG = {
    "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "ct_chart"},
    "displaylogo": False,
    "modeBarButtonsToRemove": ["select2d", "lasso2d"],
}

HU_REFERENCE_RANGES = [
    ("Fat",              -190,  -30, "rgba(255,200,0,0.15)"),
    ("Skeletal Muscle",    10,  100, "rgba(0,100,255,0.12)"),
    ("Liver (normal)",     50,   70, "rgba(150,0,200,0.15)"),
    ("Blood",              30,   60, "rgba(255,50,50,0.10)"),
    ("Bone (cortical)",   400, 1000, "rgba(100,100,100,0.15)"),
]

LR_TISSUE_PAIRS = [
    ("LABONE",      "RABONE",      "Arm Bone"),
    ("LAIMAT",      "RAIMAT",      "Arm IMAT"),
    ("LASAT",       "RASAT",       "Arm SAT"),
    ("LASKM",       "RASKM",       "Arm SKM"),
    ("LFMRHEAD",    "RFMRHEAD",    "Femur Head"),
    ("LFMRNECK",    "RFMRNECK",    "Femur Neck"),
    ("LFMRSHAFT",   "RFMRSHAFT",   "Femur Shaft"),
    ("LHPBONE",     "RHPBONE",     "Hip Bone"),
    ("LILIOPSOAS",  "RILIOPSOAS",  "Iliopsoas"),
    ("LKID",        "RKID",        "Kidney"),
    ("LLUNG",       "RLUNG",       "Lung"),
    ("LLWLGIMAT",   "RLWLGIMAT",   "Lower Leg IMAT"),
    ("LLWLGSKM",    "RLWLGSKM",    "Lower Leg SKM"),
    ("LMASSETER",   "RMASSETER",   "Masseter"),
    ("LPECMJR",     "RPECMJR",     "Pec Major"),
    ("LPECMNR",     "RPECMNR",     "Pec Minor"),
    ("LTEMPORALIS", "RTEMPORALIS", "Temporalis"),
    ("LUPLGIMAT",   "RUPLGIMAT",   "Upper Leg IMAT"),
    ("LUPLGSKM",    "RUPLGSKM",    "Upper Leg SKM"),
]

_ASK_AI_PROMPTS = {
    "body-comp":    "Explain the clinical significance of VAT/SAT ratio, liver-spleen HU ratio, and skeletal muscle HU in this CT dataset.",
    "coverage":     "What should I consider when some tissue-slab combinations have low patient coverage in CT research?",
    "time-series":  "Explain what patterns I should look for in a CT scan HU distribution across a patient cohort.",
    "z-score":      "How should I interpret Z-score heatmaps for CT body-composition data?",
    "clustering":   "What does patient clustering by HU values tell me clinically?",
    "lr-symmetry":  "What does left-right asymmetry in CT tissue measurements indicate clinically?",
    "cohort-stats": "How should I report CT body composition cohort statistics in a research paper?",
    "outlier":      "How should I decide whether a CT measurement outlier is a scan artifact or a genuine clinical finding?",
    "vertebrae":    "What is the clinical significance of tracking vertebral levels in CT scans?",
    "tissue-count": "How should I interpret tissue presence across different scan regions in CT data?",
    "slice-thick":  "Why does slice thickness matter in CT scan analysis?",
    "missing-data": "What should I do about missing tissue measurements in CT scan datasets?",
}


# ── UI helpers ─────────────────────────────────────────────────────────────────

def _ask_ai_btn(key):
    return html.Div(
        html.Button(
            "🤖 Ask AI about this chart",
            id={"type": "ask-ai-chart-btn", "chart": key},
            n_clicks=0,
            title=_ASK_AI_PROMPTS.get(key, "Explain this chart."),
            style={
                "margin": "6px 0 2px", "padding": "4px 14px",
                "background": "#e3f2fd", "border": "1px solid #90caf9",
                "borderRadius": "14px", "cursor": "pointer",
                "fontSize": "12px", "color": "#1565c0", "fontWeight": "500",
            },
        ),
        style={"textAlign": "center"},
    )

def _tab_header(title, subtitle=""):
    return html.Div([
        html.H3(title, style={"textAlign": "center", "marginBottom": "2px"}),
        html.P(subtitle, style={
            "textAlign": "center", "color": "#666",
            "fontSize": "13px", "margin": "0 0 6px",
        }) if subtitle else None,
    ])

def _filter_label(text):
    return html.Label(text, style={
        "fontWeight": "600", "fontSize": "12px",
        "display": "block", "marginBottom": "3px",
    })

def _inline_dropdown(id_, options=None, value=None, width="220px", **kwargs):
    return dcc.Dropdown(
        id=id_, options=options or [], value=value,
        style={"fontSize": "13px", "width": width},
        **kwargs,
    )


# ── Layout ─────────────────────────────────────────────────────────────────────

ct_scan_layout = html.Div([

    html.H1("CT Scan HU Value Analysis Dashboard",
            style={"textAlign": "center", "marginBottom": "6px",
                   "fontSize": "22px", "fontWeight": "600"}),

    dcc.Store(id="upload-meta-store", storage_type="memory"),
    dcc.Store(id="filters-open",      storage_type="memory", data=True),
    dcc.Download(id="cohort-stats-download"),

    dcc.Upload(
        id="upload-data",
        children=html.Div([
            html.Span("📁  Drag & Drop or "),
            html.A("Select CSV / XLSX", style={"color": "#1565C0", "fontWeight": "500"}),
        ]),
        style={
            "width": "calc(100% - 20px)", "height": "52px", "lineHeight": "52px",
            "borderWidth": "1.5px", "borderStyle": "dashed", "borderRadius": "8px",
            "textAlign": "center", "margin": "10px",
            "background": "#f8fbff", "color": "#555", "fontSize": "14px",
        },
    ),

    html.Div(id="file-info", style={"margin": "0 10px 8px"}),

    html.Div(
        html.Button(
            "▾  Filters & controls",
            id="filter-toggle-btn", n_clicks=0,
            style={
                "fontSize": "13px", "padding": "5px 14px",
                "border": "1px solid #ddd", "borderRadius": "6px",
                "background": "#f5f5f5", "cursor": "pointer", "color": "#333",
            },
        ),
        style={"margin": "0 10px 4px"},
    ),

    html.Div(id="filter-panel", style={
        "margin": "0 10px 12px", "padding": "14px 16px",
        "background": "#fafafa", "border": "1px solid #e0e0e0",
        "borderRadius": "8px",
    }, children=[

        html.Div([
            html.Div([
                _filter_label("Tissue"),
                dcc.Dropdown(id="tissue-dropdown", multi=True,
                             style={"fontSize": "13px"}),
            ], style={"flex": "2", "marginRight": "12px"}),

            html.Div([
                _filter_label("Slab / vertebral level"),
                dcc.Dropdown(id="slab-dropdown", multi=True,
                             style={"fontSize": "13px"}),
            ], style={"flex": "2", "marginRight": "12px"}),

            html.Div([
                _filter_label("Measurement metric"),
                dcc.Dropdown(id="measurement-dropdown", multi=True,
                             style={"fontSize": "13px"}),
            ], style={"flex": "1.5"}),
        ], style={"display": "flex", "marginBottom": "12px"}),

        html.Div([
            html.Div([
                _filter_label("HU display range"),
                dcc.RangeSlider(
                    id="hu-threshold-slider",
                    min=-32768, max=32768, step=500, value=[-32768, 32768],
                    marks={-32768: "-32k", -1000: "-1k", 0: "0",
                           1000: "1k", 32768: "32k"},
                    tooltip={"placement": "bottom", "always_visible": True},
                ),
            ], style={"flex": "3", "marginRight": "24px"}),

            html.Div([
                _filter_label("HU metric for charts"),
                dcc.RadioItems(
                    id="hu-metric-radio",
                    options=[
                        {"label": "Mean",   "value": "HU_mean"},
                        {"label": "Max",    "value": "HU_max"},
                        {"label": "Std",    "value": "HU_std"},
                        {"label": "Median", "value": "HU_median"},
                        {"label": "Min",    "value": "HU_min"},
                    ],
                    value="HU_mean",
                    labelStyle={"display": "inline-block", "marginRight": "10px",
                                "fontSize": "13px"},
                ),
            ], style={"flex": "2", "marginRight": "24px"}),

            html.Div([
                _filter_label("KMeans clusters (k)"),
                dcc.Slider(id="kmeans-k-slider", min=2, max=10, step=1, value=3,
                           marks={i: str(i) for i in range(2, 11)}),
            ], style={"flex": "1.5"}),
        ], style={"display": "flex", "alignItems": "flex-start"}),
    ]),

    dcc.Tabs(id="ct-tabs", value="tab-preview", style={"fontSize": "13px"},
             children=[

        dcc.Tab(label="📋 Data preview", value="tab-preview", children=[
            html.Div([
                _tab_header("Uploaded data preview",
                            "First 10 rows · format auto-detected · PatientID resolved"),
                DataTable(
                    id="data-preview-table",
                    style_table={"overflowX": "auto", "marginTop": "10px"},
                    style_cell={"textAlign": "left", "padding": "7px 10px",
                                "minWidth": "80px", "maxWidth": "200px",
                                "fontSize": "12px"},
                    style_header={"backgroundColor": "#e8f0fe",
                                  "fontWeight": "600", "fontSize": "12px"},
                    page_size=10,
                ),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="🫀 Body composition", value="tab-bodycomp", children=[
            html.Div([
                _tab_header("Body composition summary",
                            "Derived clinical metrics — VAT/SAT, liver/spleen HU, "
                            "myosteatosis, L3 muscle area, Agatston score tiers"),
                
                # PDF EXPORT BUTTON ADDED HERE
                html.Div([
                    html.Button("📄 Generate Clinical PDF Report", id="btn-export-pdf", 
                                style={"padding": "8px 18px", "background": "#b71c1c", "cursor": "pointer",
                                       "color": "white", "borderRadius": "6px", "border": "none", "fontWeight": "bold"}),
                    dcc.Download(id="download-pdf-report")
                ], style={"textAlign": "center", "marginBottom": "12px"}),
                
                _ask_ai_btn("body-comp"),
                html.Div(id="body-comp-cards",
                         style={"display": "flex", "gap": "10px",
                                "flexWrap": "wrap", "margin": "12px 0 6px"}),
                dcc.Graph(id="body-comp-violin",   config=GRAPH_CONFIG),
                dcc.Graph(id="body-comp-agatston", config=GRAPH_CONFIG),
                html.H4("Per-patient metric table",
                        style={"margin": "14px 0 4px", "fontWeight": "600",
                               "fontSize": "14px"}),
                DataTable(
                    id="body-comp-table",
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "right", "padding": "6px 10px",
                                "fontSize": "12px"},
                    style_header={"backgroundColor": "#e8f0fe", "fontWeight": "600"},
                    sort_action="native", filter_action="native", page_size=15,
                ),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="🔲 Coverage matrix", value="tab-coverage", children=[
            html.Div([
                _tab_header("Slab × tissue data coverage",
                            "% of patients with a valid measurement per cell — "
                            "dark = full coverage, white = no data"),
                _ask_ai_btn("coverage"),
                html.Div([
                    _filter_label("Show coverage for metric:"),
                    _inline_dropdown(
                        "coverage-metric-dropdown", width="260px",
                        options=[
                            {"label": "HU Mean",             "value": "HU_mean"},
                            {"label": "Volume (cm³)",         "value": "volume_cm3"},
                            {"label": "Cross-sectional area", "value": "cross_sectional_area_cm2"},
                            {"label": "Agatston score",       "value": "agatston"},
                        ],
                        value="HU_mean",
                    ),
                ], style={"display": "flex", "alignItems": "center",
                          "gap": "10px", "margin": "10px 0"}),
                dcc.Graph(id="coverage-matrix-plot", config=GRAPH_CONFIG),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="📊 HU distribution", value="tab-hu", children=[
            html.Div([
                _tab_header("HU distribution & per-patient breakdown",
                            "Histogram with clinical reference ranges + "
                            "per-patient box plots (cross-sectional cohort)"),
                _ask_ai_btn("time-series"),
                dcc.Graph(id="time-series-plot", config=GRAPH_CONFIG),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="🌡 Z-score", value="tab-zscore", children=[
            html.Div([
                _tab_header("Z-score heatmap",
                            "Standardised deviation from cohort mean — "
                            "colour clipped at ±5 for display"),
                _ask_ai_btn("z-score"),
                dcc.Graph(id="z-score-heatmap", config=GRAPH_CONFIG),
                html.H4("Top outliers  (|Z| > 3)",
                        style={"margin": "14px 0 4px", "fontWeight": "600",
                               "fontSize": "14px"}),
                DataTable(
                    id="zscore-outlier-table",
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "6px 10px",
                                "fontSize": "12px"},
                    style_header={"backgroundColor": "#fdecea", "fontWeight": "600"},
                    sort_action="native", page_size=10,
                ),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="🔵 Clustering", value="tab-cluster", children=[
            html.Div([
                _tab_header("Patient segmentation & clustering",
                            "KMeans on scaled HU values — use the k slider above"),
                _ask_ai_btn("clustering"),
                dcc.Graph(id="clustering-plot", config=GRAPH_CONFIG),
                html.H4("Elbow method — choose k where inertia flattens",
                        style={"textAlign": "center", "marginTop": "14px"}),
                dcc.Graph(id="elbow-plot", config=GRAPH_CONFIG),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="↔ L-R symmetry", value="tab-lr", children=[
            html.Div([
                _tab_header("Left-right tissue symmetry",
                            "Scatter of L vs R values for 19 bilateral pairs — "
                            "points on the diagonal are perfectly symmetric"),
                _ask_ai_btn("lr-symmetry"),
                html.Div([
                    html.Div([
                        _filter_label("Slab"),
                        _inline_dropdown("lr-slab-dropdown", width="220px"),
                    ], style={"marginRight": "16px"}),
                    html.Div([
                        _filter_label("Metric"),
                        _inline_dropdown(
                            "lr-metric-dropdown", width="240px",
                            options=[
                                {"label": "HU Mean",             "value": "HU_mean"},
                                {"label": "Volume (cm³)",         "value": "volume_cm3"},
                                {"label": "Cross-sectional area", "value": "cross_sectional_area_cm2"},
                            ],
                            value="HU_mean",
                        ),
                    ]),
                ], style={"display": "flex", "alignItems": "flex-end",
                          "margin": "10px 0"}),
                dcc.Graph(id="lr-scatter-plot",   config=GRAPH_CONFIG),
                dcc.Graph(id="lr-asymmetry-plot", config=GRAPH_CONFIG),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="📐 Cohort stats", value="tab-stats", children=[
            html.Div([
                _tab_header("Cohort descriptive & inferential statistics",
                            "Mean/SD/IQR per tissue + optional Group testing with Benjamini-Hochberg FDR correction"),
                _ask_ai_btn("cohort-stats"),
                html.Div([
                    html.Div([
                        _filter_label("Slab"),
                        _inline_dropdown("stats-slab-dropdown", width="180px"),
                    ], style={"marginRight": "12px"}),
                    html.Div([
                        _filter_label("Metric"),
                        _inline_dropdown("stats-metric-dropdown", width="180px"),
                    ], style={"marginRight": "12px"}),
                    html.Div([
                        _filter_label("Compare Groups (T-test + FDR)"),
                        _inline_dropdown(
                            "stats-group-dropdown", width="220px",
                            options=[
                                {"label": "None (Descriptive only)", "value": "none"},
                                {"label": "Myosteatosis (Derived < 41 HU)", "value": "myo"}
                            ],
                            value="none"
                        ),
                    ], style={"marginRight": "16px"}),
                    html.Button(
                        "⬇  Download CSV", id="stats-download-btn", n_clicks=0,
                        style={
                            "padding": "6px 18px", "fontSize": "13px",
                            "background": "#1565C0", "color": "white",
                            "border": "none", "borderRadius": "6px",
                            "cursor": "pointer", "alignSelf": "flex-end",
                        },
                    ),
                ], style={"display": "flex", "alignItems": "flex-end",
                          "margin": "10px 0 14px"}),
                DataTable(
                    id="cohort-stats-table",
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "right", "padding": "6px 10px",
                                "fontSize": "12px"},
                    style_cell_conditional=[
                        {"if": {"column_id": "Tissue"},
                         "textAlign": "left", "fontWeight": "500"},
                    ],
                    style_data_conditional=[
                        {"if": {"filter_query": "{Significant} = '⭐ Yes'"},
                         "backgroundColor": "#e8f5e9", "color": "#2e7d32"},
                    ],
                    style_header={"backgroundColor": "#e8f0fe", "fontWeight": "600"},
                    sort_action="native", filter_action="native", page_size=20,
                ),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="🔍 Outlier inspector", value="tab-outlier", children=[
            html.Div([
                _tab_header("Outlier inspector",
                            "All (patient, tissue, value) rows where |Z-score| "
                            "exceeds the threshold — sort to find extremes"),
                _ask_ai_btn("outlier"),
                html.Div([
                    _filter_label("Z-score threshold:"),
                    html.Div(
                        dcc.Slider(
                            id="outlier-threshold-slider",
                            min=2.0, max=5.0, step=0.5, value=3.0,
                            marks={2:"2", 2.5:"2.5", 3:"3", 3.5:"3.5",
                                   4:"4", 4.5:"4.5", 5:"5"},
                            tooltip={"placement": "bottom", "always_visible": True}
                        ),
                        style={"flex": "1"}
                    ),
                ], style={"display": "flex", "alignItems": "center",
                          "gap": "10px", "margin": "10px 0",
                          "maxWidth": "520px"}),
                html.Div(id="outlier-summary",
                         style={"fontSize": "13px", "color": "#555",
                                "marginBottom": "8px"}),
                DataTable(
                    id="outlier-table",
                    columns=[
                        {"name": "Patient",   "id": "Patient"},
                        {"name": "Slab",      "id": "Slab"},
                        {"name": "Tissue",    "id": "Tissue"},
                        {"name": "Metric",    "id": "Metric"},
                        {"name": "Value",     "id": "Value"},
                        {"name": "|Z-score|", "id": "AbsZ"},
                    ],
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "6px 10px",
                                "fontSize": "12px"},
                    style_data_conditional=[
                        {"if": {"filter_query": "{AbsZ} >= 4"},
                         "backgroundColor": "#fdecea", "color": "#791F1F"},
                        {"if": {"filter_query": "{AbsZ} >= 3 && {AbsZ} < 4"},
                         "backgroundColor": "#fff3e0"},
                    ],
                    style_header={"backgroundColor": "#e8f0fe", "fontWeight": "600"},
                    sort_action="native", filter_action="native", page_size=20,
                ),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="🦴 Vertebrae count", value="tab-vert", children=[
            html.Div([
                _tab_header("Vertebrae coverage",
                            "Number of patients with valid measurements "
                            "at each vertebral level"),
                _ask_ai_btn("vertebrae"),
                dcc.Graph(id="vertebrae-count-plot", config=GRAPH_CONFIG),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="🧬 Tissue presence", value="tab-tissue", children=[
            html.Div([
                _tab_header("Tissue presence by scan region",
                            "Which tissues appear at which slab levels — "
                            "size = % patients with data"),
                _ask_ai_btn("tissue-count"),
                dcc.Graph(id="tissue-count-plot", config=GRAPH_CONFIG),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="📏 Slice thickness", value="tab-slice", children=[
            html.Div([
                _tab_header("Average slice thickness per slab",
                            "Mean ± 95% CI — grouped by sex when available"),
                _ask_ai_btn("slice-thick"),
                dcc.Graph(id="gender-slices-plot", config=GRAPH_CONFIG),
                dcc.Graph(id="gender-slices-line", config=GRAPH_CONFIG),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="❓ Missing data", value="tab-missing", children=[
            html.Div([
                _tab_header("Missing data overview",
                            "Columns with any missing values sorted by % — "
                            "100%-null columns are removed on load"),
                _ask_ai_btn("missing-data"),
                dcc.Graph(id="missing-data-plot", config=GRAPH_CONFIG),
            ], style={"padding": "14px 20px"}),
        ]),

        dcc.Tab(label="🔬 Scan metadata", value="tab-scanmeta", children=[
            html.Div([
                _tab_header("Scan metadata",
                            "DAFS-specific fields: segmented tissues, vertebrae coverage, "
                            "scanner hardware, voxel size"),

                # ── Segmented tissues ──────────────────────────────────────────
                html.H4("Tissue segmentation summary",
                        style={"margin": "14px 0 4px", "fontWeight": "600", "fontSize": "14px"}),
                html.P("How many scans contain each segmented tissue (from the segmented_tissues column).",
                       style={"color": "#666", "fontSize": "13px", "margin": "0 0 8px"}),
                dcc.Graph(id="scanmeta-tissues-plot", config=GRAPH_CONFIG),

                # ── Vertebrae ──────────────────────────────────────────────────
                html.H4("Vertebral coverage per scan",
                        style={"margin": "18px 0 4px", "fontWeight": "600", "fontSize": "14px"}),
                html.P("Which vertebral levels are present in each scan (from verts_in_scan).",
                       style={"color": "#666", "fontSize": "13px", "margin": "0 0 8px"}),
                dcc.Graph(id="scanmeta-verts-plot", config=GRAPH_CONFIG),

                # ── Scanner hardware ───────────────────────────────────────────
                html.H4("Scanner hardware",
                        style={"margin": "18px 0 4px", "fontWeight": "600", "fontSize": "14px"}),
                html.Div(id="scanmeta-hardware-cards",
                         style={"display": "flex", "gap": "10px", "flexWrap": "wrap",
                                "margin": "8px 0 16px"}),
                dcc.Graph(id="scanmeta-kvp-plot", config=GRAPH_CONFIG),

                # ── Voxel size ─────────────────────────────────────────────────
                html.H4("Voxel size distribution",
                        style={"margin": "18px 0 4px", "fontWeight": "600", "fontSize": "14px"}),
                dcc.Graph(id="scanmeta-voxel-plot", config=GRAPH_CONFIG),

            ], style={"padding": "14px 20px"}),
        ]),

    ]),
])


# ── File parsing ───────────────────────────────────────────────────────────────

def parse_file(contents, filename):
    _, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)

    if filename.endswith(".csv"):
        df = pd.read_csv(io.StringIO(decoded.decode("utf-8")))
    elif filename.endswith(".xlsx"):
        df = pd.read_excel(io.BytesIO(decoded))
    else:
        return None, None

    df.replace("NA", pd.NA, inplace=True)

    file_type = "slab" if "defined_slab" in df.columns else "scan"
    if file_type == "slab":
        df = normalise_slab_csv(df)

    df = resolve_patient_id(df)

    cols_before  = len(df.columns)
    df           = df.dropna(axis=1, how="all")
    cols_removed = cols_before - len(df.columns)

    tissue_cols = [c for c in df.columns if c.count(";") == 2]
    null_pcts   = df[tissue_cols].isna().mean() * 100 if tissue_cols else pd.Series(dtype=float)

    slab_set, tissue_set, metric_set = set(), set(), set()
    for col in tissue_cols:
        s, t, m = parse_column_name(col)
        if s: slab_set.add(s)
        if t: tissue_set.add(t)
        if m: metric_set.add(m)

    return df.to_dict("records"), {
        "n_patients":        int(df["PatientID"].nunique()),
        "file_type":         file_type,
        "patient_id_source": "scan_folder" if "scan_folder" in df.columns else "PatientID",
        "n_tissue_cols":     len(tissue_cols),
        "n_complete_cols":   int((null_pcts == 0).sum()),
        "n_partial_cols":    int(((null_pcts > 0) & (null_pcts < 100)).sum()),
        "cols_removed":      cols_removed,
        "n_slabs":           len(slab_set),
        "n_tissues":         len(tissue_set),
        "n_metrics":         len(metric_set),
        "filename":          filename,
    }


# ── Callbacks ──────────────────────────────────────────────────────────────────

def register_callbacks(app):

    @app.callback(
        [Output("ct-scan-data-store", "data"),
         Output("upload-meta-store",  "data")],
        Input("upload-data", "contents"),
        State("upload-data", "filename"),
    )
    def load_and_store_data(contents, filename):
        if contents is None:
            return None, None
            
        records, meta = parse_file(contents, filename)
        if records is None:
            return None, None
            
        df = pd.DataFrame(records)
        table_id = ingest_cohort(df)
        
        return table_id, meta

    @app.callback(
        Output("file-info", "children"),
        Input("upload-meta-store", "data"),
    )
    def update_file_info(meta):
        if meta is None:
            return html.Div()

        fmt     = "Slab CSV (auto-pivoted)" if meta["file_type"] == "slab" else "Scan CSV"
        partial = f" + {meta['n_partial_cols']} partial" if meta["n_partial_cols"] else ""

        def _stat(label, value, color="#1565C0"):
            return html.Div([
                html.Div(str(value), style={"fontSize": "19px", "fontWeight": "600",
                                            "color": color, "lineHeight": "1.1"}),
                html.Div(label, style={"fontSize": "10px", "color": "#666",
                                       "marginTop": "2px", "textTransform": "uppercase",
                                       "letterSpacing": ".04em"}),
            ], style={"background": "#f5f7fa", "border": "1px solid #e0e0e0",
                      "borderRadius": "8px", "padding": "8px 14px",
                      "textAlign": "center"})

        return html.Div([
            html.Div([
                html.Span(f"📂 {meta['filename']}",
                          style={"fontWeight": "600", "fontSize": "13px",
                                 "marginRight": "14px"}),
                html.Span(f"Format: {fmt}",
                          style={"fontSize": "12px", "color": "#555",
                                 "marginRight": "14px"}),
                html.Span(f"PatientID from: {meta['patient_id_source']}",
                          style={"fontSize": "12px", "color": "#555",
                                 "marginRight": "14px"}),
                html.Span(f"({meta['cols_removed']} fully-empty cols removed)",
                          style={"fontSize": "12px", "color": "#999"}),
            ], style={"marginBottom": "8px"}),
            html.Div([
                _stat("Patients",    meta["n_patients"]),
                _stat("Slabs",       meta["n_slabs"]),
                _stat("Tissues",     meta["n_tissues"]),
                _stat("Metrics",     meta["n_metrics"]),
                _stat(f"Tissue cols\n({meta['n_complete_cols']} complete{partial})",
                      meta["n_tissue_cols"], "#2e7d32"),
            ], style={"display": "flex", "gap": "8px", "flexWrap": "wrap"}),
        ], style={
            "background": "#fff", "border": "1px solid #e3f2fd",
            "borderLeft": "4px solid #2196F3", "borderRadius": "6px",
            "padding": "12px 16px",
        })

    @app.callback(
        [Output("filter-panel",      "style"),
         Output("filter-toggle-btn", "children")],
        Input("filter-toggle-btn", "n_clicks"),
    )
    def toggle_filters(n_clicks):
        base = {"margin": "0 10px 12px", "padding": "14px 16px",
                "background": "#fafafa", "border": "1px solid #e0e0e0",
                "borderRadius": "8px"}
        if n_clicks and n_clicks % 2 == 1:
            return {**base, "display": "none"}, "▸  Filters & controls"
        return {**base, "display": "block"}, "▾  Filters & controls"

    @app.callback(
        [Output("tissue-dropdown",       "options"),
         Output("tissue-dropdown",       "value"),
         Output("slab-dropdown",         "options"),
         Output("slab-dropdown",         "value"),
         Output("measurement-dropdown",  "options"),
         Output("measurement-dropdown",  "value"),
         Output("lr-slab-dropdown",      "options"),
         Output("lr-slab-dropdown",      "value"),
         Output("stats-slab-dropdown",   "options"),
         Output("stats-slab-dropdown",   "value"),
         Output("stats-metric-dropdown", "options"),
         Output("stats-metric-dropdown", "value")],
        Input("ct-scan-data-store", "data"),
    )
    def update_dropdowns(table_id):
        empty = [], [], [], [], [], [], [], None, [], None, [], None
        if table_id is None:
            return empty

        # Only column names needed — no data fetch
        all_cols = get_cohort_columns(table_id)

        slab_set, tissue_set, metric_set = set(), set(), set()
        for col in all_cols:
            s, t, m = parse_column_name(col)
            if s: slab_set.add(s)
            # Normalise: prefer bare name (e.g. ALLSKM) over ALLSKM[-29,150]
            if t:
                bare = re.sub(r"\[.*?\]", "", t).rstrip("-").strip()
                tissue_set.add(bare if bare else t)
            if m: metric_set.add(m)

        slab_opts   = slab_dropdown_options(slab_set)
        tissue_opts = tissue_dropdown_options(tissue_set)
        metric_opts = metric_dropdown_options(metric_set)
        slab_vals   = [o["value"] for o in slab_opts   if not o.get("disabled")]
        tissue_vals = [o["value"] for o in tissue_opts if not o.get("disabled")]
        metric_vals = [o["value"] for o in metric_opts if not o.get("disabled")]

        flat_slabs   = [{"label": s, "value": s} for s in sorted(slab_set)]
        flat_metrics = [{"label": m, "value": m} for m in sorted(metric_set)]
        def_slab     = "FULL_SCAN" if "FULL_SCAN" in slab_set else (sorted(slab_set)[0] if slab_set else None)
        def_metric   = "HU_mean"   if "HU_mean"   in metric_set else (sorted(metric_set)[0] if metric_set else None)

        return (tissue_opts, tissue_vals,
                slab_opts,   slab_vals,
                metric_opts, metric_vals,
                flat_slabs,  def_slab,
                flat_slabs,  def_slab,
                flat_metrics, def_metric)

    @app.callback(
        [Output("data-preview-table", "data"),
         Output("data-preview-table", "columns")],
        Input("ct-scan-data-store", "data"),
    )
    def update_data_preview(table_id):
        if table_id is None:
            return [], []
        df = get_cohort_data(table_id)
        return df.head(10).to_dict("records"), [{"name": c, "id": c} for c in df.columns]

    @app.callback(
        [Output("body-comp-cards",    "children"),
         Output("body-comp-violin",   "figure"),
         Output("body-comp-agatston", "figure"),
         Output("body-comp-table",    "data"),
         Output("body-comp-table",    "columns")],
        Input("ct-scan-data-store", "data"),
    )
    def update_body_comp(table_id):
        empty = [], go.Figure(), go.Figure(), [], []
        if table_id is None:
            return empty

        # Resolve only the columns this tab needs by EXACT (slab, tissue, metric)
        # — never substring — so standalone VAT/SAT are not confused with the
        # unionised 'VAT[..]-U-SAT[..]' segment, then fetch just those columns.
        all_cols = get_cohort_columns(table_id)
        if "PatientID" not in all_cols:
            return empty
        lut = build_exact_lookup(all_cols)

        SPECS = {
            "VAT (cm³)":         ("FULL_SCAN", "VAT",    "volume_cm3"),
            "SAT (cm³)":         ("FULL_SCAN", "SAT",    "volume_cm3"),
            "Liver HU":          ("FULL_SCAN", "LIV",    "HU_mean"),
            "Spleen HU":         ("FULL_SCAN", "SPL",    "HU_mean"),
            "Muscle HU":         ("FULL_SCAN", "ALLSKM", "HU_mean"),
            "L3 SKM area (cm²)": ("L3mid",     "ALLSKM", "cross_sectional_area_cm2"),
            "Aortic Agt":        ("FULL_SCAN", "AOC",    "agatston"),
            "Coronary Agt":      ("FULL_SCAN", "CAAC",   "agatston"),
        }
        resolved = {name: lut.get(key) for name, key in SPECS.items()}

        df = get_cohort_data(
            table_id, columns=["PatientID"] + [c for c in resolved.values() if c]
        )
        if df.empty or "PatientID" not in df.columns:
            return empty

        def _num(name):
            col = resolved.get(name)
            return (pd.to_numeric(df[col], errors="coerce")
                    if col and col in df.columns
                    else pd.Series(np.nan, index=df.index))

        pid     = "PatientID"
        bc      = df[[pid]].copy()
        bc["VAT (cm³)"]       = _num("VAT (cm³)")
        bc["SAT (cm³)"]       = _num("SAT (cm³)")
        bc["VAT/SAT ratio"]   = (bc["VAT (cm³)"] / bc["SAT (cm³)"]).replace([np.inf, -np.inf], np.nan)
        bc["Liver HU"]        = _num("Liver HU")
        bc["Spleen HU"]       = _num("Spleen HU")
        bc["Liver/Spleen HU"] = (bc["Liver HU"] / bc["Spleen HU"]).replace([np.inf, -np.inf], np.nan)
        bc["Muscle HU"]       = _num("Muscle HU")
        bc["Myosteatosis"]    = bc["Muscle HU"].apply(
            lambda v: "Yes" if pd.notna(v) and v < 41 else ("No" if pd.notna(v) else "N/A"))
        bc["L3 SKM area (cm²)"] = _num("L3 SKM area (cm²)")
        bc["Aortic Agt"]      = _num("Aortic Agt")
        bc["Coronary Agt"]    = _num("Coronary Agt")

        def _tier(v):
            if pd.isna(v):   return "N/A"
            if v == 0:       return "0 — none"
            if v <= 100:     return "1–100 — mild"
            if v <= 400:     return "101–400 — moderate"
            return ">400 — severe"

        bc["Aortic tier"]   = bc["Aortic Agt"].apply(_tier)
        bc["Coronary tier"] = bc["Coronary Agt"].apply(_tier)

        def _fmt(series, dec=1):
            m = series.dropna().mean()
            return f"{m:.{dec}f}" if pd.notna(m) else "N/A"

        def _card(label, value, note="", warn=False):
            return html.Div([
                html.Div(str(value), style={
                    "fontSize": "19px", "fontWeight": "600", "lineHeight": "1.1",
                    "color": "#c62828" if warn else "#1565C0",
                }),
                html.Div(label, style={"fontSize": "11px", "color": "#333",
                                       "fontWeight": "500", "marginTop": "2px"}),
                html.Div(note, style={"fontSize": "10px", "color": "#888"}),
            ], style={"background": "#f5f7fa", "border": "1px solid #e0e0e0",
                      "borderRadius": "8px", "padding": "10px 14px",
                      "minWidth": "115px", "textAlign": "center"})

        myo_n = (bc["Myosteatosis"] == "Yes").sum()
        cards = [
            _card("Mean VAT",       _fmt(bc["VAT (cm³)"], 0) + " cm³", "FULL_SCAN"),
            _card("Mean SAT",       _fmt(bc["SAT (cm³)"], 0) + " cm³", "FULL_SCAN"),
            _card("VAT/SAT ratio",  _fmt(bc["VAT/SAT ratio"], 2), ">0.5 = elevated risk"),
            _card("Liver HU",       _fmt(bc["Liver HU"]), "<50 → steatosis",
                  warn=bc["Liver HU"].dropna().mean() < 50),
            _card("Liver/Spleen",   _fmt(bc["Liver/Spleen HU"], 2), "<1.0 → fatty liver"),
            _card("Muscle HU",      _fmt(bc["Muscle HU"]), "<41 → myosteatosis",
                  warn=bc["Muscle HU"].dropna().mean() < 41),
            _card("Myosteatosis",   f"{myo_n}/{len(bc)}", "Muscle HU < 41",
                  warn=myo_n > 0),
            _card("L3 SKM area",    _fmt(bc["L3 SKM area (cm²)"]) + " cm²", "L3mid"),
        ]

        violin_cols = ["VAT (cm³)", "SAT (cm³)", "Liver HU", "Spleen HU",
                       "Muscle HU", "L3 SKM area (cm²)"]
        vlong = bc[violin_cols].melt(var_name="Metric", value_name="Value").dropna()
        violin_fig = px.violin(vlong, x="Metric", y="Value", box=True, points="all",
                               title="Distribution of key body composition metrics",
                               color="Metric")
        violin_fig.update_layout(height=420, showlegend=False,
                                 xaxis_tickangle=-20, autosize=True)

        tier_order = ["0 — none", "1–100 — mild", "101–400 — moderate", ">400 — severe", "N/A"]
        agt_rows = []
        for col, label in [("Aortic tier", "Aortic (AOC)"), ("Coronary tier", "Coronary (CAAC)")]:
            for tier, n in bc[col].value_counts().reindex(tier_order, fill_value=0).items():
                agt_rows.append({"Type": label, "Tier": tier, "Patients": int(n)})
        agt_fig = px.bar(
            pd.DataFrame(agt_rows), x="Tier", y="Patients", color="Type",
            barmode="group", category_orders={"Tier": tier_order},
            title="Agatston score distribution — aortic & coronary calcification",
            color_discrete_map={"Aortic (AOC)": "#C62828", "Coronary (CAAC)": "#1565C0"},
        )
        agt_fig.update_layout(height=360, autosize=True)

        show_cols = [pid, "VAT (cm³)", "SAT (cm³)", "VAT/SAT ratio",
                     "Liver HU", "Spleen HU", "Liver/Spleen HU",
                     "Muscle HU", "Myosteatosis", "L3 SKM area (cm²)",
                     "Aortic Agt", "Coronary Agt", "Aortic tier", "Coronary tier"]
        bd = bc[show_cols].copy()
        for c in ["VAT (cm³)", "SAT (cm³)", "VAT/SAT ratio", "Liver HU", "Spleen HU",
                  "Liver/Spleen HU", "Muscle HU", "L3 SKM area (cm²)",
                  "Aortic Agt", "Coronary Agt"]:
            bd[c] = bd[c].round(2)
        return cards, violin_fig, agt_fig, bd.to_dict("records"), \
               [{"name": c, "id": c} for c in show_cols]

    # ── PDF Report Export ⭐ NEW ──────────────────────────────────────────────────
    @app.callback(
        Output("download-pdf-report", "data"),
        Input("btn-export-pdf", "n_clicks"),
        [State("ct-scan-data-store", "data"),
         State("body-comp-violin", "figure"),
         State("body-comp-agatston", "figure")],
        prevent_initial_call=True
    )
    def export_clinical_pdf(n_clicks, table_id, violin_fig_dict, agatston_fig_dict):
        if not table_id:
            return None

        # Fetch basic cohort metadata
        df = get_cohort_data(table_id)
        patient_count = len(df)

        # Convert dictionaries to objects
        violin_fig = go.Figure(violin_fig_dict)
        agatston_fig = go.Figure(agatston_fig_dict)

        # Create PDF buffer
        buffer = io.BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter

        # Build PDF Header
        pdf.setFont("Helvetica-Bold", 18)
        pdf.drawString(50, height - 50, "CT Body Composition — Clinical Cohort Report")
        
        pdf.setFont("Helvetica", 12)
        pdf.drawString(50, height - 80, f"Cohort Size: {patient_count} patients")
        pdf.drawString(50, height - 100, f"Analysis Level: FULL_SCAN & L3mid")
        pdf.drawString(50, height - 120, "This is an automated clinical output from the CT Research Dashboard.")

        # Render Plotly Charts (Kaleido)
        violin_img_bytes = violin_fig.to_image(format="png", width=800, height=400, scale=2)
        agatston_img_bytes = agatston_fig.to_image(format="png", width=800, height=400, scale=2)

        violin_reader = ImageReader(io.BytesIO(violin_img_bytes))
        agatston_reader = ImageReader(io.BytesIO(agatston_img_bytes))

        # Place Images
        pdf.drawImage(violin_reader, 50, height - 400, width=500, height=220, preserveAspectRatio=True)
        pdf.setFont("Helvetica-Oblique", 10)
        pdf.drawString(50, height - 415, "Figure 1: Distribution of key body composition metrics across the cohort.")

        pdf.drawImage(agatston_reader, 50, height - 680, width=500, height=220, preserveAspectRatio=True)
        pdf.drawString(50, height - 695, "Figure 2: Agatston Calcification Score breakdown (Aortic & Coronary).")

        # Save & Push
        pdf.showPage()
        pdf.save()

        buffer.seek(0)
        return dcc.send_bytes(buffer.getvalue(), "Clinical_Cohort_Report.pdf")


    @app.callback(
        Output("coverage-matrix-plot", "figure"),
        [Input("ct-scan-data-store",       "data"),
         Input("coverage-metric-dropdown", "value")],
    )
    def update_coverage_matrix(table_id, metric):
        if table_id is None or not metric:
            return go.Figure()

        df = get_cohort_data(table_id)
        
        cols = [c for c in df.columns if c.count(";") == 2 and c.endswith(f";{metric}")]

        rows = []
        for col in cols:
            slab, tissue, _ = parse_column_name(col)
            if slab and tissue:
                rows.append({"Slab": slab, "Tissue": tissue,
                             "Coverage": round(df[col].notna().mean() * 100, 1)})
        if not rows:
            fig = go.Figure()
            fig.add_annotation(text=f"No data for metric: {metric}",
                               showarrow=False, xref="paper", yref="paper",
                               x=0.5, y=0.5)
            return fig

        mat = (pd.DataFrame(rows)
               .pivot_table(index="Slab", columns="Tissue",
                            values="Coverage", aggfunc="max")
               .fillna(0))

        slab_order = (
            ["FULL_SCAN", "Scanstart-Scanend", "Headstart-Headend",
             "T1start-L5end", "L1mid-L5mid", "L4start-Scanend"]
            + [f"C{i}start-C{i}end" for i in range(1, 8)]
            + [f"T{i}start-T{i}end" for i in range(1, 13)]
            + [f"L{i}start-L{i}end" for i in range(1, 6)]
            + ["L3mid", "L3mid-avg[2]", "L4mid", "L5mid",
               "Sacrumstart-Sacrumend", "LSTVstart-LSTVend",
               "Femurstart-Femurend", "Kneestart-Kneeend",
               "Tibiastart-Tibiaend", "Feetstart-Feetend"]
        )
        ordered = [s for s in slab_order if s in mat.index]
        rest    = [s for s in mat.index  if s not in ordered]
        mat     = mat.loc[ordered + rest]

        fig = px.imshow(
            mat, color_continuous_scale="Blues", zmin=0, zmax=100,
            aspect="auto",
            title=f"Data coverage (%) — {metric}",
            labels={"color": "% patients"},
        )
        fig.update_layout(
            height=max(400, 22 * len(mat)), autosize=True,
            xaxis_tickangle=-40,
            margin=dict(l=160, r=20, t=50, b=100),
        )
        fig.update_traces(
            hovertemplate="<b>Slab:</b> %{y}<br><b>Tissue:</b> %{x}<br>"
                          "<b>Coverage:</b> %{z:.1f}%<extra></extra>"
        )
        return fig

    @app.callback(
        Output("time-series-plot", "figure"),
        [Input("ct-scan-data-store", "data"),
         Input("tissue-dropdown",    "value"),
         Input("slab-dropdown",      "value"),
         Input("hu-metric-radio",    "value")],
    )
    def update_hu_distribution(table_id, selected_tissues, selected_slabs, hu_metric):
        if not table_id or not selected_tissues or not hu_metric:
            return go.Figure()

        all_cols = get_cohort_columns(table_id)
        filtered_cols = resolve_columns(
            all_cols,
            slabs=selected_slabs or None,
            tissues=selected_tissues,
            metrics=[hu_metric],
        )
        if not filtered_cols:
            return go.Figure(layout={"title": "No matching columns for selected filters."})

        pid_col = "PatientID_short" if "PatientID_short" in all_cols else "PatientID"
        df = get_cohort_data(table_id, columns=[pid_col] + filtered_cols)
        if df.empty:
            return go.Figure(layout={"title": "No matching columns for selected filters."})

        filtered_cols = [c for c in filtered_cols if c in df.columns]
        filtered_data = df[filtered_cols].apply(pd.to_numeric, errors="coerce")
        pid_col = "PatientID_short" if "PatientID_short" in df.columns else "PatientID"
        meta    = df[[pid_col]].copy().rename(columns={pid_col: "_pid"})
        stacked = (
            pd.concat([meta, filtered_data], axis=1)
            .set_index("_pid")[filtered_cols]
            .stack(future_stack=True)
            .reset_index()
        )
        stacked.columns = ["PatientID", "Column", "HU_Value"]
        stacked         = stacked.dropna(subset=["HU_Value"])
        hu_values       = stacked["HU_Value"].values

        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=(
                f"{hu_metric} — distribution with clinical reference ranges",
                f"{hu_metric} — per-patient box plots",
            ),
            row_heights=[0.4, 0.6],
        )
        fig.add_trace(
            Histogram(x=hu_values, nbinsx=60, opacity=0.75,
                      marker_color="#1565C0", name="HU values"),
            row=1, col=1,
        )
        for label, lo, hi, color in HU_REFERENCE_RANGES:
            fig.add_vrect(x0=lo, x1=hi, fillcolor=color, line_width=0,
                          annotation_text=label, annotation_position="top left",
                          annotation_font_size=9, row=1, col=1)

        patient_means = stacked.groupby("PatientID")["HU_Value"].mean().sort_values()
        for pid in patient_means.index:
            vals = stacked[stacked["PatientID"] == pid]["HU_Value"].values
            fig.add_trace(
                go.Box(y=vals, name=str(pid), marker_size=3,
                       line_width=1, showlegend=False, boxpoints="outliers"),
                row=2, col=1,
            )
        fig.update_layout(height=820, autosize=True,
                          title_text=f"{hu_metric} — cohort analysis",
                          margin=dict(l=20, r=20, t=60, b=40))
        return fig

    @app.callback(
        [Output("z-score-heatmap",      "figure"),
         Output("zscore-outlier-table", "data"),
         Output("zscore-outlier-table", "columns")],
        [Input("ct-scan-data-store",    "data"),
         Input("tissue-dropdown",       "value"),
         Input("hu-threshold-slider",   "value")],
    )
    def update_z_score(table_id, selected_tissues, hu_threshold):
        empty = go.Figure(), [], []
        if table_id is None or not selected_tissues:
            return empty

        all_cols = get_cohort_columns(table_id)
        hu_cols  = resolve_columns(all_cols, tissues=selected_tissues)
        if not hu_cols:
            return empty

        pid_col = "PatientID_short" if "PatientID_short" in all_cols else "PatientID"
        df = get_cohort_data(
            table_id, columns=[pid_col] + hu_cols
        ).infer_objects(copy=False)
        if df.empty:
            return empty
        hu_cols = [c for c in hu_cols if c in df.columns]
        hu_df   = df[hu_cols].apply(pd.to_numeric, errors="coerce").select_dtypes("number")
        if hu_df.empty:
            return empty

        def _safe_z(col):
            s = col.std()
            return pd.Series(0.0, index=col.index) if (s == 0 or pd.isna(s)) else (col - col.mean()) / s

        z       = hu_df.apply(_safe_z).dropna(how="all")
        z_disp  = z.clip(-5, 5)

        pid_col = "PatientID_short" if "PatientID_short" in df.columns else "PatientID"
        pids   = df[pid_col].loc[z_disp.index].values
        tnames = [c.split(";")[1] if c.count(";") >= 2 else c for c in z_disp.columns]

        fig = px.imshow(z_disp.T,
                        labels={"x": "Patient", "y": "Tissue", "color": "Z-Score"},
                        x=pids, y=tnames,
                        color_continuous_scale="RdBu", color_continuous_midpoint=0,
                        aspect="auto")
        fig.update_layout(height=600, autosize=True,
                          margin=dict(l=20, r=20, t=50, b=50))
        fig.update_traces(hovertemplate=(
            "<b>Patient:</b> %{x}<br><b>Tissue:</b> %{y}<br>"
            "<b>Z-Score:</b> %{z:.2f}<extra></extra>"))

        outlier_rows = []
        pid_col = "PatientID_short" if "PatientID_short" in df.columns else "PatientID"
        for col in z.columns:
            slab, tissue, metric = parse_column_name(col)
            for idx in z.index:
                zv = z.loc[idx, col]
                if pd.notna(zv) and abs(zv) > 3:
                    val = hu_df.loc[idx, col]
                    outlier_rows.append({
                        "Patient": str(df[pid_col].loc[idx]),
                        "Slab":    slab or "",
                        "Tissue":  tissue or col,
                        "Metric":  metric or "",
                        "Value":   round(float(val), 2) if pd.notna(val) else None,
                        "AbsZ":    round(float(abs(zv)), 2),
                    })
        outlier_rows.sort(key=lambda r: r["AbsZ"], reverse=True)
        tbl_cols = [{"name": c, "id": c}
                    for c in ["Patient", "Slab", "Tissue", "Metric", "Value", "AbsZ"]]
        return fig, outlier_rows[:200], tbl_cols

    @app.callback(
        [Output("clustering-plot", "figure"),
         Output("elbow-plot",      "figure")],
        [Input("ct-scan-data-store",  "data"),
         Input("hu-metric-radio",     "value"),
         Input("tissue-dropdown",     "value"),
         Input("slab-dropdown",       "value"),
         Input("hu-threshold-slider", "value"),
         Input("kmeans-k-slider",     "value")],
    )
    def update_clustering(table_id, hu_metric, sel_tissues, sel_slabs, hu_range, k):
        empty = go.Figure(), go.Figure()
        if table_id is None or not sel_tissues or not sel_slabs:
            return empty

        all_cols = get_cohort_columns(table_id)
        filtered_cols = resolve_columns(
            all_cols, slabs=sel_slabs, tissues=sel_tissues, metrics=[hu_metric]
        )
        if not filtered_cols:
            return empty

        pid_col = "PatientID_short" if "PatientID_short" in all_cols else "PatientID"
        df = get_cohort_data(table_id, columns=[pid_col] + filtered_cols)
        if df.empty:
            return empty
        filtered_cols = [c for c in filtered_cols if c in df.columns]

        raw = df[filtered_cols].apply(pd.to_numeric, errors="coerce").clip(*hu_range)
        raw = raw.fillna(raw.median()).dropna(how="all")
        
        if len(raw) < k:
            return empty

        X      = StandardScaler().fit_transform(raw)
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        labels = pd.Series(kmeans.labels_, index=raw.index, name="Cluster")

        max_k    = min(10, len(raw))
        inertias = [KMeans(n_clusters=ki, random_state=42, n_init=10).fit(X).inertia_
                    for ki in range(2, max_k + 1)]

        elbow = px.line(x=list(range(2, max_k + 1)), y=inertias, markers=True,
                        title="Elbow — inertia vs k",
                        labels={"x": "k", "y": "Inertia"})
        elbow.add_vline(x=k, line_dash="dash", line_color="red",
                        annotation_text=f"k={k}")
        elbow.update_layout(height=300, autosize=True)

        pid_col = "PatientID_short" if "PatientID_short" in df.columns else "PatientID"
        plot_df = pd.DataFrame({
            "Patient": df[pid_col].loc[raw.index].values,
            "Mean HU": raw.mean(axis=1).values,
            "Cluster": labels.values.astype(str),
        })
        scatter = px.scatter(plot_df, x="Mean HU", y="Patient", color="Cluster",
                             title=f"Patient clustering — {hu_metric} (k={k})")
        scatter.update_layout(height=500, autosize=True)
        return scatter, elbow

    @app.callback(
        [Output("lr-scatter-plot",   "figure"),
         Output("lr-asymmetry-plot", "figure")],
        [Input("ct-scan-data-store", "data"),
         Input("lr-slab-dropdown",   "value"),
         Input("lr-metric-dropdown", "value")],
    )
    def update_lr_symmetry(table_id, slab, metric):
        empty = go.Figure(), go.Figure()
        if table_id is None or not slab or not metric:
            return empty

        df = get_cohort_data(table_id)

        pairs_found = []
        for l_tissue, r_tissue, label in LR_TISSUE_PAIRS:
            lc = f"{slab};{l_tissue};{metric}"
            rc = f"{slab};{r_tissue};{metric}"
            if lc in df.columns and rc in df.columns:
                lv = pd.to_numeric(df[lc], errors="coerce")
                rv = pd.to_numeric(df[rc], errors="coerce")
                pairs_found.append((label, lv, rv))

        if not pairs_found:
            fig = go.Figure()
            fig.add_annotation(text=f"No bilateral pairs for {slab} / {metric}",
                               showarrow=False, xref="paper", yref="paper",
                               x=0.5, y=0.5, font=dict(size=14))
            return fig, go.Figure()

        n         = len(pairs_found)
        cols_grid = min(4, n)
        rows_grid = int(np.ceil(n / cols_grid))
        scat_fig  = make_subplots(rows=rows_grid, cols=cols_grid,
                                  subplot_titles=[p[0] for p in pairs_found])
        for i, (label, lv, rv) in enumerate(pairs_found):
            r = i // cols_grid + 1
            c = i % cols_grid  + 1
            valid = pd.DataFrame({"L": lv, "R": rv}).dropna()
            if valid.empty:
                continue
            lo, hi = min(valid.min()), max(valid.max())
            scat_fig.add_trace(
                go.Scatter(x=valid["L"], y=valid["R"], mode="markers",
                           marker=dict(size=6, color="#1565C0", opacity=0.75),
                           name=label, showlegend=False),
                row=r, col=c)
            scat_fig.add_trace(
                go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                           line=dict(color="red", dash="dash", width=1),
                           showlegend=False),
                row=r, col=c)

        scat_fig.update_layout(height=300 * rows_grid, autosize=True,
                               title_text=f"L vs R — {slab} · {metric}",
                               margin=dict(l=20, r=20, t=60, b=30))

        asym_rows = []
        for label, lv, rv in pairs_found:
            valid = pd.DataFrame({"L": lv, "R": rv}).dropna()
            if valid.empty:
                continue
            denom = (valid["L"] + valid["R"]).abs().replace(0, np.nan)
            ai    = (valid["L"] - valid["R"]).abs() / denom * 100
            asym_rows.append({"Tissue pair": label,
                               "Mean AI (%)": round(ai.mean(), 2),
                               "Max AI (%)":  round(ai.max(),  2)})

        if asym_rows:
            ai_df    = pd.DataFrame(asym_rows).sort_values("Mean AI (%)", ascending=False)
            asym_fig = px.bar(ai_df, x="Tissue pair", y="Mean AI (%)",
                              title=f"Mean asymmetry index (%) — {slab} · {metric}",
                              color="Mean AI (%)", color_continuous_scale="Oranges")
            asym_fig.update_layout(height=360, autosize=True,
                                   coloraxis_showscale=False, xaxis_tickangle=-30)
        else:
            asym_fig = go.Figure()

        return scat_fig, asym_fig

    @app.callback(
        [Output("cohort-stats-table", "data"),
         Output("cohort-stats-table", "columns")],
        [Input("ct-scan-data-store",    "data"),
         Input("stats-slab-dropdown",   "value"),
         Input("stats-metric-dropdown", "value"),
         Input("stats-group-dropdown",  "value")],
    )
    def update_cohort_stats(table_id, slab, metric, group_col):
        if table_id is None or not slab or not metric:
            return [], []

        df = get_cohort_data(table_id)
        
        if group_col == "myo":
            skm_col = next((c for c in df.columns if "FULL_SCAN" in c and "ALLSKM" in c and "HU_mean" in c), None)
            if skm_col:
                df["myo"] = pd.to_numeric(df[skm_col], errors="coerce").apply(
                    lambda v: "Myosteatosis" if pd.notna(v) and v < 41 else ("Normal" if pd.notna(v) else np.nan)
                )
            else:
                group_col = "none" 
                
        cols = [c for c in df.columns if c.startswith(f"{slab};") and c.endswith(f";{metric}")]
        
        rows = []
        pvals = []
        
        do_test = group_col and group_col != "none" and group_col in df.columns
        if do_test:
            groups = df[group_col].dropna().unique()
            if len(groups) != 2:
                do_test = False 
            else:
                g1, g2 = groups[0], groups[1]

        for col in sorted(cols):
            _, tissue, _ = parse_column_name(col)
            vals = pd.to_numeric(df[col], errors="coerce")
            
            valid_vals = vals.dropna()
            if len(valid_vals) == 0:
                continue
                
            q1, q3 = valid_vals.quantile(0.25), valid_vals.quantile(0.75)
            row = {"Tissue": tissue or col, "N": len(valid_vals),
                   "Mean": round(valid_vals.mean(), 2), "SD": round(valid_vals.std(), 2),
                   "Median": round(valid_vals.median(), 2), "IQR": round(q3 - q1, 2),
                   "Min": round(valid_vals.min(), 2), "Max": round(valid_vals.max(), 2)}
                   
            if do_test:
                v1 = vals[df[group_col] == g1].dropna()
                v2 = vals[df[group_col] == g2].dropna()
                if len(v1) > 2 and len(v2) > 2:
                    stat, p = ttest_ind(v1, v2, equal_var=False)
                    row["p-value"] = p
                    pvals.append(p)
                else:
                    row["p-value"] = np.nan
                    pvals.append(np.nan)
                    
            rows.append(row)

        if do_test and pvals:
            valid_idx = [i for i, p in enumerate(pvals) if not np.isnan(p)]
            if valid_idx:
                valid_p = [pvals[i] for i in valid_idx]
                _, qvals, _, _ = multipletests(valid_p, alpha=0.05, method='fdr_bh')
                
                q_full = [np.nan] * len(pvals)
                for idx, q in zip(valid_idx, qvals):
                    q_full[idx] = q
                    
                for i, row in enumerate(rows):
                    p = row.get("p-value")
                    q = q_full[i]
                    row["p-value"] = f"{p:.4f}" if pd.notna(p) else "N/A"
                    row["q-value (FDR)"] = f"{q:.4f}" if pd.notna(q) else "N/A"
                    if pd.notna(q) and q < 0.05:
                        row["Significant"] = "⭐ Yes"
                    elif pd.notna(q):
                        row["Significant"] = "No"

        base_cols = ["Tissue", "N", "Mean", "SD", "Median", "IQR", "Min", "Max"]
        if do_test:
            base_cols += ["p-value", "q-value (FDR)", "Significant"]
            
        cols_def = [{"name": c, "id": c} for c in base_cols]
        return rows, cols_def

    @app.callback(
        Output("cohort-stats-download", "data"),
        Input("stats-download-btn", "n_clicks"),
        [State("cohort-stats-table",     "data"),
         State("stats-slab-dropdown",    "value"),
         State("stats-metric-dropdown",  "value")],
        prevent_initial_call=True,
    )
    def download_cohort_stats(n_clicks, tbl_data, slab, metric):
        if not tbl_data:
            return None
        return dcc.send_data_frame(
            pd.DataFrame(tbl_data).to_csv,
            index=False,
            filename=f"cohort_stats_{slab}_{metric}.csv",
        )

    @app.callback(
        [Output("outlier-table",   "data"),
         Output("outlier-summary", "children")],
        [Input("ct-scan-data-store",       "data"),
         Input("outlier-threshold-slider", "value"),
         Input("tissue-dropdown",          "value")],
    )
    def update_outlier_inspector(table_id, threshold, sel_tissues):
        if table_id is None:
            return [], ""

        df = get_cohort_data(table_id)
        if df.empty:
            return [], ""

        col_strs = df.columns.astype(str)
        if sel_tissues:
            tf         = "|".join(re.escape(t) for t in sel_tissues)
            candidates = df.columns[col_strs.str.contains(tf, regex=True) &
                                    col_strs.str.contains(";")]
        else:
            candidates = df.columns[col_strs.str.contains(";")]

        numeric = df[candidates].apply(pd.to_numeric, errors="coerce").select_dtypes("number")
        if numeric.empty:
            return [], "No numeric tissue columns found."

        def _safe_z(col):
            s = col.std()
            return (pd.Series(np.nan, index=col.index) if (s == 0 or pd.isna(s))
                    else (col - col.mean()) / s)

        z    = numeric.apply(_safe_z)
        rows = []
        pid_col2 = "PatientID_short" if "PatientID_short" in df.columns else "PatientID"
        for col in z.columns:
            slab, tissue, metric = parse_column_name(col)
            for idx in z.index:
                zv = z.loc[idx, col]
                if pd.notna(zv) and abs(zv) >= threshold:
                    val = numeric.loc[idx, col]
                    rows.append({
                        "Patient": str(df[pid_col2].loc[idx]),
                        "Slab":    slab or "",
                        "Tissue":  tissue or col,
                        "Metric":  metric or "",
                        "Value":   round(float(val), 2) if pd.notna(val) else None,
                        "AbsZ":    round(float(abs(zv)), 2),
                    })

        rows.sort(key=lambda r: r["AbsZ"], reverse=True)
        summary = (f"{len(rows)} measurements with |Z| ≥ {threshold} "
                   f"across {z.shape[0]} patients and {z.shape[1]} tissue columns.")
        return rows[:500], summary

    @app.callback(
        Output("vertebrae-count-plot", "figure"),
        [Input("ct-scan-data-store",   "data"),
         Input("slab-dropdown",        "value"),
         Input("tissue-dropdown",      "value"),
         Input("measurement-dropdown", "value")],
    )
    def update_vertebrae_count(table_id, sel_slabs, sel_tissues, sel_metrics):
        if table_id is None or not sel_slabs:
            return go.Figure()

        df = get_cohort_data(table_id)
        counts = []
        for slab in sel_slabs:
            pids = set()
            for col in df.columns:
                parts = col.split(";")
                if (len(parts) >= 3 and parts[0] == slab
                        and parts[1] in (sel_tissues or [])
                        and parts[2] in (sel_metrics or [])):
                    pids.update(df.loc[df[col].notna(), "PatientID"].unique())
            counts.append({"Slab": slab, "Patients": len(pids)})

        total = df["PatientID"].nunique() if "PatientID" in df.columns else len(df)
        # use short labels for per-patient axes
        cdf   = pd.DataFrame(counts).sort_values("Slab")
        fig   = px.bar(cdf, x="Slab", y="Patients",
                       title=f"Patients with valid measurements per vertebral level (n={total})",
                       color="Patients", color_continuous_scale="Blues")
        fig.add_hline(y=total, line_dash="dash", line_color="red",
                      annotation_text="All patients")
        fig.update_layout(xaxis_tickangle=-45, height=460, autosize=True,
                          coloraxis_showscale=False)
        return fig

    @app.callback(
        Output("tissue-count-plot", "figure"),
        [Input("ct-scan-data-store",   "data"),
         Input("tissue-dropdown",      "value"),
         Input("slab-dropdown",        "value"),
         Input("measurement-dropdown", "value")],
    )
    def update_tissue_presence(table_id, sel_tissues, sel_slabs, sel_metrics):
        if table_id is None:
            return go.Figure()

        df = get_cohort_data(table_id)
        
        def _col_mask(values):
            if not values:
                return pd.Series(True, index=range(len(df.columns)))
            pattern = "|".join(re.escape(v) for v in values)
            return df.columns.str.contains(pattern, regex=True)

        filtered = df.columns[_col_mask(sel_tissues) & _col_mask(sel_slabs) & _col_mask(sel_metrics)]
        if filtered.empty:
            return go.Figure()

        rows = []
        for col in filtered:
            slab, tissue, _ = parse_column_name(col)
            if tissue is None:
                continue
            n   = df[col].notna().sum()
            pct = round(n / len(df) * 100)
            rows.append({
                "Tissue":       tissue,
                "Scan Region":  slab,
                "Presence":     "Present" if n > 0 else "Not Present",
                "% patients":   pct,
                "Tissue Group": classify_tissue(tissue),
            })

        rdf = pd.DataFrame(rows)
        fig = px.scatter(
            rdf, x="Tissue", y="Scan Region",
            color="Tissue Group", symbol="Presence",
            size="% patients",
            title="Tissue presence by scan region (size = % patients with data)",
            color_discrete_map=TISSUE_COLOR_MAP,
            symbol_map={"Present": "circle", "Not Present": "x"},
            hover_data={"% patients": True},
        )
        fig.update_traces(marker=dict(sizemin=5))
        fig.update_layout(height=660, autosize=True, xaxis_tickangle=-40)
        return fig

    @app.callback(
        [Output("gender-slices-plot", "figure"),
         Output("gender-slices-line", "figure")],
        Input("ct-scan-data-store", "data"),
    )
    def update_slice_thickness(table_id):
        empty = go.Figure(), go.Figure()
        if table_id is None:
            return empty

        df = get_cohort_data(table_id)
        
        if "PatientID" not in df.columns:
            return empty

        height_cols = [c for c in df.columns if ";height_mm" in c]
        if not height_cols:
            return empty

        has_sex = ("PatientSex" in df.columns
                   and df["PatientSex"].notna().any())
        id_vars = ["PatientID"] + (["PatientSex"] if has_sex else [])

        slices = pd.melt(df, id_vars=id_vars, value_vars=height_cols,
                         var_name="slice_type", value_name="height_mm")
        slices = slices[slices["height_mm"] > 0].dropna(subset=["height_mm"])
        if slices.empty:
            return empty

        group  = "PatientSex" if has_sex else None
        by     = ["slice_type"] + ([group] if group else [])
        agg    = (slices.groupby(by)["height_mm"]
                  .agg(mean="mean", std="std", count="count").reset_index())
        agg["ci95"] = 1.96 * agg["std"] / np.sqrt(agg["count"])
        sfx = "by sex" if has_sex else "(PatientSex not available)"

        bar = px.bar(agg, x="slice_type", y="mean", color=group, barmode="group",
                     error_y="ci95",
                     title=f"Mean slice thickness per slab {sfx}",
                     labels={"mean": "Avg thickness (mm)", "slice_type": "Slab"})
        bar.update_layout(xaxis_tickangle=-45, height=460, autosize=True)

        sct = px.scatter(slices, x="slice_type", y="height_mm",
                         color="PatientID",
                         facet_col=group if has_sex else None,
                         title="Per-patient slice thickness by slab",
                         labels={"height_mm": "Thickness (mm)", "slice_type": "Slab"})
        sct.update_layout(xaxis_tickangle=-45, height=540, autosize=True)
        return bar, sct

    @app.callback(
        Output("missing-data-plot", "figure"),
        Input("ct-scan-data-store", "data"),
    )
    def update_missing_data(table_id):
        if table_id is None:
            return go.Figure()

        df = get_cohort_data(table_id)
        
        mp  = df.isnull().mean() * 100
        cmp = mp[mp > 0].sort_values(ascending=False)

        if cmp.empty:
            fig = go.Figure()
            fig.add_annotation(text="No missing values found.",
                               showarrow=False, xref="paper", yref="paper",
                               x=0.5, y=0.5, font=dict(size=16))
            return fig

        fig = px.bar(x=cmp.index, y=cmp.values,
                     title=f"Missing data — {len(cmp)} columns have gaps",
                     labels={"x": "Column", "y": "% Missing"},
                     color=cmp.values, color_continuous_scale="Reds")
        fig.add_hline(y=100, line_dash="dash", line_color="red",
                      annotation_text="100% null — removed on load")
        fig.update_layout(xaxis_tickangle=-45, height=480, autosize=True,
                          coloraxis_showscale=False)
        return fig

    @app.callback(
        Output("ask-ai-pending-store", "data", allow_duplicate=True),
        Input({"type": "ask-ai-chart-btn", "chart": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def queue_ask_ai(n_clicks_list):
        import dash as _dash
        if not any(n_clicks_list):
            return _dash.no_update
        triggered = ctx.triggered_id
        if triggered and isinstance(triggered, dict):
            return _ASK_AI_PROMPTS.get(triggered["chart"], "Explain this chart.")
        return _dash.no_update

    # ── Scan metadata tab ──────────────────────────────────────────────────────
    @app.callback(
        [Output("scanmeta-tissues-plot",  "figure"),
         Output("scanmeta-verts-plot",    "figure"),
         Output("scanmeta-hardware-cards","children"),
         Output("scanmeta-kvp-plot",      "figure"),
         Output("scanmeta-voxel-plot",    "figure")],
        Input("ct-scan-data-store", "data"),
    )
    def update_scan_metadata(table_id):
        empty = go.Figure(), go.Figure(), [], go.Figure(), go.Figure()
        if table_id is None:
            return empty

        meta_cols = [
            "PatientID", "PatientID_short", "segmented_tissues",
            "verts_in_scan", "verts_with_mid_annot_in_scan",
            "Manufacturer", "ManufacturerModelName", "KVP",
            "voxel_size_WxLxH", "BodyPartExamined",
        ]
        available = None  # fetched lazily below
        df = get_cohort_data(table_id, columns=[c for c in meta_cols
                                                 if c != "PatientID_short"])
        if df.empty:
            return empty

        # Re-derive short ID if not stored (older uploads)
        from utils import _strip_common_prefix
        if "PatientID_short" not in df.columns and "PatientID" in df.columns:
            df["PatientID_short"] = _strip_common_prefix(df["PatientID"])
        pid_col = "PatientID_short" if "PatientID_short" in df.columns else "PatientID"

        n = len(df)

        # ── 1. Segmented tissues bar chart ─────────────────────────────────────
        tissue_fig = go.Figure()
        if "segmented_tissues" in df.columns and df["segmented_tissues"].notna().any():
            from collections import Counter
            counts: Counter = Counter()
            for cell in df["segmented_tissues"].dropna():
                for t in str(cell).split(";"):
                    t = t.strip()
                    if t:
                        counts[t] += 1
            tdf = (pd.DataFrame(counts.most_common(), columns=["Tissue", "Scans"])
                   .assign(Pct=lambda d: (d["Scans"] / n * 100).round(1)))
            tissue_fig = px.bar(
                tdf, x="Tissue", y="Scans",
                hover_data={"Pct": True},
                title=f"Tissues segmented across {n} scans",
                labels={"Scans": "# scans"},
                color="Scans", color_continuous_scale="Blues",
            )
            tissue_fig.update_layout(
                height=420, autosize=True, xaxis_tickangle=-45,
                coloraxis_showscale=False,
            )
        else:
            tissue_fig.add_annotation(
                text="segmented_tissues column not available",
                showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5,
            )

        # ── 2. Vertebrae heatmap (scan × vertebra presence) ────────────────────
        verts_fig = go.Figure()
        vert_col = "verts_in_scan" if "verts_in_scan" in df.columns else None
        if vert_col and df[vert_col].notna().any():
            VERT_ORDER = (
                [f"C{i}" for i in range(1, 8)]
                + [f"T{i}" for i in range(1, 13)]
                + [f"L{i}" for i in range(1, 7)]
                + ["Sacrum", "LSTV"]
            )
            pids  = df[pid_col].tolist()
            matrix = []
            for _, row in df.iterrows():
                present = set(str(row[vert_col]).split(";")) if pd.notna(row[vert_col]) else set()
                matrix.append([1 if v in present else 0 for v in VERT_ORDER])
            mat_df = pd.DataFrame(matrix, index=pids, columns=VERT_ORDER)
            # drop vertebrae with zero presence
            mat_df = mat_df.loc[:, mat_df.sum() > 0]
            verts_fig = px.imshow(
                mat_df,
                labels={"x": "Vertebra", "y": "Scan", "color": "Present"},
                color_continuous_scale=[[0, "#f5f5f5"], [1, "#1565C0"]],
                aspect="auto",
                title="Vertebral presence per scan (blue = present)",
            )
            verts_fig.update_layout(
                height=max(300, 14 * n), autosize=True,
                coloraxis_showscale=False,
                margin=dict(l=120, r=20, t=50, b=60),
            )
            verts_fig.update_traces(
                hovertemplate="<b>Scan:</b> %{y}<br><b>Vertebra:</b> %{x}<br>"
                              "<b>Present:</b> %{z}<extra></extra>"
            )
        else:
            verts_fig.add_annotation(
                text="verts_in_scan column not available",
                showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5,
            )

        # ── 3. Hardware summary cards ──────────────────────────────────────────
        def _hw_card(label, value):
            return html.Div([
                html.Div(str(value), style={
                    "fontSize": "16px", "fontWeight": "600",
                    "color": "#1565C0", "lineHeight": "1.2",
                }),
                html.Div(label, style={
                    "fontSize": "11px", "color": "#555",
                    "marginTop": "3px", "textTransform": "uppercase",
                    "letterSpacing": ".04em",
                }),
            ], style={
                "background": "#f5f7fa", "border": "1px solid #e0e0e0",
                "borderRadius": "8px", "padding": "10px 16px",
                "minWidth": "140px", "textAlign": "center",
            })

        cards = []
        if "Manufacturer" in df.columns:
            mfr_counts = df["Manufacturer"].value_counts()
            for mfr, cnt in mfr_counts.items():
                cards.append(_hw_card(f"Manufacturer", f"{mfr} ({cnt})"))
        if "ManufacturerModelName" in df.columns:
            models = df["ManufacturerModelName"].dropna().unique()
            cards.append(_hw_card("Models", f"{len(models)} unique"))
        if "BodyPartExamined" in df.columns:
            bp = df["BodyPartExamined"].mode()
            if len(bp):
                cards.append(_hw_card("Body part", bp.iloc[0]))
        cards.append(_hw_card("Scans", n))

        # ── 4. KVP distribution ────────────────────────────────────────────────
        kvp_fig = go.Figure()
        if "KVP" in df.columns and df["KVP"].notna().any():
            kvp_vals = pd.to_numeric(df["KVP"], errors="coerce").dropna()
            kvp_fig = px.histogram(
                kvp_vals, nbins=20,
                title="KVP distribution across scans",
                labels={"value": "KVP", "count": "# scans"},
                color_discrete_sequence=["#1565C0"],
            )
            kvp_fig.update_layout(height=300, autosize=True, showlegend=False)
        else:
            kvp_fig.add_annotation(
                text="KVP column not available",
                showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5,
            )

        # ── 5. Voxel size ──────────────────────────────────────────────────────
        voxel_fig = go.Figure()
        if "voxel_size_WxLxH" in df.columns and df["voxel_size_WxLxH"].notna().any():
            def _parse_voxel(s):
                try:
                    nums = re.findall(r"[\d.]+", str(s))
                    return [float(x) for x in nums] if nums else None
                except Exception:
                    return None

            parsed = df["voxel_size_WxLxH"].apply(_parse_voxel).dropna()
            if len(parsed):
                vdf = pd.DataFrame(parsed.tolist(), columns=["W", "L", "H"])
                vdf_long = vdf.melt(var_name="Axis", value_name="mm")
                voxel_fig = px.box(
                    vdf_long, x="Axis", y="mm", points="all",
                    title="Voxel size distribution (mm) by axis",
                    color="Axis",
                    color_discrete_map={"W": "#1565C0", "L": "#2e7d32", "H": "#c62828"},
                )
                voxel_fig.update_layout(height=320, autosize=True, showlegend=False)
        else:
            voxel_fig.add_annotation(
                text="voxel_size_WxLxH column not available",
                showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5,
            )

        return tissue_fig, verts_fig, cards, kvp_fig, voxel_fig