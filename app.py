from __future__ import annotations
import os
import sys
import time
import threading
import subprocess
import atexit

# ── Auto-start llm.py in the background (non-blocking) ────────────────────────
def _start_llm_server():
    import requests as _req
    llm_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm.py")
    if not os.path.exists(llm_script):
        print("[LLM] llm.py not found — skipping auto-start.")
        return None

    try:
        r = _req.get("http://127.0.0.1:8000/health", timeout=2)
        if r.status_code == 200:
            print("[LLM] Server already running on port 8000.")
            return None
    except Exception:
        pass

    print("[LLM] Starting llm.py in background…")
    proc = subprocess.Popen(
        [sys.executable, llm_script],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    atexit.register(proc.terminate)

    def _wait_ready():
        for i in range(30):
            time.sleep(1)
            try:
                r = _req.get("http://127.0.0.1:8000/health", timeout=1)
                if r.status_code == 200:
                    print(f"[LLM] Server ready after {i+1}s.")
                    return
            except Exception:
                pass
        print("[LLM] Server did not respond in 30 s (still loading Ollama — normal).")

    threading.Thread(target=_wait_ready, daemon=True).start()
    return proc

_llm_proc = _start_llm_server()

import dash
from dash import ALL, Input, Output, State, ctx, dcc, html
from flask_caching import Cache
import requests
import pandas as pd

from ct_scan_dashboard import ct_scan_layout, register_callbacks
from ML import ML_layout, register_callback_ML

# ── App setup ──────────────────────────────────────────────────────────────────
app    = dash.Dash(__name__, suppress_callback_exceptions=True)
server = app.server

cache = Cache(app.server, config={
    "CACHE_TYPE":            "filesystem",
    "CACHE_DIR":             "cache-directory",
    "CACHE_DEFAULT_TIMEOUT": 600,
})

LLM_API_URL  = os.getenv("LLM_API_URL",  "http://127.0.0.1:8000/ask/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

SUGGESTED_QUESTIONS = [
    "What is a normal HU range for liver?",
    "What does high VAT volume indicate?",
    "How is skeletal muscle quality measured?",
    "What is the Agatston score?",
    "What HU values suggest fatty liver?",
    "What does a low SKM HU mean clinically?",
    "Explain IMAT and why it matters.",
]


# ── Data summary for LLM context ───────────────────────────────────────────────
def build_data_summary(table_id) -> str | None:
    if not table_id:
        return None
    try:
        # NEW: Query DuckDB instead of relying on in-memory Dash store
        from database import get_cohort_data
        df = get_cohort_data(table_id)
        
        if df.empty:
            return None
            
        n     = len(df)
        lines = [f"Dataset: {n} scans, {len(df.columns)} columns."]

        if "PatientID" in df.columns:
            lines.append(f"Unique patients: {df['PatientID'].nunique()}.")
        if "PatientSex" in df.columns and df["PatientSex"].notna().any():
            lines.append(f"Sex distribution: {df['PatientSex'].value_counts().to_dict()}.")
        if "SeriesDate" in df.columns and df["SeriesDate"].notna().any():
            lines.append("Longitudinal (multi-date) data present.")

        KEYS = ["SKM", "VAT", "SAT", "IMAT", "LIV", "SPL", "HRT",
                "PANC", "LKID", "RKID", "ALLBONE", "AOC", "TRBCLR"]
        bc_cols = [c for c in df.columns
                   if any(k in c for k in KEYS)
                   and df[c].dtype in ("float64", "int64")]
        if bc_cols:
            lines.append("\nBody-composition stats (mean ± std):")
            numeric = df[bc_cols].apply(pd.to_numeric, errors="coerce")
            for col in bc_cols[:20]:
                m, s = numeric[col].mean(), numeric[col].std()
                if pd.notna(m):
                    lines.append(f"  {col}: {m:.1f} ± {s:.1f}")

        all_num = df.select_dtypes(include="number")
        if not all_num.empty:
            z_cols = all_num.columns[(((all_num - all_num.mean()) / all_num.std()).abs() > 3).any()]
            if len(z_cols):
                lines.append(f"\nOutlier columns (>3 SD): {', '.join(z_cols[:8].tolist())}")

        return "\n".join(lines)
    except Exception as exc:
        return f"(Summary error: {exc})"


# ── Chat bubble helpers ────────────────────────────────────────────────────────
def _welcome_bubble():
    return html.Div(
        f"👋 Hi! I'm your CT assistant running on Ollama ({OLLAMA_MODEL}). "
        "Upload your CT data and ask me anything — HU values, body composition, and more.",
        style={"background": "#e8f4fd", "borderRadius": "10px",
               "padding": "10px 14px", "maxWidth": "80%",
               "alignSelf": "flex-start", "fontSize": "14px"},
    )

def _user_bubble(text):
    return html.Div(text, style={
        "background": "#2196F3", "color": "white",
        "borderRadius": "15px 15px 3px 15px",
        "padding": "10px 14px", "maxWidth": "70%",
        "alignSelf": "flex-end", "fontSize": "14px", "marginLeft": "auto",
    })

def _assistant_bubble(text):
    children = [
        html.P(line.strip(), style={"margin": "3px 0", "fontSize": "14px"})
        for line in text.split("\n") if line.strip()
    ] or [html.P(text)]
    return html.Div(children, style={
        "background": "#e8f4fd", "color": "#1a1a1a",
        "borderRadius": "15px 15px 15px 3px",
        "padding": "10px 14px", "maxWidth": "78%",
        "alignSelf": "flex-start",
    })

def _error_bubble(text):
    return html.Div(text, style={
        "background": "#fdecea", "color": "#c62828",
        "borderRadius": "10px", "padding": "10px 14px",
        "maxWidth": "78%", "alignSelf": "flex-start",
        "fontSize": "13px", "border": "1px solid #f5c6cb",
    })


# ── Ollama status at startup ───────────────────────────────────────────────────
try:
    _r         = requests.get("http://localhost:11434/api/tags", timeout=2)
    _ollama_ok = _r.status_code == 200
except Exception:
    _ollama_ok = False

_badge_text  = f"✅ Ollama online ({OLLAMA_MODEL})" if _ollama_ok else "⚠️ Ollama offline — run: ollama serve"
_badge_color = "green" if _ollama_ok else "#c62828"
_badge_bg    = "#e8f5e9" if _ollama_ok else "#fdecea"
_badge_bdr   = "#a5d6a7" if _ollama_ok else "#f5c6cb"


# ── Global layout ──────────────────────────────────────────────────────────────
app.layout = html.Div([
    dcc.Store(id="ct-scan-data-store",         storage_type="memory"),
    dcc.Store(id="conversation-history-store", storage_type="memory", data=[]),
    dcc.Store(id="active-tab-store",           storage_type="memory", data="ct-scan-tab"),
    dcc.Store(id="ask-ai-pending-store",       storage_type="memory", data=None),

    dcc.Tabs(id="tabs", value="ct-scan-tab", children=[
        dcc.Tab(label="CT Scan HU Analysis", value="ct-scan-tab"),
        dcc.Tab(label="Machine Learning",    value="ml-tab"),
        dcc.Tab(label="LLM Assistant",       value="llm-tab"),
    ]),

    html.Div(id="tabs-content"),

    html.Div(id="llm-section", style={"display": "none"}, children=[
        html.Div([
            html.H3("CT Scan Assistant", style={"display": "inline", "margin": 0}),
            html.Span(_badge_text, style={
                "fontSize": "12px", "color": _badge_color,
                "background": _badge_bg, "border": f"1px solid {_badge_bdr}",
                "borderRadius": "12px", "padding": "2px 10px",
                "marginLeft": "12px", "verticalAlign": "middle",
            }),
        ], style={"textAlign": "center", "marginBottom": "4px", "paddingTop": "10px"}),

        html.P(
            f"Local LLM via Ollama · model: {OLLAMA_MODEL} · no API key required",
            style={"textAlign": "center", "color": "#666",
                   "fontSize": "13px", "marginBottom": "18px"},
        ),

        html.Div(
            id="chat-window",
            style={
                "height": "450px", "overflowY": "auto",
                "border": "1px solid #ddd", "borderRadius": "10px",
                "padding": "15px", "margin": "0 40px 12px 40px",
                "background": "#fafafa",
                "display": "flex", "flexDirection": "column", "gap": "10px",
            },
            children=[_welcome_bubble()],
        ),

        html.Div([
            html.P("Suggested questions:",
                   style={"fontSize": "12px", "color": "#888", "marginBottom": "5px"}),
            html.Div([
                html.Button(
                    q,
                    id={"type": "suggestion-btn", "index": i},
                    n_clicks=0,
                    style={
                        "margin": "3px", "padding": "5px 12px",
                        "background": "#f0f0f0", "border": "1px solid #ccc",
                        "borderRadius": "15px", "cursor": "pointer",
                        "fontSize": "12px", "color": "#333",
                    },
                )
                for i, q in enumerate(SUGGESTED_QUESTIONS)
            ]),
        ], style={"margin": "0 40px 10px 40px"}),

        html.Div([
            dcc.Input(
                id="llm-prompt", type="text",
                placeholder="Type your question here… (Enter to send)",
                debounce=False, n_submit=0,
                style={
                    "flex": "1", "padding": "10px 16px",
                    "border": "1px solid #ccc", "borderRadius": "20px",
                    "fontSize": "14px",
                },
            ),
            html.Button("Send ➤", id="llm-submit-btn", n_clicks=0, style={
                "padding": "10px 22px", "marginLeft": "10px",
                "background": "#2196F3", "color": "white",
                "border": "none", "borderRadius": "20px",
                "cursor": "pointer", "fontSize": "14px", "fontWeight": "bold",
            }),
            html.Button("Clear", id="clear-chat-btn", n_clicks=0, style={
                "padding": "10px 16px", "marginLeft": "8px",
                "background": "#f44336", "color": "white",
                "border": "none", "borderRadius": "20px",
                "cursor": "pointer", "fontSize": "13px",
            }),
        ], style={"display": "flex", "alignItems": "center",
                  "margin": "0 40px 10px 40px"}),

        dcc.Loading(id="llm-loading", type="dot",
                    children=html.Div(id="llm-loading-output")),
    ]),

    html.Button("Clear Cache", id="clear-cache-button",
                style={"margin": "10px", "padding": "6px 14px"}),
    html.Div(id="cache-clear-status", style={"marginTop": "5px", "color": "green"}),
])


# ── Callbacks ──────────────────────────────────────────────────────────────────

@app.callback(Output("active-tab-store", "data"), Input("tabs", "value"))
def track_tab(tab):
    return tab

@app.callback(
    [Output("tabs-content", "style"),
     Output("llm-section",  "style"),
     Output("tabs-content", "children")],
    Input("tabs", "value"),
)
def render_content(tab):
    show = {"display": "block"}
    hide = {"display": "none"}
    if tab == "ct-scan-tab":
        return show, hide, ct_scan_layout
    if tab == "ml-tab":
        return show, hide, ML_layout
    if tab == "llm-tab":
        return hide, show, html.Div()
    return show, hide, html.Div()

@app.callback(
    [Output("cache-clear-status", "children"),
     Output("cache-clear-status", "style")],
    Input("clear-cache-button", "n_clicks"),
)
def clear_cache(n_clicks):
    if n_clicks:
        cache.clear()
        return "Cache cleared!", {"color": "green", "marginTop": "5px"}
    return "", {"display": "none"}

@app.callback(
    Output("llm-prompt", "value"),
    Input({"type": "suggestion-btn", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def fill_suggestion(n_clicks_list):
    if not any(n_clicks_list):
        return dash.no_update
    triggered = ctx.triggered_id
    if isinstance(triggered, dict):
        return SUGGESTED_QUESTIONS[triggered["index"]]
    return dash.no_update

@app.callback(
    [Output("tabs",                  "value"),
     Output("llm-prompt",            "value", allow_duplicate=True),
     Output("ask-ai-pending-store",  "data")],
    Input("ask-ai-pending-store", "data"),
    prevent_initial_call=True,
)
def handle_ask_ai(pending):
    if not pending:
        return dash.no_update, dash.no_update, None
    return "llm-tab", pending, None

@app.callback(
    [Output("chat-window",               "children"),
     Output("conversation-history-store","data"),
     Output("llm-prompt",                "value", allow_duplicate=True),
     Output("llm-loading-output",        "children")],
    [Input("llm-submit-btn", "n_clicks"),
     Input("llm-prompt",     "n_submit"),
     Input("clear-chat-btn", "n_clicks")],
    [State("llm-prompt",                  "value"),
     State("conversation-history-store",  "data"),
     State("chat-window",                 "children"),
     State("ct-scan-data-store",          "data")],
    prevent_initial_call=True,
)
def update_chat(send_clicks, enter_presses, clear_clicks,
                prompt, history, current_messages, table_id):

    if ctx.triggered_id == "clear-chat-btn":
        return [_welcome_bubble()], [], "", ""

    if not prompt or not prompt.strip():
        return current_messages or [_welcome_bubble()], history or [], "", ""

    prompt       = prompt.strip()
    
    # NEW: Passes table_id string instead of full dict to get summary
    data_summary = build_data_summary(table_id)
    
    new_history  = history or []
    answer = err = None

    try:
        resp = requests.post(LLM_API_URL, json={
            "question":             prompt,
            "conversation_history": history or [],
            "data_summary":         data_summary,
        }, timeout=120)

        if resp.status_code == 200:
            body        = resp.json()
            answer      = body.get("answer", "No response received.")
            new_history = body.get("conversation_history", new_history)
            elapsed     = body.get("response_time_s", "")
            if elapsed:
                answer += f"\n\n_(answered in {elapsed}s)_"
        elif resp.status_code == 503:
            err = "⚠️ Ollama is not running. Start it with:  ollama serve"
        elif resp.status_code == 504:
            err = "⚠️ Ollama timed out. Try:  OLLAMA_MODEL=phi3 python llm.py"
        else:
            err = f"⚠️ Server error (HTTP {resp.status_code}). Is llm.py running?"

    except requests.exceptions.ConnectionError:
        err = "⚠️ Cannot reach llm.py — run:  python llm.py"
    except requests.exceptions.Timeout:
        err = "⚠️ Request timed out — Ollama may be busy, try again."
    except Exception as exc:
        err = f"⚠️ Unexpected error: {exc}"

    existing = list(current_messages) if current_messages else [_welcome_bubble()]
    existing.append(_user_bubble(prompt))
    if answer:
        existing.append(_assistant_bubble(answer))
        return existing, new_history, "", ""
    else:
        existing.append(_error_bubble(err))
        return existing, history or [], "", ""


# Register feature callbacks
register_callbacks(app)
register_callback_ML(app)

if __name__ == "__main__":
    app.run(debug=True)