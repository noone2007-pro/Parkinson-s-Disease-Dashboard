"""PARKINSON'S DISEASE DASHBOARD | three datasets, four tabs

Install: pip install -r requirements.txt
Train:   python train_models.py   (once; models/ is already included)
Run:     python app.py
Open:    http://127.0.0.1:8050

Same flow as the reference dashboards:
    imports -> data -> (model) -> styling -> layout -> callbacks -> run

Tabs
    01  Voice Telemonitoring   parkinsons_cleaned1.csv        (UCI-style voice + UPDRS, 42 patients)
    02  PPMI Clinical Visits   parkinsons_ppmi_cleaned2.csv   (PPMI longitudinal clinical data)
    03  Cohort & Enrollment    parkinsons_cleaned__3_.csv     (PPMI participant / enrollment records)
    04  Modeling               results of train_models.py     (run it once before starting the app)
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================
import json
from pathlib import Path

import joblib

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, State, dash_table, dcc, html
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, roc_curve


# ============================================================
# 2. CONFIG + LOAD + CLEAN THE DATA
# ============================================================
# Every dataset is loaded once at start-up. All cleaning decisions are written
# to CLEANING_LOG, which is shown inside each tab ("Data notes" panel).
from data_prep import (
    AGE_BANDS, BMI_VALID_RANGE, CLEANING_LOG, COHORT_LABELS, COHORT_ORDER, ENRL_FLAGS,
    MAX_YEARS_SHOWN, MIN_GROUP_N, PPMI_COLUMNS, PPMI_MEASURES, PPMI_SHORT, STUDY_FLAGS,
    TARGET_LABELS, VOICE_FEATURES, load_enroll_data, load_ppmi_data, load_voice_data,
)

voice_df = load_voice_data()
ppmi_df = load_ppmi_data()
enroll_df = load_enroll_data()

VOICE_AGE_MIN, VOICE_AGE_MAX = int(voice_df["age"].min()), int(voice_df["age"].max())
PPMI_AGE_MIN, PPMI_AGE_MAX = int(np.floor(ppmi_df["age_at_visit"].min())), int(np.ceil(ppmi_df["age_at_visit"].max()))
ENROLL_AGE_MIN, ENROLL_AGE_MAX = int(np.floor(enroll_df["ENROLL_AGE"].min())), int(np.ceil(enroll_df["ENROLL_AGE"].max()))
ENROLL_STATUS_ORDER = enroll_df["ENROLL_STATUS"].value_counts().index.tolist()

# one row per voice patient, used by the trajectory drop-down
voice_subjects = voice_df.groupby("subject").agg(age=("age", "first"), sex=("sex_label", "first")).reset_index()


# ============================================================
# 3. MODELING  (results produced by train_models.py)
# ============================================================
# Training is slow, so it is done ONCE by `python train_models.py`, which saves leaderboards,
# test-set predictions and importances into models/. The dashboard only reads those files, so it
# starts instantly and always shows exactly what was evaluated.
MODELS_DIR = Path(__file__).parent / "models"
ARTIFACT_FILES = {
    "clf_board": "clf_leaderboard.csv", "clf_scores": "clf_test_scores.csv",
    "clf_importance": "clf_importance.csv", "clf_ablation": "clf_ablation.csv",
    "clf_subgroups": "clf_subgroups.csv", "reg_board": "reg_leaderboard.csv",
    "reg_preds": "reg_test_predictions.csv", "reg_importance": "reg_importance.csv",
    "voice_audit": "voice_audit.csv",
}


def load_model_artifacts():
    """Return all saved modeling results, or None if train_models.py has not been run yet."""
    paths = {key: MODELS_DIR / name for key, name in ARTIFACT_FILES.items()}
    paths["meta"] = MODELS_DIR / "metadata.json"
    if not all(p.exists() for p in paths.values()):
        return None
    out = {key: pd.read_csv(p) for key, p in paths.items() if key != "meta"}
    out["meta"] = json.loads(paths["meta"].read_text(encoding="utf-8"))
    return out


def model_col(prefix, name):
    """Column name used by train_models.py for a model's scores / predictions."""
    return f"{prefix}_{name.lower().replace(' ', '_').replace('-', '_')}"


ARTIFACTS = load_model_artifacts()


def load_saved_model(file_name):
    """Load a model saved by train_models.py; return None (and say why) if that is not possible."""
    path = MODELS_DIR / file_name
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception as exc:  # e.g. scikit-learn version differs from the one used for training
        print(f"[models] Could not load {file_name}: {exc}\n         Run  python train_models.py  to rebuild it.")
        return None


CLF_MODEL = load_saved_model("clf_best_model.joblib")   # Pipeline -> best classifier
REG_MODEL = load_saved_model("reg_best_model.joblib")   # Pipeline / Voting -> best regressor
PREDICT_READY = ARTIFACTS is not None and CLF_MODEL is not None and REG_MODEL is not None
FEATURE_LABELS = {
    "age_at_visit": "Age", "SEX": "Sex", "EDUCYRS": "Education (years)", "BMI": "BMI",
    "moca": "MoCA (cognition)", "upsit": "UPSIT (smell)", "gds": "GDS (depression)",
    "stai": "STAI (anxiety)", "scopa": "SCOPA-AUT (autonomic)", "ess": "ESS (sleepiness)",
    "rem": "RBDSQ (REM sleep)", "updrs1_score": "UPDRS I", "updrs2_score": "UPDRS II",
    "updrs3_score": "UPDRS III", "cohort_parkinsons_disease": "Cohort: Parkinson's",
    "cohort_healthy_control": "Cohort: Healthy", "cohort_swedd": "Cohort: SWEDD",
    "cohort_prodromal": "Cohort: Prodromal",
}


# ============================================================
# 4. DASH APP + STYLING + SMALL HELPERS
# ============================================================
app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY])
app.title = "Parkinson's Disease Analytics"

BLUE = "#2563eb"
DARK = "#17243a"
TEAL = "#16a6a0"
RED = "#ef7079"
AMBER = "#f6a34d"
PURPLE = "#8b5cf6"
MUTED = "#758399"
PAPER = "#ffffff"

COHORT_COLORS = {
    "Parkinson's Disease": RED, "Prodromal": AMBER, "SWEDD": PURPLE, "Healthy Control": TEAL,
}
SEX_COLORS = {"Male": BLUE, "Female": RED}
HY_COLORS = {"Stage 0": "#d6e4ff", "Stage 1": "#8fb4f7", "Stage 2": BLUE, "Stage 3": DARK}

PAGE = {
    "background": "#f4f7fc", "minHeight": "100vh",
    "fontFamily": "Inter, Segoe UI, Arial, sans-serif", "color": DARK,
    "padding": "26px 12px 42px",
}
HERO = {
    "background": "linear-gradient(115deg, #101f3a 0%, #1d3976 70%, #2755a1 100%)",
    "borderRadius": "22px", "padding": "35px 35px", "color": "white",
    "boxShadow": "0 14px 35px rgba(16,31,58,0.12)", "marginBottom": "22px",
}
PANEL = {
    "background": PAPER, "border": "1px solid #e7edf5",
    "borderRadius": "18px", "padding": "20px", "height": "100%",
    "boxShadow": "0 6px 20px rgba(27,53,91,0.04)",
}

app.index_string = app.index_string.replace(
    "</head>",
    """<style>
      body { background: #f4f7fc; }
      .dashboard-tabs { border-bottom: 1px solid #e3eaf3; margin-bottom: 22px; }
      .dashboard-tab { border: 0 !important; background: transparent !important;
                       padding: 16px 23px !important; font-weight: 650;
                       color: #76869d !important; }
      .dashboard-tab--selected { border-bottom: 3px solid #2563eb !important;
                                  color: #2563eb !important; }
      .Select-control { border-radius: 10px; border-color: #e0e7f0; }
      .rc-slider-track { background-color: #2563eb; }
      .rc-slider-handle { border-color: #2563eb; }
      .notes-list { font-size: 13px; color: #4b5b73; padding-left: 18px; margin-bottom: 0; }
      .notes-list li { margin-bottom: 7px; }
    </style></head>""",
)


def metric_card(title, value_id, accent=BLUE, value="—"):
    """Reusable number card. The value is filled by a callback."""
    return html.Div([
        html.Div(style={"width": "31px", "height": "4px", "background": accent,
                        "borderRadius": "8px", "marginBottom": "15px"}),
        html.Div(title, style={"fontSize": "12px", "fontWeight": "700",
                               "textTransform": "uppercase", "letterSpacing": "1px", "color": MUTED}),
        html.H3(id=value_id, children=value, style={"fontWeight": "800", "marginTop": "8px",
                                                    "marginBottom": "0", "fontSize": "29px"}),
    ], style=PANEL)


def chart_panel(title, subtitle, graph_id, height=315, controls=None, figure=None):
    """Reusable chart container: heading, description, optional controls, graph."""
    children = [
        html.H5(title, style={"fontWeight": "750", "fontSize": "17px", "marginBottom": "3px"}),
        html.P(subtitle, style={"color": MUTED, "fontSize": "12px", "marginBottom": "8px"}),
    ]
    if controls is not None:
        children.append(html.Div(controls, style={"marginBottom": "8px"}))
    graph_args = dict(id=graph_id, style={"height": f"{height}px"},
                      config={"displayModeBar": False, "responsive": True})
    if figure is not None:
        graph_args["figure"] = figure
    children.append(dcc.Graph(**graph_args))
    return html.Div(children, style=PANEL)


def kpi_row(cards):
    """Row of equal-width KPI cards. cards = [(title, id, accent), ...]; an optional 4th item is a fixed value."""
    return dbc.Row(
        [dbc.Col(metric_card(*card), xs=6, lg=True, className="mb-3") for card in cards]
    )


def filter_col(label, control, md=3):
    return dbc.Col([html.Label(label, className="fw-bold mb-2"), control], md=md, className="mb-3")


def filter_panel(columns):
    return html.Div(dbc.Row(columns, align="start"), style={**PANEL, "marginBottom": "18px", "height": "auto"})


def notes_panel(title, bullets, graph=None):
    """'Data notes' box: what was cleaned and what to be careful about."""
    notes = html.Div([
        html.H5(title, style={"fontWeight": "750", "fontSize": "17px", "marginBottom": "10px"}),
        html.Ul([html.Li(b) for b in bullets], className="notes-list"),
    ], style=PANEL)
    if graph is None:
        return dbc.Row([dbc.Col(notes, className="mb-3")])
    return dbc.Row([dbc.Col(notes, lg=7, className="mb-3"), dbc.Col(graph, lg=5, className="mb-3")])


def format_chart(fig):
    """One visual style shared by all Plotly Express figures."""
    fig.update_layout(
        template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
        font={"family": "Arial, sans-serif", "color": DARK, "size": 12},
        margin={"l": 25, "r": 20, "t": 18, "b": 25},
        legend={"orientation": "h", "y": -0.22, "x": 0, "title": None},
        colorway=[BLUE, TEAL, RED, AMBER, PURPLE],
    )
    fig.update_xaxes(showgrid=False, linecolor="#e3eaf2")
    fig.update_yaxes(gridcolor="#edf2f7", zeroline=False)
    return fig


def empty_fig(message="No data for the current filters"):
    """Friendly placeholder instead of an error when filters return nothing."""
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font={"size": 14, "color": MUTED})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return format_chart(fig)


def empty_outputs(n_kpis, n_figs):
    return tuple(["—"] * n_kpis + [empty_fig() for _ in range(n_figs)])


def fmt(value, pattern):
    """Format a number, or show a dash if it is missing."""
    return "—" if pd.isna(value) else pattern.format(value)


def age_marks(lo, hi, step=10):
    return {a: str(a) for a in range((lo // step + 1) * step, hi + 1, step)}


def completeness_fig():
    """Static chart: % of visits with a value, per PPMI measure (computed once)."""
    pct = (ppmi_df[list(PPMI_MEASURES)].notna().mean() * 100).rename(index=PPMI_MEASURES)
    comp = pct.sort_values().reset_index()
    comp.columns = ["measure", "pct"]
    fig = px.bar(comp, x="pct", y="measure", orientation="h", color_discrete_sequence=[BLUE],
                 text=comp["pct"].map(lambda v: f"{v:.0f}%"))
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, 115], title="% of visits with a value")
    fig.update_yaxes(title=None)
    return format_chart(fig)


# ============================================================
# 5. DASHBOARD LAYOUT (FOUR TABS)
# ============================================================
# ---- Tab 1: Voice telemonitoring -------------------------------------------
voice_tab = html.Div([
    filter_panel([
        filter_col("Sex", dcc.Dropdown(
            id="voice-sex", clearable=False, value="All",
            options=[{"label": "All patients", "value": "All"},
                     {"label": "Male", "value": "Male"}, {"label": "Female", "value": "Female"}]), md=2),
        filter_col("Age range", dcc.RangeSlider(
            id="voice-age", min=VOICE_AGE_MIN, max=VOICE_AGE_MAX, step=1,
            value=[VOICE_AGE_MIN, VOICE_AGE_MAX], marks=age_marks(VOICE_AGE_MIN, VOICE_AGE_MAX),
            tooltip={"placement": "bottom", "always_visible": False}), md=4),
        filter_col("Severity score", dcc.Dropdown(
            id="voice-target", clearable=False, value="total_UPDRS",
            options=[{"label": v, "value": k} for k, v in TARGET_LABELS.items()]), md=2),
        filter_col("Voice feature", dcc.Dropdown(
            id="voice-feature", clearable=False, value="PPE",
            options=[{"label": f, "value": f} for f in VOICE_FEATURES]), md=2),
        filter_col("Feature scale", dcc.RadioItems(
            id="voice-scale", value="linear",
            options=[{"label": "Linear", "value": "linear"}, {"label": "Log", "value": "log"}],
            labelStyle={"display": "inline-block", "marginRight": "14px"},
            inputStyle={"marginRight": "5px"}), md=2),
    ]),
    kpi_row([
        ("Patients", "voice-patients-kpi", BLUE),
        ("Recordings", "voice-records-kpi", TEAL),
        ("Average age", "voice-age-kpi", AMBER),
        ("Avg. motor UPDRS", "voice-motor-kpi", RED),
        ("Avg. total UPDRS", "voice-total-kpi", PURPLE),
    ]),
    dbc.Row([
        dbc.Col(chart_panel("Severity distribution", "Histogram of the selected UPDRS score, with box plot on top",
                            "voice-hist"), lg=5, className="mb-3"),
        dbc.Col(chart_panel("Voice feature vs. severity", "One dot per recording; dashed line = linear fit",
                            "voice-scatter"), lg=7, className="mb-3"),
    ]),
    dbc.Row([
        dbc.Col(chart_panel("Which voice features track severity?",
                            "Spearman correlation of every feature with the selected UPDRS score",
                            "voice-corr", height=380), lg=6, className="mb-3"),
        dbc.Col(chart_panel("Severity by age group", "Box plots split by sex", "voice-ageband", height=380),
                lg=6, className="mb-3"),
    ]),
    dbc.Row([
        dbc.Col(chart_panel("Average severity over the trial", "Mean score per 30-day window (windows with 20+ recordings)",
                            "voice-time"), lg=6, className="mb-3"),
        dbc.Col(chart_panel(
            "Single patient trajectory", "Pick a patient to follow motor and total UPDRS over time",
            "voice-trajectory",
            controls=dcc.Dropdown(
                id="voice-subject", clearable=False, value=int(voice_subjects["subject"].iloc[0]),
                options=[{"label": f"Patient {r.subject}  ·  {r.age} y  ·  {r.sex}", "value": int(r.subject)}
                         for r in voice_subjects.itertuples()])),
            lg=6, className="mb-3"),
    ]),
    notes_panel("Data notes", CLEANING_LOG["voice"]),
])

# ---- Tab 2: PPMI clinical visits -------------------------------------------
ppmi_tab = html.Div([
    filter_panel([
        filter_col("Cohort", dcc.Dropdown(
            id="ppmi-cohort", multi=True, value=COHORT_ORDER,
            options=[{"label": c, "value": c} for c in COHORT_ORDER]), md=4),
        filter_col("Sex", dcc.Dropdown(
            id="ppmi-sex", clearable=False, value="All",
            options=[{"label": "All", "value": "All"},
                     {"label": "Female", "value": "Female"}, {"label": "Male", "value": "Male"}]), md=2),
        filter_col("Age at visit", dcc.RangeSlider(
            id="ppmi-age", min=PPMI_AGE_MIN, max=PPMI_AGE_MAX, step=1,
            value=[PPMI_AGE_MIN, PPMI_AGE_MAX], marks=age_marks(PPMI_AGE_MIN, PPMI_AGE_MAX),
            tooltip={"placement": "bottom", "always_visible": False}), md=3),
        filter_col("Clinical measure", dcc.Dropdown(
            id="ppmi-measure", clearable=False, value="updrs3_score",
            options=[{"label": v, "value": k} for k, v in PPMI_MEASURES.items()]), md=3),
    ]),
    kpi_row([
        ("Participants", "ppmi-participants-kpi", BLUE),
        ("Visits", "ppmi-visits-kpi", TEAL),
        ("Median age at visit", "ppmi-age-kpi", AMBER),
        ("Mean MoCA", "ppmi-moca-kpi", RED),
        ("Mean UPDRS III", "ppmi-updrs-kpi", PURPLE),
    ]),
    dbc.Row([
        dbc.Col(chart_panel("Who is in the study?", "Participants by cohort and subgroup (box size = number of participants)",
                            "ppmi-treemap", height=340), lg=7, className="mb-3"),
        dbc.Col(chart_panel("Follow-up retention", "Participants seen in each year since baseline",
                            "ppmi-retention", height=340), lg=5, className="mb-3"),
    ]),
    dbc.Row([
        dbc.Col(chart_panel("Measure by cohort", "Distribution of the clinical measure chosen above",
                            "ppmi-box"), lg=6, className="mb-3"),
        dbc.Col(chart_panel("Progression over follow-up", "Mean value per year since baseline (cohort-years with 20+ visits)",
                            "ppmi-progress"), lg=6, className="mb-3"),
    ]),
    dbc.Row([
        dbc.Col(chart_panel("Hoehn & Yahr stage mix", "Share of visits per stage (Stage 0 = no PD signs)",
                            "ppmi-hy", height=340), lg=5, className="mb-3"),
        dbc.Col(chart_panel("How clinical measures relate", "Spearman correlation between measures, filtered visits",
                            "ppmi-heatmap", height=340), lg=7, className="mb-3"),
    ]),
    notes_panel("Data notes", CLEANING_LOG["ppmi"],
                graph=chart_panel("Data completeness", "Share of visits with a value, per measure",
                                  "ppmi-completeness", height=330, figure=completeness_fig())),
])

# ---- Tab 3: Cohort & enrollment --------------------------------------------
enroll_tab = html.Div([
    filter_panel([
        filter_col("Cohort", dcc.Dropdown(
            id="enroll-cohort", clearable=False, value="All",
            options=[{"label": "All cohorts", "value": "All"}] + [{"label": c, "value": c} for c in COHORT_ORDER]), md=3),
        filter_col("Enrollment status", dcc.Dropdown(
            id="enroll-status", clearable=False, value="All",
            options=[{"label": "All statuses", "value": "All"}] + [{"label": s, "value": s} for s in ENROLL_STATUS_ORDER]), md=3),
        filter_col("Age at enrollment", dcc.RangeSlider(
            id="enroll-age", min=ENROLL_AGE_MIN, max=ENROLL_AGE_MAX, step=1,
            value=[ENROLL_AGE_MIN, ENROLL_AGE_MAX], marks=age_marks(ENROLL_AGE_MIN, ENROLL_AGE_MAX),
            tooltip={"placement": "bottom", "always_visible": False}), md=6),
    ]),
    kpi_row([
        ("Participants", "enroll-participants-kpi", BLUE),
        ("Median enrollment age", "enroll-age-kpi", TEAL),
        ("Avg. visit records", "enroll-visits-kpi", AMBER),
        ("Enrolled online", "enroll-online-kpi", RED),
        ("Currently enrolled", "enroll-active-kpi", PURPLE),
    ]),
    dbc.Row([
        dbc.Col(chart_panel("Cohort mix", "Share of participants by cohort", "enroll-donut", height=330),
                lg=4, className="mb-3"),
        dbc.Col(chart_panel("Enrollment status by cohort", "Number of participants in each status",
                            "enroll-status-bar", height=330), lg=8, className="mb-3"),
    ]),
    dbc.Row([
        dbc.Col(chart_panel("Age at enrollment", "Histogram by cohort", "enroll-age-hist"), lg=6, className="mb-3"),
        dbc.Col(chart_panel("Enrollments per year", "Participants with an enrollment date, by cohort",
                            "enroll-year"), lg=6, className="mb-3"),
    ]),
    dbc.Row([
        dbc.Col(chart_panel("Enrollment pathways", "A participant can belong to more than one pathway",
                            "enroll-pathways", height=340), lg=4, className="mb-3"),
        dbc.Col(chart_panel("Sub-study participation", "Participants flagged in each sub-study",
                            "enroll-substudy", height=340), lg=4, className="mb-3"),
        dbc.Col(chart_panel("Follow-up depth", "Visit records per participant, by cohort",
                            "enroll-visits-box", height=340), lg=4, className="mb-3"),
    ]),
    notes_panel("Data notes", CLEANING_LOG["enroll"]),
])

# ---- Tab 4: Modeling --------------------------------------------------------
CLF_METRICS = {
    "test_roc_auc": "Test ROC-AUC", "test_f1": "Test F1", "test_accuracy": "Test accuracy",
    "test_recall": "Test recall", "test_precision": "Test precision", "cv_roc_auc": "Cross-validated ROC-AUC",
}
CLF_NAME_COLORS = {"Selected (best CV)": BLUE, "Other": "#c3d0e6"}
ACTUAL_COLORS = {"Healthy Control": TEAL, "Parkinson's Disease": RED}
AUDIT_COLORS = {"Split by patient (honest)": BLUE, "Random split (leaks)": RED}


def info_card(title, text, accent=BLUE):
    """Small static card used in the modeling protocol strip."""
    return html.Div([
        html.Div(style={"width": "31px", "height": "4px", "background": accent,
                        "borderRadius": "8px", "marginBottom": "13px"}),
        html.Div(title, style={"fontSize": "12px", "fontWeight": "700", "textTransform": "uppercase",
                               "letterSpacing": "1px", "color": MUTED}),
        html.P(text, style={"fontSize": "13px", "color": "#4b5b73", "margin": "8px 0 0"}),
    ], style=PANEL)


def summary_panel(title, paragraphs):
    return html.Div([
        html.H5(title, style={"fontWeight": "750", "fontSize": "17px", "marginBottom": "8px"}),
        *[html.P(p, style={"fontSize": "14px", "color": "#33435c", "marginBottom": "6px"}) for p in paragraphs],
    ], style={**PANEL, "height": "auto", "marginBottom": "18px", "borderLeft": f"5px solid {BLUE}"})


def table_panel(title, subtitle, df, best_name):
    """Leaderboard as a table; the selected model is highlighted."""
    table = dash_table.DataTable(
        data=df.to_dict("records"), columns=[{"name": c, "id": c} for c in df.columns],
        style_table={"overflowX": "auto"},
        style_header={"fontWeight": "700", "backgroundColor": "#f4f7fc", "border": "none", "color": DARK},
        style_cell={"padding": "8px 10px", "fontFamily": "Arial, sans-serif", "fontSize": "12px",
                    "border": "none", "borderBottom": "1px solid #edf2f7", "textAlign": "left"},
        style_data_conditional=[{"if": {"filter_query": f'{{Model}} = "{best_name}"'},
                                 "backgroundColor": "#e8f0ff", "fontWeight": "700"}],
    )
    return html.Div([
        html.H5(title, style={"fontWeight": "750", "fontSize": "17px", "marginBottom": "3px"}),
        html.P(subtitle, style={"color": MUTED, "fontSize": "12px", "marginBottom": "8px"}),
        table,
    ], style=PANEL)


def importance_fig(df, color, axis_title):
    d = df.assign(label=df["feature"].map(FEATURE_LABELS).fillna(df["feature"]))
    d = d.sort_values("importance").tail(12)
    fig = px.bar(d, x="importance", y="label", orientation="h", error_x="std",
                 color_discrete_sequence=[color], labels={"importance": axis_title, "label": ""})
    return format_chart(fig)


# ---- Predict tab: enter one visit, get the saved models' answers ----------------------
# (id, label, model column, min, max, step). SEX and cohort are drop-downs, handled separately.
PREDICT_FIELDS = [
    ("pred-age", "Age (years)", "age_at_visit", 18, 100, 1),
    ("pred-edu", "Education (years)", "EDUCYRS", 0, 30, 1),
    ("pred-bmi", "BMI", "BMI", 12, 60, 0.1),
    ("pred-moca", "MoCA cognition (0-30)", "moca", 0, 30, 1),
    ("pred-upsit", "UPSIT smell (0-40)", "upsit", 0, 40, 1),
    ("pred-gds", "GDS depression (0-15)", "gds", 0, 15, 1),
    ("pred-stai", "STAI anxiety (data: 39-154)", "stai", 20, 160, 1),
    ("pred-scopa", "SCOPA-AUT autonomic (0-69)", "scopa", 0, 69, 1),
    ("pred-ess", "ESS sleepiness (0-24)", "ess", 0, 24, 1),
    ("pred-rem", "RBDSQ REM sleep (0-13)", "rem", 0, 13, 1),
    ("pred-updrs1", "MDS-UPDRS I (0-52)", "updrs1_score", 0, 52, 1),
    ("pred-updrs2", "MDS-UPDRS II (0-52)", "updrs2_score", 0, 52, 1),
    ("pred-updrs3", "MDS-UPDRS III (0-132)", "updrs3_score", 0, 132, 1),
]
PREDICT_COLUMNS = [f[2] for f in PREDICT_FIELDS]
MIN_FILLED_INPUTS = 5  # the models were trained on visits with at least 5 measurements


def make_presets():
    """Typical (median) visit of the Healthy and Parkinson's cohorts, used as one-click examples."""
    presets = {}
    for key, cohort in [("healthy", "Healthy Control"), ("pd", "Parkinson's Disease")]:
        part = ppmi_df[ppmi_df["cohort"] == cohort]
        med = part[PREDICT_COLUMNS].median()
        presets[key] = [int(part["SEX"].mode().iloc[0]), cohort] + [
            None if pd.isna(med[c]) else round(float(med[c]), 1) for c in PREDICT_COLUMNS]
    return presets


def build_predict_tab():
    if not PREDICT_READY:
        return html.Div(html.Div([
            html.H5("The saved models could not be loaded", style={"fontWeight": "750"}),
            html.P("Run  python train_models.py  once (it rebuilds models/ for your scikit-learn version), "
                   "then restart the dashboard.", style={"color": MUTED, "marginBottom": 0}),
        ], style={**PANEL, "height": "auto"}))

    input_style = {"width": "100%", "padding": "7px 10px", "border": "1px solid #e0e7f0",
                   "borderRadius": "10px", "fontSize": "14px"}
    fields = dbc.Row([
        dbc.Col([html.Label(label, className="fw-bold mb-1", style={"fontSize": "13px"}),
                 dcc.Input(id=fid, type="number", min=lo, max=hi, step=step,
                           placeholder="empty = unknown", style=input_style)],
                md=6, lg=4, className="mb-3")
        for fid, label, _col, lo, hi, step in PREDICT_FIELDS
    ])
    form = html.Div([
        html.H5("Enter one clinic visit", style={"fontWeight": "750", "fontSize": "17px", "marginBottom": "3px"}),
        html.P("Leave a box empty if the value is unknown: the model fills it with the training median. "
               f"At least {MIN_FILLED_INPUTS} values are needed.", style={"color": MUTED, "fontSize": "12px"}),
        dbc.Row([
            dbc.Col([html.Label("Load an example", className="fw-bold mb-1", style={"fontSize": "13px"}),
                     dcc.Dropdown(id="pred-preset", clearable=False, value="empty", options=[
                         {"label": "Start empty", "value": "empty"},
                         {"label": "Typical Healthy Control visit (cohort medians)", "value": "healthy"},
                         {"label": "Typical Parkinson's visit (cohort medians)", "value": "pd"}])],
                    md=12, className="mb-3"),
            dbc.Col([html.Label("Sex (assumed 0 = Female, 1 = Male)", className="fw-bold mb-1", style={"fontSize": "13px"}),
                     dcc.Dropdown(id="pred-sex", placeholder="Unknown", options=[
                         {"label": "Female", "value": 0}, {"label": "Male", "value": 1}])],
                    md=6, className="mb-3"),
            dbc.Col([html.Label("Cohort (used only for the UPDRS III estimate)", className="fw-bold mb-1", style={"fontSize": "13px"}),
                     dcc.Dropdown(id="pred-cohort", clearable=False, value="Parkinson's Disease",
                                  options=[{"label": c, "value": c} for c in COHORT_ORDER])],
                    md=6, className="mb-3"),
        ]),
        fields,
        dbc.Button("Predict", id="pred-button", color="primary", n_clicks=0, className="mt-1"),
    ], style=PANEL)

    results = html.Div([
        html.Div(id="pred-clf-output", children=html.P(
            "Press Predict to see the answer.", style={"color": MUTED, "marginBottom": 0}),
            style={**PANEL, "height": "auto", "marginBottom": "18px"}),
        html.Div(id="pred-reg-output", children=html.P(
            "The UPDRS III estimate will appear here.", style={"color": MUTED, "marginBottom": 0}),
            style={**PANEL, "height": "auto", "marginBottom": "18px"}),
        html.Div([
            html.H5("How to read this", style={"fontWeight": "750", "fontSize": "15px"}),
            html.Ul([
                html.Li("Both answers come from the saved best models of this project, trained on PPMI research data."),
                html.Li("The classifier is only as sure as the inputs: with the UPDRS exams left empty it is much less reliable (see the feature-group chart)."),
                html.Li("This is a study tool. It is not a medical diagnosis and must not be used for clinical decisions."),
            ], className="notes-list"),
        ], style={**PANEL, "height": "auto"}),
    ])

    return html.Div([dbc.Row([
        dbc.Col(form, lg=7, className="mb-3"),
        dbc.Col(results, lg=5, className="mb-3"),
    ])])


def build_model_tab():
    if ARTIFACTS is None:
        return html.Div(html.Div([
            html.H5("Models have not been trained yet", style={"fontWeight": "750"}),
            html.P("Open a terminal in this folder and run:  python train_models.py  "
                   "(about 10-20 minutes, only once). Then restart the dashboard.",
                   style={"color": MUTED, "marginBottom": 0}),
        ], style={**PANEL, "height": "auto"}))

    meta, cm_, rm_, va_ = (ARTIFACTS["meta"], ARTIFACTS["meta"]["classification"],
                           ARTIFACTS["meta"]["regression"], ARTIFACTS["meta"]["voice_audit"])
    clf_board, reg_board = ARTIFACTS["clf_board"], ARTIFACTS["reg_board"]
    best_clf = clf_board.sort_values("cv_roc_auc", ascending=False).iloc[0]
    best_reg = reg_board.sort_values("cv_rmse").iloc[0]
    audit = ARTIFACTS["voice_audit"]
    reg_pred_col = model_col("pred", best_reg["Model"])
    pd_rows = ARTIFACTS["reg_preds"][ARTIFACTS["reg_preds"]["cohort"] == "Parkinson's Disease"]
    pd_r2 = r2_score(pd_rows["y_true"], pd_rows[reg_pred_col])
    pd_mae = mean_absolute_error(pd_rows["y_true"], pd_rows[reg_pred_col])
    honest = audit[audit["scheme"].str.startswith("Split")]
    leaky = audit[audit["scheme"].str.startswith("Random")]

    # ---------- protocol strip ----------
    protocol = dbc.Row([
        dbc.Col(info_card("Split by person", f"The same person has many visits, so whole people are held out. "
                          f"Classification: {cm_['n_train_people']:,} train / {cm_['n_test_people']:,} test people. "
                          "Nobody appears on both sides.", BLUE), md=6, lg=3, className="mb-3"),
        dbc.Col(info_card("Pick the model without the test set", "Every model is tuned with 5-fold cross-validation that "
                          "also keeps people together. The winner is the best CV score; the test set is used once at the end.",
                          TEAL), md=6, lg=3, className="mb-3"),
        dbc.Col(info_card("Pipelines, no peeking", "Median imputation and scaling are fitted inside each training fold. "
                          "Stacking was replaced by soft Voting because Stacking's inner folds ignore people.",
                          AMBER), md=6, lg=3, className="mb-3"),
        dbc.Col(info_card("Answer-giving columns removed", "Medication dose (LEDD), Hoehn & Yahr stage, total UPDRS "
                          "and DaTscan are not used as inputs (see the notes under each model).", RED),
                md=6, lg=3, className="mb-3"),
    ])

    # ---------- 4A classification ----------
    clf_summary = summary_panel(f"Best classifier: {best_clf['Model']}", [
        f"Chosen by cross-validated ROC-AUC ({best_clf['cv_roc_auc']:.3f}) on {cm_['n_train_people']:,} training people. "
        f"On {cm_['n_test_people']:,} people it has never seen ({cm_['n_test_visits']:,} visits) it reaches "
        f"ROC-AUC {best_clf['test_roc_auc']:.3f} (95% CI {cm_['test_auc_ci'][0]:.3f}-{cm_['test_auc_ci'][1]:.3f}) and "
        f"accuracy {best_clf['test_accuracy']:.1%} (95% CI {cm_['test_accuracy_ci'][0]:.1%}-{cm_['test_accuracy_ci'][1]:.1%}).",
        f"Why ROC-AUC and not accuracy? {cm_['baseline_accuracy']:.1%} of test visits are Parkinson's, so always answering "
        "'Parkinson's' already scores that much. ROC-AUC ignores the class imbalance; precision, recall and F1 are shown too.",
    ])
    clf_table = clf_board.rename(columns={
        "cv_roc_auc": "CV AUC", "test_roc_auc": "Test AUC", "test_accuracy": "Accuracy",
        "test_precision": "Precision", "test_recall": "Recall", "test_f1": "F1"})[
        ["Model", "CV AUC", "Test AUC", "Accuracy", "Precision", "Recall", "F1"]].round(3)
    abl = ARTIFACTS["clf_ablation"].copy()
    abl["status"] = np.where(abl["feature_set"].str.contains("not used"), "Not used", "Used")
    abl_fig = px.bar(abl, x="cv_roc_auc", y="feature_set", orientation="h", color="status",
                     color_discrete_map={"Used": BLUE, "Not used": "#c3d0e6"},
                     text=abl["cv_roc_auc"].map(lambda v: f"{v:.3f}"),
                     category_orders={"feature_set": abl["feature_set"].tolist()[::-1]},
                     labels={"cv_roc_auc": "Cross-validated ROC-AUC (0.5 = coin flip)", "feature_set": ""})
    abl_fig.update_traces(textposition="outside", cliponaxis=False)
    abl_fig.update_xaxes(range=[0.5, 1.04])
    abl_fig = format_chart(abl_fig)
    sub = ARTIFACTS["clf_subgroups"].copy()
    sub_fig = px.bar(sub, x="accuracy", y="group", orientation="h", color="dimension",
                     text=sub["accuracy"].map(lambda v: f"{v:.1%}"), hover_data=["n_visits"],
                     labels={"accuracy": "Accuracy (default threshold)", "group": "", "dimension": ""})
    sub_fig.update_traces(textposition="outside", cliponaxis=False)
    sub_fig.update_xaxes(range=[0, 1.1])
    sub_fig = format_chart(sub_fig)

    clf_tab = html.Div([
        clf_summary,
        filter_panel([
            filter_col("Decision threshold (probability of Parkinson's needed to say 'Parkinson's')", dcc.Slider(
                id="clf-threshold", min=0.05, max=0.95, step=0.05, value=0.5,
                marks={0.1: "0.1", 0.3: "0.3", 0.5: "0.5", 0.7: "0.7", 0.9: "0.9"},
                tooltip={"placement": "bottom", "always_visible": False}), md=7),
            filter_col("Compare models by", dcc.Dropdown(
                id="clf-metric", clearable=False, value="test_roc_auc",
                options=[{"label": v, "value": k} for k, v in CLF_METRICS.items()]), md=5),
        ]),
        kpi_row([
            ("Accuracy", "clf-accuracy-kpi", BLUE), ("Precision", "clf-precision-kpi", TEAL),
            ("Recall (sensitivity)", "clf-recall-kpi", AMBER), ("F1 score", "clf-f1-kpi", RED),
            ("ROC-AUC", "clf-auc-kpi", PURPLE),
        ]),
        dbc.Row([
            dbc.Col(chart_panel("Model leaderboard", "Selected model is blue; unseen test people unless a CV metric is chosen",
                                "clf-leaderboard", height=360), lg=6, className="mb-3"),
            dbc.Col(chart_panel("ROC curves", "All models on the test people; the dot is the chosen threshold",
                                "clf-roc", height=360), lg=6, className="mb-3"),
        ]),
        dbc.Row([
            dbc.Col(chart_panel("Confusion matrix", "Counts of test visits at the chosen threshold", "clf-confusion",
                                height=330), lg=5, className="mb-3"),
            dbc.Col(chart_panel("Predicted probabilities", "How confident the model is, split by the true class",
                                "clf-probs", height=330), lg=7, className="mb-3"),
        ]),
        dbc.Row([
            dbc.Col(chart_panel("What drives the prediction?", "Permutation importance on test people: ROC-AUC lost when a feature is shuffled",
                                "clf-importance", height=360,
                                figure=importance_fig(ARTIFACTS["clf_importance"], BLUE, "Drop in ROC-AUC when shuffled")),
                    lg=6, className="mb-3"),
            dbc.Col(chart_panel("Which feature groups matter?", "Same model, cross-validated on training people only",
                                "clf-ablation", height=360, figure=abl_fig), lg=6, className="mb-3"),
        ]),
        dbc.Row([
            dbc.Col(chart_panel("Fair for everyone?", "Test accuracy by sex, age group and visit type",
                                "clf-subgroups", height=360, figure=sub_fig), lg=5, className="mb-3"),
            dbc.Col(table_panel("All models in numbers", "Cross-validation on training people and one test evaluation",
                                clf_table, best_clf["Model"]), lg=7, className="mb-3"),
        ]),
        notes_panel("Model notes", [
            f"Question: is a visit from a Parkinson's patient or a healthy volunteer? {cm_['n_visits']:,} visits from {cm_['n_people']:,} people.",
            f"Inputs ({len(cm_['features'])}): age, sex, education, BMI, MoCA, UPSIT, GDS, STAI, SCOPA-AUT, ESS, RBDSQ and MDS-UPDRS I, II, III. Missing values are filled with the training median.",
            "Left out on purpose: LEDD (healthy people take no PD medication), Hoehn & Yahr stage (comes from the motor exam), total UPDRS (contains Part III), cohort subgroup and genetics (define the cohort) and DaTscan (a PPMI inclusion criterion, 47% missing, adds almost nothing).",
            "Read the result correctly: the UPDRS III motor exam is how doctors recognise Parkinson's, so a very high score is expected. Without any motor exam the model still reaches ROC-AUC about 0.85 (first bar of the feature-group chart).",
            "This is an exploratory study model for the PPMI data, not a clinical diagnostic tool.",
        ]),
    ])

    # ---------- 4B regression ----------
    reg_summary = summary_panel(f"Best regressor: {best_reg['Model']}", [
        f"Chosen by the lowest cross-validated RMSE ({best_reg['cv_rmse']:.2f} points) on {rm_['n_train_people']:,} training people. "
        f"On {rm_['n_test_people']:,} unseen people ({rm_['n_test_visits']:,} visits) the average error is "
        f"{best_reg['test_mae']:.2f} UPDRS III points (95% CI {rm_['test_mae_ci'][0]:.2f}-{rm_['test_mae_ci'][1]:.2f}) "
        f"and R2 is {best_reg['test_r2']:.3f} (95% CI {rm_['test_r2_ci'][0]:.3f}-{rm_['test_r2_ci'][1]:.3f}).",
        f"For comparison, always guessing the average score gives an error of {rm_['baseline_mae']:.2f} points.",
    ])
    rb = reg_board.melt(id_vars="Model", value_vars=["cv_rmse", "test_rmse"], var_name="Set", value_name="RMSE")
    rb["Set"] = rb["Set"].map({"cv_rmse": "Cross-validation (train people)", "test_rmse": "Test people"})
    rb_order = reg_board.sort_values("cv_rmse", ascending=False)["Model"].tolist()
    reg_lb_fig = px.bar(rb, x="RMSE", y="Model", color="Set", orientation="h", barmode="group",
                        color_discrete_map={"Cross-validation (train people)": "#c3d0e6", "Test people": BLUE},
                        category_orders={"Model": rb_order}, labels={"RMSE": "RMSE (UPDRS III points, lower is better)", "Model": ""})
    reg_lb_fig.add_vline(x=rm_["baseline_rmse"], line_dash="dash", line_color=RED,
                         annotation_text="Always guess the mean", annotation_position="top")
    reg_lb_fig = format_chart(reg_lb_fig)
    reg_table = reg_board.rename(columns={
        "cv_rmse": "CV RMSE", "test_mae": "Test MAE", "test_rmse": "Test RMSE", "test_r2": "Test R2"})[
        ["Model", "CV RMSE", "Test MAE", "Test RMSE", "Test R2"]].round(3)

    reg_tab = html.Div([
        reg_summary,
        filter_panel([
            filter_col("Cohort (test people)", dcc.Dropdown(
                id="reg-cohort", clearable=False, value="All",
                options=[{"label": "All cohorts", "value": "All"}] + [{"label": c, "value": c} for c in COHORT_ORDER]), md=4),
            filter_col("Model to inspect", dcc.Dropdown(
                id="reg-model", clearable=False, value=best_reg["Model"],
                options=[{"label": m, "value": m} for m in reg_board["Model"]]), md=4),
        ]),
        kpi_row([
            ("Mean abs. error", "reg-mae-kpi", BLUE), ("RMSE", "reg-rmse-kpi", TEAL), ("R2", "reg-r2-kpi", AMBER),
            ("Test visits", "reg-n-kpi", RED), ("Baseline MAE (guess mean)", "reg-base-kpi", PURPLE),
        ]),
        dbc.Row([
            dbc.Col(chart_panel("Model leaderboard", "RMSE in UPDRS III points; dashed line = always guessing the mean",
                                "reg-leaderboard", height=400, figure=reg_lb_fig), lg=6, className="mb-3"),
            dbc.Col(chart_panel("Actual vs. predicted", "One dot per test visit; dashed line = perfect prediction",
                                "reg-scatter", height=400), lg=6, className="mb-3"),
        ]),
        dbc.Row([
            dbc.Col(chart_panel("Prediction error", "Predicted minus actual score", "reg-resid"), lg=4, className="mb-3"),
            dbc.Col(chart_panel("Error by cohort", "Mean absolute error for the selected model", "reg-cohort-mae"),
                    lg=4, className="mb-3"),
            dbc.Col(chart_panel("What drives the estimate?", "Permutation importance: RMSE added when a feature is shuffled",
                                "reg-importance", figure=importance_fig(ARTIFACTS["reg_importance"], TEAL, "RMSE increase when shuffled (points)")),
                    lg=4, className="mb-3"),
        ]),
        dbc.Row([dbc.Col(table_panel("All models in numbers", "Cross-validation on training people and one test evaluation",
                                     reg_table, best_reg["Model"]), className="mb-3")]),
        notes_panel("Model notes", [
            f"Question: given a person's demographics, non-motor tests, UPDRS I and II and cohort, how high is the UPDRS III motor exam? {rm_['n_visits']:,} visits from {rm_['n_people']:,} people.",
            "Left out on purpose: Hoehn & Yahr stage (comes from the motor exam), total UPDRS (contains Part III) and LEDD (treatment).",
            "Cohort is used as an input because the diagnosis group is known at enrollment; this is why Parkinson's and healthy visits are separated well.",
            "Simple linear models are as good as the tree ensembles here, a sign that the signal is mostly linear and that the models are not overfitting.",
            f"Be careful with the headline R2: a large part of it comes from separating Parkinson's from healthy visits. Inside the Parkinson's group alone R2 is only {pd_r2:.2f} and the average error is {pd_mae:.1f} points.",
            "Use the model for group-level insight, not to replace the clinical exam.",
        ]),
    ])

    # ---------- 4C voice audit ----------
    audit_fig = px.bar(audit, x="model", y="r2", color="scheme", barmode="group", facet_col="feature_set",
                       color_discrete_map=AUDIT_COLORS, text_auto=".2f",
                       labels={"r2": "R2 (1 = perfect, below 0 = worse than guessing the mean)", "model": "", "scheme": ""})
    audit_fig.add_hline(y=0, line_color=DARK, line_width=1)
    audit_fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    audit_fig = format_chart(audit_fig)
    audit_tab = html.Div([
        summary_panel("Why there is no voice -> UPDRS model in this dashboard", [
            f"The voice file has {va_['n_recordings']:,} recordings from only {va_['n_patients']} patients. If recordings are split at random, "
            "the same patient is in both train and test, and a flexible model simply recognises the person: R2 looks like 0.9+.",
            "When whole patients are held out, as in real use, the same models cannot beat 'always guess the average'. "
            "We therefore report this audit instead of publishing a number we cannot defend.",
        ]),
        kpi_row([
            ("Best R2, split by patient", "audit-honest-kpi", BLUE, f"{honest['r2'].max():.2f}"),
            ("Best R2, random split", "audit-leaky-kpi", RED, f"{leaky['r2'].max():.2f}"),
            ("Patients", "audit-patients-kpi", TEAL, f"{va_['n_patients']}"),
            ("Baseline error (RMSE)", "audit-base-kpi", AMBER, f"{va_['baseline_rmse']:.1f}"),
        ]),
        dbc.Row([dbc.Col(chart_panel("Honest vs. leaky evaluation", "Predicting total UPDRS from voice (5-fold cross-validation)",
                                     "audit-chart", height=430, figure=audit_fig), className="mb-3")]),
        notes_panel("What to take from this", [
            "A high score is only meaningful if the test people were never seen in training. This is the single most common mistake in voice-based Parkinson's papers.",
            "Checked on the data: for every one of the 42 patients, UPDRS follows two straight lines over time (error below 0.001), i.e. it was interpolated between a few clinic visits. A model that merely recognises the patient can therefore reproduce it without using voice at all.",
            "Voice features may still be useful for tracking one person over time, but proving that needs many more patients.",
        ]),
    ])

    return html.Div([
        protocol,
        dcc.Tabs(id="model-subtabs", value="clf", className="dashboard-tabs", children=[
            dcc.Tab(label="Classify: Parkinson's vs. healthy", value="clf", children=clf_tab,
                    className="dashboard-tab", selected_className="dashboard-tab--selected"),
            dcc.Tab(label="Estimate: UPDRS III motor score", value="reg", children=reg_tab,
                    className="dashboard-tab", selected_className="dashboard-tab--selected"),
            dcc.Tab(label="Audit: voice data", value="audit", children=audit_tab,
                    className="dashboard-tab", selected_className="dashboard-tab--selected"),
            dcc.Tab(label="Predict: try a visit", value="predict", children=build_predict_tab(),
                    className="dashboard-tab", selected_className="dashboard-tab--selected"),
        ]),
    ])


model_tab = build_model_tab()


app.layout = html.Div([
    dbc.Container([
        html.Div([
            html.Div("ANALYTICS LAB  /  PARKINSON'S DISEASE", style={
                "fontSize": "12px", "letterSpacing": "2px", "fontWeight": "750",
                "color": "#bcd0ff", "marginBottom": "13px"}),
            html.H1("Parkinson's Disease Analytics Dashboard", style={
                "fontWeight": "800", "fontSize": "clamp(27px, 4vw, 40px)", "margin": "0 0 8px"}),
            html.P("Explore voice telemonitoring, PPMI clinical follow-up, cohort enrollment and leak-free models in one place.",
                   style={"color": "#d6e1f5", "fontSize": "15px", "margin": "0 0 19px"}),
            html.Span(
                f"{len(voice_df):,} voice recordings  •  {ppmi_df['PATNO'].nunique():,} PPMI participants  •  "
                f"{len(enroll_df):,} enrollment records  •  Interactive Plotly charts",
                style={"display": "inline-block", "background": "rgba(255,255,255,0.13)",
                       "padding": "9px 14px", "borderRadius": "100px", "fontSize": "12px"}),
        ], style=HERO),
        dcc.Tabs(
            id="dashboard-tabs", value="voice", className="dashboard-tabs", children=[
                dcc.Tab(label="01  Voice telemonitoring", value="voice", children=voice_tab,
                        className="dashboard-tab", selected_className="dashboard-tab--selected"),
                dcc.Tab(label="02  PPMI clinical visits", value="ppmi", children=ppmi_tab,
                        className="dashboard-tab", selected_className="dashboard-tab--selected"),
                dcc.Tab(label="03  Cohort & enrollment", value="enroll", children=enroll_tab,
                        className="dashboard-tab", selected_className="dashboard-tab--selected"),
                dcc.Tab(label="04  Modeling", value="model", children=model_tab,
                        className="dashboard-tab", selected_className="dashboard-tab--selected"),
            ],
        ),
        html.P("Exploratory analytics and models on research data. Not for clinical decision-making.",
               style={"color": "#94a3b8", "textAlign": "center", "fontSize": "12px", "marginTop": "22px"}),
    ], style={"maxWidth": "1260px"}, fluid=True),
], style=PAGE)


# ============================================================
# 6. CALLBACKS
# ============================================================
# ---- 6A. Tab 1: voice telemonitoring ----------------------------------------
@app.callback(
    Output("voice-patients-kpi", "children"),
    Output("voice-records-kpi", "children"),
    Output("voice-age-kpi", "children"),
    Output("voice-motor-kpi", "children"),
    Output("voice-total-kpi", "children"),
    Output("voice-hist", "figure"),
    Output("voice-scatter", "figure"),
    Output("voice-corr", "figure"),
    Output("voice-ageband", "figure"),
    Output("voice-time", "figure"),
    Input("voice-sex", "value"),
    Input("voice-age", "value"),
    Input("voice-target", "value"),
    Input("voice-feature", "value"),
    Input("voice-scale", "value"),
)
def update_voice(sex, age_range, target, feature, scale):
    d = voice_df[voice_df["age"].between(age_range[0], age_range[1])]
    if sex != "All":
        d = d[d["sex_label"] == sex]
    if len(d) < 5:
        return empty_outputs(5, 5)
    target_name = TARGET_LABELS[target]

    # KPIs
    kpis = (
        f"{d['subject'].nunique():,}", f"{len(d):,}", f"{d['age'].mean():.1f} y",
        f"{d['motor_UPDRS'].mean():.1f}", f"{d['total_UPDRS'].mean():.1f}",
    )

    # 1) severity distribution
    hist_fig = px.histogram(
        d, x=target, color="sex_label", nbins=30, marginal="box", barmode="overlay", opacity=0.75,
        color_discrete_map=SEX_COLORS, labels={target: target_name, "sex_label": "Sex"},
    )

    # 2) voice feature vs severity (+ simple linear fit)
    use_log = scale == "log" and bool((d[feature] > 0).all())
    scatter_fig = px.scatter(
        d, x=feature, y=target, color="sex_label", opacity=0.55, log_x=use_log,
        color_discrete_map=SEX_COLORS, hover_data=["subject", "age"],
        labels={target: target_name, "sex_label": "Sex"},
    )
    x_values = np.log10(d[feature]) if use_log else d[feature]
    if d[feature].nunique() > 2:
        slope, intercept = np.polyfit(x_values, d[target], 1)
        grid = np.linspace(x_values.min(), x_values.max(), 50)
        scatter_fig.add_scatter(
            x=10 ** grid if use_log else grid, y=slope * grid + intercept, mode="lines",
            name="Linear fit", line={"color": DARK, "width": 2, "dash": "dash"},
        )
    rho = d[feature].corr(d[target], method="spearman")
    scatter_fig.add_annotation(
        text=f"Spearman ρ = {fmt(rho, '{:.2f}')}", xref="paper", yref="paper", x=0.01, y=0.99,
        showarrow=False, font={"size": 13, "color": DARK}, bgcolor="rgba(255,255,255,0.85)",
    )

    # 3) correlation of every voice feature with the score
    corr = d[VOICE_FEATURES].corrwith(d[target], method="spearman").dropna().sort_values()
    corr_df = corr.rename("rho").rename_axis("feature").reset_index()
    corr_df["direction"] = np.where(corr_df["rho"] >= 0, "Higher feature = higher score", "Higher feature = lower score")
    corr_fig = px.bar(
        corr_df, x="rho", y="feature", orientation="h", color="direction",
        color_discrete_map={"Higher feature = higher score": RED, "Higher feature = lower score": BLUE},
        labels={"rho": "Spearman correlation", "feature": ""},
    )

    # 4) severity by age band
    band_fig = px.box(
        d, x="age_band", y=target, color="sex_label", color_discrete_map=SEX_COLORS,
        category_orders={"age_band": AGE_BANDS},
        labels={"age_band": "Age group", target: target_name, "sex_label": "Sex"},
    )

    # 5) mean severity per 30-day window
    t = d[d["test_time"] >= 0].copy()
    t["day_bin"] = (t["test_time"] // 30 * 30).astype(int)
    g = t.groupby(["day_bin", "sex_label"]).agg(mean_score=(target, "mean"), n=(target, "size")).reset_index()
    g = g[g["n"] >= MIN_GROUP_N]
    if g.empty:
        time_fig = empty_fig("Not enough recordings per time window")
    else:
        time_fig = px.line(
            g, x="day_bin", y="mean_score", color="sex_label", markers=True,
            color_discrete_map=SEX_COLORS,
            labels={"day_bin": "Days since recruitment (30-day windows)", "mean_score": f"Mean {target_name}", "sex_label": "Sex"},
        )
        time_fig = format_chart(time_fig)

    return (*kpis, format_chart(hist_fig), format_chart(scatter_fig), format_chart(corr_fig),
            format_chart(band_fig), time_fig)


@app.callback(Output("voice-trajectory", "figure"), Input("voice-subject", "value"))
def update_voice_trajectory(subject):
    s = voice_df[voice_df["subject"] == subject].sort_values("test_time")
    if s.empty:
        return empty_fig()
    long = s.melt(id_vars="test_time", value_vars=["motor_UPDRS", "total_UPDRS"],
                  var_name="score", value_name="UPDRS")
    long["score"] = long["score"].map(TARGET_LABELS)
    fig = px.line(
        long, x="test_time", y="UPDRS", color="score", markers=True,
        color_discrete_map={"Motor UPDRS": RED, "Total UPDRS": BLUE},
        labels={"test_time": "Days since recruitment", "score": "Score"},
    )
    fig.update_traces(marker={"size": 4})
    return format_chart(fig)


# ---- 6B. Tab 2: PPMI clinical visits ----------------------------------------
@app.callback(
    Output("ppmi-participants-kpi", "children"),
    Output("ppmi-visits-kpi", "children"),
    Output("ppmi-age-kpi", "children"),
    Output("ppmi-moca-kpi", "children"),
    Output("ppmi-updrs-kpi", "children"),
    Output("ppmi-treemap", "figure"),
    Output("ppmi-retention", "figure"),
    Output("ppmi-box", "figure"),
    Output("ppmi-progress", "figure"),
    Output("ppmi-hy", "figure"),
    Output("ppmi-heatmap", "figure"),
    Input("ppmi-cohort", "value"),
    Input("ppmi-sex", "value"),
    Input("ppmi-age", "value"),
    Input("ppmi-measure", "value"),
)
def update_ppmi(cohorts, sex, age_range, measure):
    d = ppmi_df[ppmi_df["age_at_visit"].between(age_range[0], age_range[1])]
    d = d[d["cohort"].isin(cohorts or [])]
    if sex != "All":
        d = d[d["sex_label"] == sex]
    if d.empty:
        return empty_outputs(5, 6)
    measure_name = PPMI_MEASURES[measure]

    kpis = (
        f"{d['PATNO'].nunique():,}", f"{len(d):,}", fmt(d["age_at_visit"].median(), "{:.1f} y"),
        fmt(d["moca"].mean(), "{:.1f}"), fmt(d["updrs3_score"].mean(), "{:.1f}"),
    )

    # 1) cohort -> subgroup treemap (unique participants)
    sub = d.groupby(["cohort", "subgroup"])["PATNO"].nunique().reset_index(name="participants")
    tree_fig = px.treemap(sub, path=["cohort", "subgroup"], values="participants",
                          color="cohort", color_discrete_map=COHORT_COLORS)
    tree_fig.update_traces(textinfo="label+value")

    # 2) retention: unique participants per year since baseline
    ret = (d[d["YEAR"] <= MAX_YEARS_SHOWN].groupby(["YEAR", "cohort"])["PATNO"]
           .nunique().reset_index(name="participants"))
    ret_fig = px.bar(
        ret, x="YEAR", y="participants", color="cohort", color_discrete_map=COHORT_COLORS,
        category_orders={"cohort": COHORT_ORDER},
        labels={"YEAR": "Years since baseline", "participants": "Participants", "cohort": "Cohort"},
    )
    ret_fig.update_xaxes(dtick=1)

    # 3) distribution of the chosen measure by cohort
    m = d.dropna(subset=[measure])
    if m.empty:
        box_fig = empty_fig("This measure has no values for the current filters")
        prog_fig = empty_fig("This measure has no values for the current filters")
    else:
        box_fig = px.box(
            m, x="cohort", y=measure, color="cohort", points=False,
            color_discrete_map=COHORT_COLORS, category_orders={"cohort": COHORT_ORDER},
            labels={"cohort": "", measure: measure_name},
        )
        box_fig.update_layout(showlegend=False)
        box_fig = format_chart(box_fig)

        # 4) progression: mean per year since baseline, only well-populated points
        prog = (m[m["YEAR"] <= MAX_YEARS_SHOWN].groupby(["cohort", "YEAR"])
                .agg(mean_value=(measure, "mean"), n=(measure, "size")).reset_index())
        prog = prog[prog["n"] >= MIN_GROUP_N]
        if prog.empty:
            prog_fig = empty_fig("Not enough visits per year to draw a trend")
        else:
            prog_fig = px.line(
                prog, x="YEAR", y="mean_value", color="cohort", markers=True,
                color_discrete_map=COHORT_COLORS, category_orders={"cohort": COHORT_ORDER},
                hover_data=["n"],
                labels={"YEAR": "Years since baseline", "mean_value": f"Mean {measure_name}", "cohort": "Cohort"},
            )
            prog_fig.update_xaxes(dtick=1)
            prog_fig = format_chart(prog_fig)

    # 5) Hoehn & Yahr stage mix per cohort (% of visits)
    hy = d.dropna(subset=["hy_label"])
    if hy.empty:
        hy_fig = empty_fig("No Hoehn & Yahr data for the current filters")
    else:
        hy_fig = px.histogram(
            hy, x="cohort", color="hy_label", barnorm="percent",
            color_discrete_map=HY_COLORS, category_orders={"cohort": COHORT_ORDER, "hy_label": list(HY_COLORS)},
            labels={"cohort": "", "hy_label": "Stage"},
        )
        hy_fig.update_yaxes(title="% of visits")

    # 6) correlation heat-map between clinical measures
    cols = list(PPMI_SHORT)
    corr = d[cols].rename(columns=PPMI_SHORT).corr(method="spearman", min_periods=30)
    heat_fig = px.imshow(
        corr, text_auto=".2f", aspect="auto", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
    )
    heat_fig.update_layout(coloraxis_showscale=False)
    heat_fig.update_xaxes(showgrid=False)
    heat_fig.update_yaxes(showgrid=False)

    return (*kpis, format_chart(tree_fig), format_chart(ret_fig), box_fig, prog_fig,
            format_chart(hy_fig), format_chart(heat_fig))


# ---- 6C. Tab 3: cohort & enrollment -----------------------------------------
@app.callback(
    Output("enroll-participants-kpi", "children"),
    Output("enroll-age-kpi", "children"),
    Output("enroll-visits-kpi", "children"),
    Output("enroll-online-kpi", "children"),
    Output("enroll-active-kpi", "children"),
    Output("enroll-donut", "figure"),
    Output("enroll-status-bar", "figure"),
    Output("enroll-age-hist", "figure"),
    Output("enroll-year", "figure"),
    Output("enroll-pathways", "figure"),
    Output("enroll-substudy", "figure"),
    Output("enroll-visits-box", "figure"),
    Input("enroll-cohort", "value"),
    Input("enroll-status", "value"),
    Input("enroll-age", "value"),
)
def update_enroll(cohort, status, age_range):
    d = enroll_df[enroll_df["ENROLL_AGE"].between(age_range[0], age_range[1])]
    if cohort != "All":
        d = d[d["cohort"] == cohort]
    if status != "All":
        d = d[d["ENROLL_STATUS"] == status]
    if d.empty:
        return empty_outputs(5, 7)

    kpis = (
        f"{len(d):,}", fmt(d["ENROLL_AGE"].median(), "{:.1f} y"),
        fmt(d["visit_records"].mean(), "{:.1f}"), f"{d['online'].mean():.1%}",
        f"{(d['ENROLL_STATUS'] == 'Enrolled').mean():.1%}",
    )

    # 1) cohort share
    donut_fig = px.pie(d, names="cohort", hole=0.58, color="cohort", color_discrete_map=COHORT_COLORS,
                       category_orders={"cohort": COHORT_ORDER})
    donut_fig.update_traces(textinfo="percent", textposition="outside")

    # 2) status by cohort
    stat = d.groupby(["ENROLL_STATUS", "cohort"]).size().reset_index(name="participants")
    status_fig = px.bar(
        stat, y="ENROLL_STATUS", x="participants", color="cohort", orientation="h",
        color_discrete_map=COHORT_COLORS, category_orders={"ENROLL_STATUS": ENROLL_STATUS_ORDER[::-1], "cohort": COHORT_ORDER},
        labels={"ENROLL_STATUS": "", "participants": "Participants", "cohort": "Cohort"},
    )

    # 3) age at enrollment
    age_fig = px.histogram(
        d, x="ENROLL_AGE", color="cohort", nbins=30, barmode="overlay", opacity=0.65,
        color_discrete_map=COHORT_COLORS, category_orders={"cohort": COHORT_ORDER},
        labels={"ENROLL_AGE": "Age at enrollment", "cohort": "Cohort"},
    )
    age_fig.update_yaxes(title="Participants")

    # 4) enrollments per year (only participants that have a date)
    dated = d.dropna(subset=["enroll_year"]).copy()
    if dated.empty:
        year_fig = empty_fig("No enrollment dates for the current filters")
    else:
        dated["enroll_year"] = dated["enroll_year"].astype(int)
        yearly = dated.groupby(["enroll_year", "cohort"]).size().reset_index(name="participants")
        year_fig = px.bar(
            yearly, x="enroll_year", y="participants", color="cohort",
            color_discrete_map=COHORT_COLORS, category_orders={"cohort": COHORT_ORDER},
            labels={"enroll_year": "Enrollment year", "participants": "Participants", "cohort": "Cohort"},
        )
        year_fig = format_chart(year_fig)

    # 5) + 6) pathway and sub-study flag counts
    def flag_chart(flags, color):
        counts = pd.DataFrame({
            "label": list(flags.values()),
            "participants": [int(d[col].sum()) for col in flags],
        })
        counts = counts[counts["participants"] > 0].sort_values("participants")
        if counts.empty:
            return empty_fig("No participants flagged")
        fig = px.bar(counts, x="participants", y="label", orientation="h", text="participants",
                     color_discrete_sequence=[color], labels={"label": "", "participants": "Participants"})
        fig.update_traces(textposition="outside", cliponaxis=False)
        return format_chart(fig)

    # 7) visit records per participant
    visits_fig = px.box(
        d, x="cohort", y="visit_records", color="cohort", points=False,
        color_discrete_map=COHORT_COLORS, category_orders={"cohort": COHORT_ORDER},
        labels={"cohort": "", "visit_records": "Visit records per participant"},
    )
    visits_fig.update_layout(showlegend=False)

    return (*kpis, format_chart(donut_fig), format_chart(status_fig), format_chart(age_fig), year_fig,
            flag_chart(ENRL_FLAGS, BLUE), flag_chart(STUDY_FLAGS, TEAL), format_chart(visits_fig))


# ---- 6D. Tab 4: modeling (only registered when train_models.py has been run) --------
if ARTIFACTS is not None:

    @app.callback(
        Output("clf-accuracy-kpi", "children"),
        Output("clf-precision-kpi", "children"),
        Output("clf-recall-kpi", "children"),
        Output("clf-f1-kpi", "children"),
        Output("clf-auc-kpi", "children"),
        Output("clf-leaderboard", "figure"),
        Output("clf-roc", "figure"),
        Output("clf-confusion", "figure"),
        Output("clf-probs", "figure"),
        Input("clf-threshold", "value"),
        Input("clf-metric", "value"),
    )
    def update_classification(threshold, metric):
        scores = ARTIFACTS["clf_scores"]
        meta = ARTIFACTS["meta"]["classification"]
        board = ARTIFACTS["clf_board"].copy()
        y = scores["y_true"].to_numpy()
        prob = scores["threshold_prob"].to_numpy()

        # metrics at the chosen threshold (the model itself does not change, only the cut-off)
        pred = (prob >= threshold).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        accuracy = (tp + tn) / len(y)
        precision = tp / (tp + fp) if (tp + fp) else np.nan
        recall = tp / (tp + fn) if (tp + fn) else np.nan
        f1 = 2 * precision * recall / (precision + recall) if (tp and precision + recall) else np.nan
        auc = roc_auc_score(y, prob)
        kpis = (f"{accuracy:.1%}", fmt(precision, "{:.1%}"), fmt(recall, "{:.1%}"),
                fmt(f1, "{:.1%}"), f"{auc:.3f}")

        # 1) leaderboard for the chosen metric
        board["Role"] = np.where(board["Model"] == meta["best_model"], "Selected (best CV)", "Other")
        board = board.sort_values(metric)
        lb_fig = px.bar(
            board, x=metric, y="Model", orientation="h", color="Role", color_discrete_map=CLF_NAME_COLORS,
            text=board[metric].map(lambda v: f"{v:.3f}"), labels={metric: CLF_METRICS[metric], "Model": ""},
        )
        lb_fig.update_traces(textposition="outside", cliponaxis=False)
        lb_fig.update_xaxes(range=[0, 1.12])
        lb_fig.update_layout(showlegend=False)

        # 2) ROC curves of every model + the chosen threshold
        roc_fig = go.Figure()
        for model_name in ARTIFACTS["clf_board"]["Model"]:
            col = model_col("score", model_name)
            if col not in scores:
                continue
            fpr, tpr, _ = roc_curve(y, scores[col])
            is_best = model_name == meta["best_model"]
            roc_fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines", name=model_name if is_best else model_name,
                showlegend=is_best, hoverinfo="name",
                line={"color": BLUE if is_best else "#c3d0e6", "width": 3.5 if is_best else 1.3}))
        roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Coin flip", hoverinfo="skip",
                                     line={"color": MUTED, "dash": "dash", "width": 1}, showlegend=False))
        spec_gap = fp / (fp + tn) if (fp + tn) else np.nan
        roc_fig.add_trace(go.Scatter(
            x=[spec_gap], y=[recall], mode="markers", name="Chosen threshold",
            marker={"size": 12, "color": RED, "line": {"width": 2, "color": "white"}}))
        roc_fig.update_xaxes(title="False positive rate (healthy called Parkinson's)", range=[0, 1])
        roc_fig.update_yaxes(title="True positive rate (recall)", range=[0, 1.02])

        # 3) confusion matrix
        labels = ["Healthy Control", "Parkinson's Disease"]
        cm_fig = px.imshow(
            np.array([[tn, fp], [fn, tp]]), x=labels, y=labels, text_auto=True, aspect="auto",
            color_continuous_scale=[[0, "#eef3fb"], [1, BLUE]],
            labels={"x": "Predicted", "y": "Actual", "color": "Visits"},
        )
        cm_fig.update_layout(coloraxis_showscale=False)
        cm_fig.update_xaxes(showgrid=False)
        cm_fig.update_yaxes(showgrid=False)

        # 4) probability distribution by true class
        prob_df = pd.DataFrame({"prob": prob, "Actual": np.where(y == 1, "Parkinson's Disease", "Healthy Control")})
        prob_fig = px.histogram(
            prob_df, x="prob", color="Actual", nbins=40, barmode="overlay", opacity=0.7,
            color_discrete_map=ACTUAL_COLORS, labels={"prob": "Predicted probability of Parkinson's"},
        )
        prob_fig.add_vline(x=threshold, line_dash="dash", line_color=DARK)
        prob_fig.update_yaxes(title="Test visits")
        prob_fig.update_xaxes(range=[0, 1])

        return (*kpis, format_chart(lb_fig), format_chart(roc_fig), format_chart(cm_fig), format_chart(prob_fig))

    @app.callback(
        Output("reg-mae-kpi", "children"),
        Output("reg-rmse-kpi", "children"),
        Output("reg-r2-kpi", "children"),
        Output("reg-n-kpi", "children"),
        Output("reg-base-kpi", "children"),
        Output("reg-scatter", "figure"),
        Output("reg-resid", "figure"),
        Output("reg-cohort-mae", "figure"),
        Input("reg-cohort", "value"),
        Input("reg-model", "value"),
    )
    def update_regression(cohort, model_name):
        preds = ARTIFACTS["reg_preds"]
        meta = ARTIFACTS["meta"]["regression"]
        col = model_col("pred", model_name)
        if col not in preds.columns:
            return empty_outputs(5, 3)
        d = preds if cohort == "All" else preds[preds["cohort"] == cohort]
        if len(d) < 10:
            return empty_outputs(5, 3)

        y_true, y_pred = d["y_true"], d[col]
        kpis = (
            f"{mean_absolute_error(y_true, y_pred):.2f}",
            f"{mean_squared_error(y_true, y_pred) ** 0.5:.2f}",
            fmt(r2_score(y_true, y_pred), "{:.3f}"), f"{len(d):,}", f"{meta['baseline_mae']:.2f}",
        )

        # 1) actual vs predicted
        plot_df = pd.DataFrame({"Actual": y_true.to_numpy(), "Predicted": y_pred.to_numpy(), "cohort": d["cohort"].to_numpy()})
        scatter_fig = px.scatter(
            plot_df, x="Actual", y="Predicted", color="cohort", opacity=0.5,
            color_discrete_map=COHORT_COLORS, category_orders={"cohort": COHORT_ORDER},
            labels={"Actual": "Actual UPDRS III", "Predicted": "Predicted UPDRS III", "cohort": "Cohort"},
        )
        top = float(max(plot_df["Actual"].max(), plot_df["Predicted"].max()))
        scatter_fig.add_scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect prediction",
                                line={"color": DARK, "dash": "dash", "width": 1.5})

        # 2) error distribution
        err_df = pd.DataFrame({"Error": (y_pred - y_true).to_numpy(), "cohort": d["cohort"].to_numpy()})
        resid_fig = px.histogram(
            err_df, x="Error", color="cohort", nbins=40, barmode="overlay", opacity=0.65,
            color_discrete_map=COHORT_COLORS, category_orders={"cohort": COHORT_ORDER},
            labels={"Error": "Predicted - actual (points)", "cohort": "Cohort"},
        )
        resid_fig.add_vline(x=0, line_dash="dash", line_color=DARK)
        resid_fig.update_yaxes(title="Test visits")

        # 3) mean absolute error by cohort (all test people, selected model)
        by_cohort = (preds.assign(abs_err=(preds[col] - preds["y_true"]).abs())
                     .groupby("cohort")["abs_err"].mean().reset_index(name="MAE"))
        cohort_fig = px.bar(
            by_cohort, x="cohort", y="MAE", color="cohort", color_discrete_map=COHORT_COLORS,
            category_orders={"cohort": COHORT_ORDER}, text=by_cohort["MAE"].map(lambda v: f"{v:.1f}"),
            labels={"cohort": "", "MAE": "Mean absolute error (points)"},
        )
        cohort_fig.update_traces(textposition="outside", cliponaxis=False)
        cohort_fig.update_layout(showlegend=False)

        return (*kpis, format_chart(scatter_fig), format_chart(resid_fig), format_chart(cohort_fig))


# ---- 6E. Tab 4: predict a single visit ------------------------------------------
if PREDICT_READY:
    PRESETS = make_presets()
    COHORT_DUMMY = {c: "cohort_" + c.lower().replace("'", "").replace(" ", "_") for c in COHORT_ORDER}

    @app.callback(
        Output("pred-sex", "value"),
        Output("pred-cohort", "value"),
        *[Output(fid, "value") for fid, *_ in PREDICT_FIELDS],
        Input("pred-preset", "value"),
    )
    def load_preset(preset):
        if preset in PRESETS:
            return tuple(PRESETS[preset])
        return tuple([None, "Parkinson's Disease"] + [None] * len(PREDICT_FIELDS))

    @app.callback(
        Output("pred-clf-output", "children"),
        Output("pred-reg-output", "children"),
        Input("pred-button", "n_clicks"),
        State("pred-sex", "value"),
        State("pred-cohort", "value"),
        *[State(fid, "value") for fid, *_ in PREDICT_FIELDS],
    )
    def run_prediction(n_clicks, sex, cohort, *values):
        meta = ARTIFACTS["meta"]
        prompt = html.P("Press Predict to see the answer.", style={"color": MUTED, "marginBottom": 0})
        if not n_clicks:
            return prompt, html.P("The UPDRS III estimate will appear here.", style={"color": MUTED, "marginBottom": 0})

        # empty box -> NaN (the Pipeline's imputer fills it with the training median)
        row = {col: (np.nan if v is None or v == "" else float(v)) for col, v in zip(PREDICT_COLUMNS, values)}
        row["SEX"] = np.nan if sex is None else float(sex)
        filled = sum(not np.isnan(v) for v in row.values())
        if filled < MIN_FILLED_INPUTS:
            warn = html.P(f"Please fill at least {MIN_FILLED_INPUTS} values (you entered {filled}).",
                          style={"color": RED, "fontWeight": "650", "marginBottom": 0})
            return warn, ""

        # 1) classifier: probability of Parkinson's
        clf_cols = meta["classification"]["features"]
        prob = float(CLF_MODEL.predict_proba(pd.DataFrame([{c: row.get(c, np.nan) for c in clf_cols}]))[0, 1])
        is_pd = prob >= 0.5
        color = RED if is_pd else TEAL
        blank = [label for _fid, label, col, *_ in PREDICT_FIELDS if np.isnan(row[col]) and col in clf_cols]
        clf_children = [
            html.Div("Classifier: Parkinson's vs. healthy", style={
                "fontSize": "12px", "fontWeight": "700", "textTransform": "uppercase", "letterSpacing": "1px", "color": MUTED}),
            html.H2(f"{prob:.1%}", style={"fontWeight": "800", "color": color, "margin": "8px 0 0"}),
            html.Div("probability of Parkinson's", style={"color": MUTED, "fontSize": "13px", "marginBottom": "10px"}),
            html.Div(html.Div(style={"width": f"{prob * 100:.1f}%", "height": "100%", "background": color, "borderRadius": "8px"}),
                     style={"height": "10px", "background": "#edf2f7", "borderRadius": "8px", "marginBottom": "12px"}),
            html.P(f"Closest class: {'Parkinson' + chr(39) + 's Disease' if is_pd else 'Healthy Control'} (cut-off 50%).",
                   style={"fontWeight": "650", "marginBottom": "6px"}),
        ]
        if blank:
            clf_children.append(html.P(f"Left empty (filled with the median): {', '.join(blank)}.",
                                       style={"color": MUTED, "fontSize": "12px", "marginBottom": 0}))

        # 2) regressor: estimated UPDRS III (needs the cohort dummies, never UPDRS III itself)
        reg_cols = meta["regression"]["features"]
        reg_row = {c: row.get(c, np.nan) for c in reg_cols if not c.startswith("cohort_")}
        reg_row.update({c: float(c == COHORT_DUMMY[cohort]) for c in reg_cols if c.startswith("cohort_")})
        estimate = float(np.clip(REG_MODEL.predict(pd.DataFrame([reg_row], columns=reg_cols))[0], 0, 132))
        mae = float(ARTIFACTS["reg_board"].sort_values("cv_rmse").iloc[0]["test_mae"])
        reg_children = [
            html.Div("Estimate: MDS-UPDRS III motor score", style={
                "fontSize": "12px", "fontWeight": "700", "textTransform": "uppercase", "letterSpacing": "1px", "color": MUTED}),
            html.H2(f"{estimate:.1f}", style={"fontWeight": "800", "color": BLUE, "margin": "8px 0 0"}),
            html.Div("points on a 0-132 scale", style={"color": MUTED, "fontSize": "13px", "marginBottom": "10px"}),
            html.P(f"Typical error on unseen people: about {mae:.1f} points. Cohort used: {cohort}.",
                   style={"fontSize": "13px", "marginBottom": "6px"}),
        ]
        if not np.isnan(row["updrs3_score"]):
            gap = estimate - row["updrs3_score"]
            reg_children.append(html.P(
                f"You entered UPDRS III = {row['updrs3_score']:.0f}; the estimate is {abs(gap):.1f} points "
                f"{'higher' if gap > 0 else 'lower'}. The estimate itself never uses that value.",
                style={"color": MUTED, "fontSize": "12px", "marginBottom": 0}))
        return clf_children, reg_children


# ============================================================
# 7. RUN THE APP
# ============================================================
if __name__ == "__main__":
    app.run(debug=True, port=8050)
