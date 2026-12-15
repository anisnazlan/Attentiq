"""Shared code: settings, look, model loading, checking, predicting and saving."""
import os
import pickle
import html
import numpy as np
import pandas as pd
import streamlit as st
from shap_exact import exact_shap

# ---------- Settings (change these if your files are elsewhere) ----------
MODEL_FILE = "models/model.pkl"        # your saved SVM
SCALER_FILE = "models/scaler.pkl"      # your saved Min-Max scaler
SAVE_FILE = "predictions.csv"          # the file Power BI reads
SHAP_FILE = "shap_students.csv"        # SHAP values for the uploaded students (Power BI reads this too)
BACKGROUND_FILE = "models/background.csv"   # 100 scaled training students (made by the notebook cell)
TABLE_FILE = "models/shap_table.csv"        # probability table of the SVM (made by the notebook cell)
EDUCATOR_PASSWORD = "attentiq"         # prototype password - change it
DASHBOARD_URL = ""                     # web link to a published dashboard (leave empty if you don't have one)
DASHBOARD_FILE = r""                   # OR the full path of your .pbix file, e.g. r"C:\Users\you\Documents\AttentiQ.pbix"

# The 10 features, in the SAME order as training. Do not change the order.
FEATURES = ["age", "study_hours_per_day", "sleep_hours", "phone_usage_hours",
            "social_media_hours", "youtube_hours", "gaming_hours",
            "exercise_minutes", "assignments_completed", "attendance_percentage"]

# Allowed range for each feature when checking an uploaded file
RANGES = {"age": (15, 60), "study_hours_per_day": (0, 24), "sleep_hours": (0, 24),
          "phone_usage_hours": (0, 24), "social_media_hours": (0, 24),
          "youtube_hours": (0, 24), "gaming_hours": (0, 24),
          "exercise_minutes": (0, 600), "assignments_completed": (0, 100),
          "attendance_percentage": (0, 100)}

SHAP_COLUMNS = ["student_id"] + FEATURES + ["SHAP_" + f for f in FEATURES] + ["Predicted_Risk"]
SOURCE_NAME = "Questionnaire"          # every uploaded row is marked with this, so Power BI can filter it
SAVED_COLUMNS = ["student_id"] + FEATURES + ["Actual_Risk", "Predicted_Risk", "At_Risk_Probability", "Source"]

# Colours (dark text on light backgrounds, so it is readable in light AND dark mode)
INK = "#2a1b45"        # main text
PURPLE = "#7b1fa2"     # labels
SOFT = "#f6eefc"       # light purple boxes


# ---------- Look and feel (pink-to-purple theme) ----------
def apply_theme():
    st.markdown("""
    <style>
    :root, html, body { color-scheme: light; }
    .stApp { background: linear-gradient(160deg, #fde4ef 0%, #e9d8fb 55%, #c9b2f5 100%); }
    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"], [data-testid="stSidebarNav"], [data-testid="collapsedControl"] { display: none; }

    /* the white card, and ALL text inside it in dark ink */
    div.block-container {
        max-width: 700px; background: #ffffff; border-radius: 28px;
        padding: 2.2rem 2.2rem 2.5rem 2.2rem; margin-top: 2rem;
        box-shadow: 0 10px 30px rgba(120, 60, 180, 0.18);
    }
    div.block-container, div.block-container p, div.block-container li,
    div.block-container span, div.block-container small,
    div.block-container h1, div.block-container h2, div.block-container h3,
    div[data-testid="stMarkdownContainer"], div[data-testid="stMarkdownContainer"] * { color: #2a1b45; }
    h1 { text-align: center; font-size: 1.9rem !important; }
    .subtitle { color: #6b5b84 !important; text-align: center; margin-top: -0.6rem; margin-bottom: 1.4rem; }

    /* labels */
    label, label p, label span, div[data-testid="stWidgetLabel"] * { color: #7b1fa2 !important; font-weight: 600; }

    /* text and password boxes */
    [data-baseweb="input"], [data-baseweb="input"] > div, [data-baseweb="base-input"],
    [data-baseweb="input"] input, [data-baseweb="base-input"] input {
        background: #f6eefc !important; background-color: #f6eefc !important;
        color: #2a1b45 !important; -webkit-text-fill-color: #2a1b45 !important; }
    [data-baseweb="input"] { border-radius: 14px; border: 1px solid #d9c6f3 !important; }
    [data-baseweb="input"] svg, [data-baseweb="input"] button svg { fill: #7b1fa2 !important; color: #7b1fa2 !important; }
    [data-baseweb="input"] button { background: transparent !important; }

    /* hide Streamlit's own top-right toolbar (Deploy button) */
    [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }

    /* file upload box */
    [data-testid="stFileUploaderDropzone"] { background: #f6eefc !important; border-radius: 16px; border: 1px dashed #b79cf2; }
    [data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploader"] small,
    [data-testid="stFileUploaderFile"] * { color: #4a148c !important; }
    [data-testid="stFileUploaderDropzone"] button { background: #ffffff !important; border: 1px solid #b79cf2 !important; }
    [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] > div,
    [data-testid="stFileUploaderDropzone"] section, [data-testid="stFileUploaderDropzone"] > div {
        background: #ffffff !important; background-color: #ffffff !important; border-radius: 12px; }
    [data-testid="stFileUploaderDropzone"] { background: #f6eefc !important; }
    [data-testid="stFileUploaderFile"] svg, [data-testid="stFileUploaderDropzone"] svg { fill: #7b1fa2 !important; color: #7b1fa2 !important; }

    /* main (pink-to-purple) buttons */
    div[data-testid="stButton"], div.stButton { width: 100% !important; }
    div[data-testid="stButton"] button, div.stButton button {
        width: 100% !important; border: none; border-radius: 999px; padding: 0.7rem 1rem;
        background: linear-gradient(90deg, #f6a5c7 0%, #b79cf2 100%);
        box-shadow: 0 6px 16px rgba(160, 100, 220, 0.35);
    }
    div[data-testid="stButton"] button, div[data-testid="stButton"] button * { color: #ffffff !important; font-weight: 700; }

    /* download button and link button: white with purple text */
    div[data-testid="stDownloadButton"] button, a[data-testid="stLinkButton"], div[data-testid="stLinkButton"] a {
        background: #ffffff !important; border: 1.5px solid #b79cf2 !important; border-radius: 999px !important; }
    div[data-testid="stDownloadButton"] button *, div[data-testid="stLinkButton"] a * { color: #7b1fa2 !important; font-weight: 700; }

    /* number boxes and messages (built by us, so the colours are always right) */
    .stat-row { display: flex; gap: 0.7rem; margin: 1.2rem 0 0.8rem 0; }
    .stat-box {
        flex: 1; text-align: center; border-radius: 16px; padding: 0.8rem 0.4rem;
        background: #f6eefc; font-size: 1.5rem; font-weight: 800; color: #4a148c !important;
    }
    .stat-box span { display: block; font-size: 0.8rem; font-weight: 600; color: #7b1fa2 !important; }
    .msg { border-radius: 14px; padding: 0.8rem 1rem; margin: 0.8rem 0; font-weight: 600; }
    .msg-ok   { background: #e6f6ec; color: #14532d !important; border: 1px solid #b7e4c7; }
    .msg-warn { background: #fff4d6; color: #7a4b00 !important; border: 1px solid #f1d28a; }
    .msg-err  { background: #fde2e4; color: #8a1c2b !important; border: 1px solid #f4a6ae; }
    .msg-info { background: #ece4fb; color: #3f1d78 !important; border: 1px solid #c9b2f5; }

    /* table of rejected rows */
    table.rej { width: 100%; border-collapse: collapse; margin-top: 0.4rem; font-size: 0.92rem; }
    table.rej th { background: #f6eefc; color: #4a148c !important; text-align: left; padding: 0.55rem 0.7rem; }
    table.rej td { color: #2a1b45 !important; padding: 0.5rem 0.7rem; border-bottom: 1px solid #eee3f8; }
    </style>
    """, unsafe_allow_html=True)


def msg(kind, text):
    """Show a coloured message box. kind is ok, warn, err or info."""
    st.markdown('<div class="msg msg-' + kind + '">' + html.escape(text) + '</div>', unsafe_allow_html=True)


# ---------- Model ----------
@st.cache_resource
def load_files():
    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_FILE, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def predict(habits: pd.DataFrame):
    """habits has the 10 feature columns (the ID never reaches the model)."""
    model, scaler = load_files()
    x = scaler.transform(habits[FEATURES].apply(pd.to_numeric))
    labels = ["At Risk" if p == 1 else "Not At Risk" for p in model.predict(x)]
    probs = [round(float(p), 4) for p in model.predict_proba(x)[:, 1]]
    return labels, probs


# ---------- Saving ----------
def saved_ids():
    if os.path.exists(SAVE_FILE):
        return set(pd.read_csv(SAVE_FILE, dtype={"student_id": str})["student_id"])
    return set()


@st.cache_resource
def load_shap_files():
    """Returns (background, table) or None if the two notebook files are not there."""
    if not (os.path.exists(BACKGROUND_FILE) and os.path.exists(TABLE_FILE)):
        return None
    background = pd.read_csv(BACKGROUND_FILE)[FEATURES].to_numpy(float)
    table = pd.read_csv(TABLE_FILE).to_numpy(float)
    return background, table


def save_shap(ids, habits: pd.DataFrame, labels):
    """Calculate SHAP for the uploaded students and add them to the SHAP file. Returns True if saved."""
    files = load_shap_files()
    model, scaler = load_files()
    if files is None or getattr(model, "kernel", None) != "linear":
        return False
    background, table = files
    nums = habits[FEATURES].apply(pd.to_numeric)
    x = scaler.transform(nums)
    values, _ = exact_shap(x, background, model.coef_.ravel(), float(model.intercept_[0]), table)
    rows = nums.copy()
    rows.insert(0, "student_id", list(ids))
    for j, f in enumerate(FEATURES):
        rows["SHAP_" + f] = np.round(values[:, j], 6)
    rows["Predicted_Risk"] = labels
    rows = rows[SHAP_COLUMNS]
    rows.to_csv(SHAP_FILE, mode="a", index=False, header=not os.path.exists(SHAP_FILE))
    return True


def save_rows(ids, habits: pd.DataFrame):
    """Predict for the given students, add them to the CSV files. Returns (labels, shap_saved)."""
    labels, probs = predict(habits)
    rows = habits[FEATURES].apply(pd.to_numeric).copy()
    rows.insert(0, "student_id", list(ids))
    rows["Actual_Risk"] = ""
    rows["Predicted_Risk"] = labels
    rows["At_Risk_Probability"] = probs
    rows["Source"] = SOURCE_NAME
    rows = rows[SAVED_COLUMNS]
    rows.to_csv(SAVE_FILE, mode="a", index=False, header=not os.path.exists(SAVE_FILE))
    shap_saved = save_shap(ids, habits, labels)
    return labels, shap_saved


# ---------- Checking an uploaded file ----------
def check_upload(df: pd.DataFrame):
    """Returns ((good_rows, rejected), None) or (None, error). rejected = list of (row, student id, reason)."""
    missing_cols = [c for c in ["student_id"] + FEATURES if c not in df.columns]
    if missing_cols:
        return None, "Missing columns: " + ", ".join(missing_cols) + ".  Columns found in your file: " + ", ".join(map(str, df.columns))

    already = saved_ids()
    seen = set()
    good, rejected = [], []
    for i, row in df.iterrows():
        n = i + 2                                  # row number in the file (row 1 is the header)
        sid = str(row["student_id"]).strip()
        if sid == "" or sid.lower() == "nan":
            rejected.append((n, "", "Student ID is empty")); continue
        if sid in already:
            rejected.append((n, sid, "Student ID already saved")); continue
        if sid in seen:
            rejected.append((n, sid, "Student ID repeated in this file")); continue
        reason = None
        for c in FEATURES:
            v = pd.to_numeric(row[c], errors="coerce")
            lo, hi = RANGES[c]
            if pd.isna(v):
                reason = c + " is empty or not a number"; break
            if v < lo or v > hi:
                reason = c + " must be between " + str(lo) + " and " + str(hi); break
        if reason:
            rejected.append((n, sid, reason)); continue
        seen.add(sid)
        good.append(i)
    return (df.loc[good], rejected), None
