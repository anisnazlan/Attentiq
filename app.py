"""AttentiQ web app (educators only). Run with:  python -m streamlit run app.py
Educators log in, upload the questionnaire CSV, and the app predicts and saves the results
into predictions.csv, which Power BI reads."""
import os
import html
import pandas as pd
import streamlit as st
from common import (apply_theme, msg, FEATURES, EDUCATOR_PASSWORD, DASHBOARD_URL,
                    DASHBOARD_FILE, save_rows, check_upload)

try:
    st._config.set_option("theme.base", "light")   # always use the light theme, even if Windows is in dark mode
except Exception:
    pass

st.set_page_config(page_title="AttentiQ", page_icon="🟣", initial_sidebar_state="collapsed")
apply_theme()

st.title("AttentiQ")
st.markdown('<div class="subtitle">Upload your class questionnaire file to find students who may be at risk of low attention.</div>',
            unsafe_allow_html=True)

# ---------- Password ----------
if not st.session_state.get("educator_ok"):
    pw = st.text_input("Educator password", type="password")
    if st.button("Log in"):
        if pw == EDUCATOR_PASSWORD:
            st.session_state["educator_ok"] = True
            st.rerun()
        else:
            msg("err", "Wrong password.")
    st.stop()

# ---------- Upload ----------
st.markdown("Your file needs these columns: **student_id** and the 10 habit columns.")
template = pd.DataFrame(columns=["student_id"] + FEATURES)
st.download_button("Download the template", template.to_csv(index=False),
                   file_name="attentiq_template.csv", mime="text/csv")

up = st.file_uploader("Choose a CSV file", type="csv")
if up is not None and st.button("Upload to dashboard"):
    df = pd.read_csv(up, dtype=str, encoding="utf-8-sig", sep=None, engine="python")
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]   # remove hidden characters and spaces
    result, error = check_upload(df)
    if error:
        msg("err", error)
    else:
        good, rejected = result
        n_risk = n_ok = 0
        shap_saved = True
        if len(good) > 0:
            labels, shap_saved = save_rows(good["student_id"].str.strip(), good)
            n_risk = labels.count("At Risk")
            n_ok = labels.count("Not At Risk")

        boxes = [("Rows read", len(df)), ("Uploaded", len(good)),
                 ("Rejected", len(rejected)), ("At Risk", n_risk), ("Not At Risk", n_ok)]
        st.markdown('<div class="stat-row">' + "".join(
            '<div class="stat-box">' + str(v) + '<span>' + t + '</span></div>' for t, v in boxes)
            + '</div>', unsafe_allow_html=True)

        if len(good) > 0:
            msg("ok", "Uploaded. Open the dashboard and click Refresh to see the students.")
            if not shap_saved:
                msg("warn", "The predictions were saved, but the SHAP values were not. "
                            "Add models/background.csv and models/shap_table.csv (made by the notebook cell).")
        if rejected:
            msg("warn", "These rows were not uploaded:")
            rows = "".join("<tr><td>" + str(n) + "</td><td>" + html.escape(s) + "</td><td>"
                           + html.escape(r) + "</td></tr>" for n, s, r in rejected)
            st.markdown('<table class="rej"><tr><th>Row in file</th><th>Student ID</th><th>Reason</th></tr>'
                        + rows + '</table>', unsafe_allow_html=True)

# ---------- Open the dashboard ----------
st.write("")
if DASHBOARD_URL:
    st.link_button("Open dashboard", DASHBOARD_URL)
elif DASHBOARD_FILE:
    if st.button("Open dashboard", key="open_pbi"):
        try:
            os.startfile(DASHBOARD_FILE)          # Windows only
            msg("info", "Opening Power BI Desktop. Click Refresh there to see the new students.")
        except Exception as e:
            msg("err", "Could not open the file. Check the path in common.py. (" + str(e) + ")")
