import json

import pandas as pd
import streamlit as st

from dashboard.config import MODEL_REPORT_FILE


st.title("PeMSD8 Model Evaluation")
with MODEL_REPORT_FILE.open("r", encoding="utf-8") as report_file:
    report = json.load(report_file)

st.caption(report["source"])
metrics = pd.DataFrame(report["metrics"])
for column in ("MAE", "RMSE", "MAPE (%)", "MAE (60 min)"):
    metrics[column] = metrics[column].map("{:.2f}".format)
st.dataframe(metrics, width="stretch", hide_index=True)
for note in report["notes"]:
    st.caption(note)
st.caption("The Prediction page uses saved test-set forecasts and ground truth.")
