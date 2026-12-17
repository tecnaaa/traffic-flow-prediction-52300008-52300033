import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import TEAL, display_chart, show_correlation_heatmap
from dashboard.components.layout import page_heading, render_data_status
from dashboard.config import SAMPLE_MINUTES
from dashboard.utils.data import load_data


page_heading(
    "Tương quan cảm biến",
    "Dùng hệ số Pearson để xem các cảm biến có lưu lượng biến động cùng nhau như thế nào.",
)
bundle = load_data()
render_data_status(bundle)
if bundle.tensor is None:
    st.stop()

tensor = bundle.tensor
tabs = st.tabs(["Ma trận tương quan", "Hồ sơ lưu lượng trong ngày"])
with tabs[0]:
    sensor_options = list(range(tensor.shape[1]))
    group = st.radio("Phạm vi", ["Nhóm tự chọn", "Toàn mạng"], horizontal=True)
    selected = sensor_options
    if group == "Nhóm tự chọn":
        selected = st.multiselect("Cảm biến", sensor_options, default=sensor_options[:12])
    if len(selected) < 2:
        st.info("Chọn ít nhất hai cảm biến để tính tương quan.")
    else:
        flow = pd.DataFrame(tensor[:, selected, 0], columns=[f"Cảm biến {i}" for i in selected])
        show_correlation_heatmap(flow.corr(min_periods=2), "flow_correlation")

with tabs[1]:
    steps_per_day = 24 * 60 // SAMPLE_MINUTES
    days = len(tensor) // steps_per_day
    if days == 0:
        st.info("Cần ít nhất một ngày dữ liệu đầy đủ để tính hồ sơ lưu lượng.")
    else:
        sensor = st.selectbox("Cảm biến", range(tensor.shape[1]))
        daily = tensor[: days * steps_per_day, sensor, 0].reshape(days, steps_per_day)
        profile = pd.DataFrame(np.where(np.isfinite(daily), daily, np.nan)).mean(axis=0)
        minutes = np.arange(steps_per_day) * SAMPLE_MINUTES
        fig = px.line(
            x=minutes, y=profile,
            labels={"x": "Giờ tính từ đầu ngày dữ liệu", "y": "Lưu lượng TB (xe/5 phút)"},
            color_discrete_sequence=[TEAL],
        )
        fig.update_xaxes(tickvals=list(range(0, 1440, 180)), ticktext=[f"{hour:02}:00" for hour in range(0, 24, 3)])
        times = [f"{minute // 60:02}:{minute % 60:02}" for minute in minutes]
        fig.update_traces(customdata=times, hovertemplate="%{customdata}<br>%{y:.2f} xe/5 phút<extra></extra>")
        display_chart(fig, "daily_profile")
