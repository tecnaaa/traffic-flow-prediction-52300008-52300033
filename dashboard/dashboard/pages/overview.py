import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import TEAL, display_chart, show_sensor_timeseries
from dashboard.components.layout import page_heading, render_data_status
from dashboard.config import CHANNEL_NAMES, SAMPLE_MINUTES
from dashboard.utils.data import load_data


page_heading(
    "Dự báo lưu lượng giao thông",
    "Khám phá dữ liệu PeMSD8, mạng lưới cảm biến và kết quả dự báo của năm mô hình.",
)
bundle = load_data()
render_data_status(bundle)
if bundle.tensor is None:
    st.stop()

tensor = bundle.tensor
steps_per_day = 24 * 60 // SAMPLE_MINUTES
flow = np.where(np.isfinite(tensor[:, :, 0]), tensor[:, :, 0], np.nan)
valid = flow[np.isfinite(flow)]
cards = st.columns(4)
cards[0].metric("Cảm biến", tensor.shape[1])
cards[1].metric("Bước đo", f"{tensor.shape[0]:,}")
cards[2].metric("Độ dài dữ liệu", f"{tensor.shape[0] / steps_per_day:g} ngày")
cards[3].metric("Lưu lượng TB / cảm biến", f"{valid.mean():.1f} xe" if valid.size else "—")

network, inspect = st.tabs(["Toàn mạng", "Theo cảm biến"])
with network:
    st.subheader("Lưu lượng trung bình theo ngày")
    daily = pd.DataFrame(flow).groupby(np.arange(len(flow)) // steps_per_day).mean().mean(axis=1)
    fig = px.area(
        x=daily.index + 1, y=daily.values,
        labels={"x": "Ngày trong tập dữ liệu", "y": "Lưu lượng TB (xe/5 phút/cảm biến)"},
        color_discrete_sequence=[TEAL],
    )
    fig.update_traces(line_width=2.5, fillcolor="rgba(8,127,119,.13)")
    display_chart(fig, "network_daily_flow", height=375)

with inspect:
    controls = st.columns([1, 1, 2])
    sensor = controls[0].selectbox("Cảm biến", range(tensor.shape[1]))
    channel = controls[1].selectbox("Đại lượng", range(len(CHANNEL_NAMES)), format_func=CHANNEL_NAMES.__getitem__)
    start, end = 0, len(tensor) - 1
    if end > 0:
        start, end = controls[2].slider("Khoảng bước đo", 0, end, (0, min(287, end)))
    show_sensor_timeseries(tensor, sensor, channel, CHANNEL_NAMES[channel], start, end, "overview_sensor")

links = st.columns(3)
links[0].page_link("pages/traffic_map.py", label="Khám phá mạng cảm biến", icon=":material/hub:")
links[1].page_link("pages/model_evaluation.py", label="So sánh mô hình", icon=":material/leaderboard:")
links[2].page_link("pages/prediction.py", label="Xem dự báo kiểm thử", icon=":material/timeline:")
