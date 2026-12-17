import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import BLUE, TEAL, display_chart, show_sensor_timeseries
from dashboard.components.layout import page_heading, render_data_status
from dashboard.config import CHANNEL_NAMES
from dashboard.utils.data import load_data


page_heading(
    "Phân tích dữ liệu",
    "Kiểm tra chuỗi đo, phân bố, giá trị thiếu và ngoại lệ của từng đại lượng trong PeMSD8.",
)
bundle = load_data()
render_data_status(bundle)
if bundle.tensor is None:
    st.stop()

tensor = bundle.tensor
channel = st.selectbox("Đại lượng", range(len(CHANNEL_NAMES)), format_func=CHANNEL_NAMES.__getitem__)
feature = tensor[:, :, channel]
tabs = st.tabs(["Chuỗi thời gian", "Phân bố", "Giá trị thiếu", "Ngoại lệ"])

with tabs[0]:
    controls = st.columns([1, 2])
    sensor = controls[0].selectbox("Cảm biến", range(tensor.shape[1]))
    start, end = 0, len(tensor) - 1
    if end > 0:
        start, end = controls[1].slider("Khoảng bước đo", 0, end, (0, min(287, end)))
    show_sensor_timeseries(tensor, sensor, channel, CHANNEL_NAMES[channel], start, end, "analytics_sensor")

with tabs[1]:
    values = feature[np.isfinite(feature)]
    if values.size == 0:
        st.info("Đại lượng này chưa có giá trị hữu hạn.")
    else:
        stride = max(1, (values.size + 199_999) // 200_000)
        fig = px.histogram(
            x=values[::stride], nbins=60,
            labels={"x": CHANNEL_NAMES[channel]}, color_discrete_sequence=[TEAL],
        )
        fig.update_yaxes(title_text="Số mẫu")
        display_chart(fig, "channel_distribution")
        st.caption(f"Biểu đồ dùng {len(values[::stride]):,} mẫu lấy đều từ {values.size:,} giá trị hợp lệ.")

with tabs[2]:
    missing = (~np.isfinite(tensor[:, :, : len(CHANNEL_NAMES)])).sum(axis=(0, 1))
    summary = pd.DataFrame({
        "Đại lượng": CHANNEL_NAMES,
        "Giá trị thiếu": missing,
        "Tỷ lệ (%)": missing / (tensor.shape[0] * tensor.shape[1]) * 100,
    })
    st.dataframe(
        summary, hide_index=True, width="stretch",
        column_config={"Tỷ lệ (%)": st.column_config.NumberColumn(format="%.4f")},
    )
    by_sensor = (~np.isfinite(feature)).sum(axis=0)
    sensors = np.flatnonzero(by_sensor)
    if sensors.size:
        details = pd.DataFrame({"Cảm biến": sensors, "Giá trị thiếu": by_sensor[sensors]})
        st.dataframe(details.sort_values("Giá trị thiếu", ascending=False), hide_index=True, width="stretch")
    else:
        st.caption(f"{CHANNEL_NAMES[channel]} có đầy đủ giá trị hữu hạn ở mọi cảm biến.")

with tabs[3]:
    rows = []
    for sensor in range(tensor.shape[1]):
        values = feature[:, sensor]
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        q1, q3 = np.quantile(values, [0.25, 0.75])
        spread = 1.5 * (q3 - q1)
        count = np.count_nonzero((values < q1 - spread) | (values > q3 + spread))
        rows.append((sensor, count, values.size))

    if rows:
        table = pd.DataFrame(rows, columns=["Cảm biến", "Ngoại lệ", "Số mẫu hợp lệ"])
        table = table.sort_values("Ngoại lệ", ascending=False)
        top = table.head(15).copy()
        top["Cảm biến"] = top["Cảm biến"].astype(str)
        fig = px.bar(top, x="Cảm biến", y="Ngoại lệ", color_discrete_sequence=[BLUE],
                     title=f"{len(top)} cảm biến có nhiều ngoại lệ nhất")
        display_chart(fig, "analytics_outliers", height=360)
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Ngưỡng ngoại lệ cho mỗi cảm biến là Q1 − 1,5 × IQR và Q3 + 1,5 × IQR.")
    else:
        st.info("Cần giá trị hữu hạn để tính ngoại lệ.")
