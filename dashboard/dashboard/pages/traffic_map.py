import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import TEAL, display_chart, show_sensor_timeseries
from dashboard.components.layout import page_heading, render_data_status
from dashboard.config import CHANNEL_NAMES, SAMPLE_MINUTES
from dashboard.utils.data import load_data


@st.cache_data(show_spinner=False)
def network_positions(connected: np.ndarray) -> np.ndarray:
    """Compute a deterministic force layout for the sensor graph."""
    count = len(connected)
    positions = np.random.default_rng(8).uniform(-1, 1, (count, 2))
    ideal_distance = 2 / np.sqrt(count)
    for temperature in np.linspace(0.09, 0.002, 90):
        offsets = positions[:, None, :] - positions[None, :, :]
        distances = np.maximum(np.linalg.norm(offsets, axis=2), 0.001)
        forces = ideal_distance ** 2 / distances ** 2 - connected * distances / ideal_distance
        movement = np.sum(offsets * forces[:, :, None], axis=1) - 0.4 * positions
        lengths = np.maximum(np.linalg.norm(movement, axis=1), temperature)
        positions += movement * (temperature / lengths[:, None])
    return positions


page_heading(
    "Mạng cảm biến",
    "Xem các liên kết đường bộ và lưu lượng tại từng nút. Vị trí nút trên sơ đồ được tính từ cấu trúc đồ thị.",
)
bundle = load_data()
render_data_status(bundle)
if bundle.adjacency is None:
    st.stop()

adjacency = bundle.adjacency
connected = adjacency > 0
np.fill_diagonal(connected, False)
degrees = connected.sum(axis=1)
edge_starts, edge_ends = np.where(np.triu(connected, k=1))
cards = st.columns(3)
cards[0].metric("Cảm biến", len(degrees))
cards[1].metric("Liên kết vô hướng", len(edge_starts))
cards[2].metric("Bậc trung bình", f"{degrees.mean():.2f}")

tensor = bundle.tensor
has_flow = tensor is not None and len(tensor) > 0
steps_per_day = 24 * 60 // SAMPLE_MINUTES
controls = st.columns(3 if has_flow else 1)
sensor = controls[0].selectbox("Cảm biến cần xem", range(len(degrees)))
if has_flow:
    day_count = (len(tensor) + steps_per_day - 1) // steps_per_day
    day = controls[1].selectbox("Ngày trong tập dữ liệu", range(1, day_count + 1))
    day_start = (day - 1) * steps_per_day
    day_end = min(day_start + steps_per_day, len(tensor))
    minutes = controls[2].selectbox(
        "Giờ đo trên sơ đồ",
        range(0, (day_end - day_start) * SAMPLE_MINUTES, SAMPLE_MINUTES),
        index=min(8 * 60 // SAMPLE_MINUTES, day_end - day_start - 1),
        format_func=lambda minute: f"{minute // 60:02d}:{minute % 60:02d}",
    )
    step = day_start + minutes // SAMPLE_MINUTES

neighbors = np.flatnonzero(connected[sensor])
st.caption(
    f"Cảm biến {sensor} · {len(neighbors)} nút lân cận"
    + (f" · ID {', '.join(map(str, neighbors))}" if neighbors.size else "")
)

network_tab, matrix_tab, records_tab = st.tabs(["Sơ đồ mạng", "Ma trận kề", "Chi tiết cảm biến"])
with network_tab:
    positions = network_positions(connected)
    branches = [[], []]
    for left, right in zip(edge_starts, edge_ends):
        for axis in range(2):
            branches[axis].extend([positions[left, axis], positions[right, axis], None])
    fig = go.Figure(go.Scatter(
        x=branches[0], y=branches[1], mode="lines",
        line={"width": 1, "color": "#c8d3e3"}, hoverinfo="skip", showlegend=False,
    ))
    marker = {"size": 9, "color": TEAL, "line": {"width": 0.6, "color": "#ffffff"}}
    hover = "Cảm biến %{customdata[0]}<br>Bậc %{customdata[1]}"
    details = np.column_stack((np.arange(len(degrees)), degrees))
    if has_flow:
        values = tensor[step, :, 0]
        marker.update(color=values, colorscale="Viridis", showscale=True, colorbar={"title": "Xe/5 phút"})
        details = np.column_stack((details, values))
        hover += "<br>Lưu lượng %{customdata[2]:.1f} xe/5 phút"
    fig.add_scatter(
        x=positions[:, 0], y=positions[:, 1], mode="markers", marker=marker,
        customdata=details, hovertemplate=hover + "<extra></extra>", showlegend=False,
    )
    fig.add_scatter(
        x=[positions[sensor, 0]], y=[positions[sensor, 1]], mode="markers",
        marker={"size": 18, "symbol": "circle-open", "color": "#b6532c", "line": {"width": 3}},
        hoverinfo="skip", showlegend=False,
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    display_chart(fig, "physical_network", height=570)

with matrix_tab:
    fig = px.imshow(
        adjacency, color_continuous_scale=["#f0f5fa", TEAL],
        labels={"x": "Cảm biến", "y": "Cảm biến", "color": "Trọng số"}, aspect="auto",
    )
    display_chart(fig, "adjacency_matrix", height=540)

with records_tab:
    if has_flow:
        show_sensor_timeseries(tensor, sensor, 0, CHANNEL_NAMES[0], day_start, day_end - 1, "network_sensor_day")
    st.subheader("Bản ghi khoảng cách")
    edges = bundle.edges.loc[bundle.edges["from"].eq(sensor) | bundle.edges["to"].eq(sensor)]
    if edges.empty:
        st.info("Cảm biến này chưa có bản ghi khoảng cách.")
    else:
        st.dataframe(edges.rename(columns={"from": "Từ", "to": "Đến", "cost": "Chi phí khoảng cách"}),
                     hide_index=True, width="stretch")
