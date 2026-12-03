import numpy as np
import streamlit as st

from dashboard.components.charts import show_sensor_timeseries
from dashboard.components.layout import render_data_status
from dashboard.config import CHANNEL_NAMES, SAMPLE_MINUTES
from dashboard.utils.data import load_data


st.title("PeMSD8 Traffic Overview")
st.caption("Traffic-flow tensor and 170-sensor road network from the PeMSD8 dataset.")
bundle = load_data()
render_data_status(bundle)

if bundle.tensor is None:
    st.stop()

tensor = bundle.tensor
flow = tensor[:, :, 0]
valid_flow = flow[np.isfinite(flow)]
missing_percent = 100 * (1 - np.isfinite(tensor).sum() / tensor.size)
coverage_days = tensor.shape[0] * SAMPLE_MINUTES / (60 * 24)

cards = st.columns(4)
cards[0].metric("Sensors", f"{tensor.shape[1]:,}")
cards[1].metric("Time steps", f"{tensor.shape[0]:,}")
cards[2].metric("Coverage", f"{coverage_days:.1f} days")
cards[3].metric(
    "Mean flow",
    f"{valid_flow.mean():.2f}" if valid_flow.size else "Unavailable",
)
st.caption(f"Missing or non-finite tensor values: {missing_percent:.3f}%.")

controls = st.columns(3)
sensor_id = controls[0].selectbox("Sensor", range(tensor.shape[1]))
channel = controls[1].selectbox(
    "Channel",
    range(len(CHANNEL_NAMES)),
    format_func=lambda index: CHANNEL_NAMES[index],
)
end_default = min(287, tensor.shape[0] - 1)
start_step, end_step = controls[2].slider(
    "Time-step range",
    min_value=0,
    max_value=tensor.shape[0] - 1,
    value=(0, end_default),
)
show_sensor_timeseries(
    tensor,
    sensor_id,
    channel,
    CHANNEL_NAMES[channel],
    start_step,
    end_step,
    "overview_sensor_timeseries",
)
