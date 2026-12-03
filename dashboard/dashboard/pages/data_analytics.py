import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import show_sensor_timeseries
from dashboard.components.layout import render_data_status
from dashboard.config import CHANNEL_NAMES
from dashboard.utils.data import load_data


st.title("PeMSD8 Data Analytics")
bundle = load_data()
render_data_status(bundle)

if bundle.tensor is None:
    st.stop()

tensor = bundle.tensor
channel = st.selectbox(
    "Channel",
    range(len(CHANNEL_NAMES)),
    format_func=lambda index: CHANNEL_NAMES[index],
)
feature = tensor[:, :, channel]
tabs = st.tabs(["Time series", "Missing values", "Distribution", "Outliers"])

with tabs[0]:
    controls = st.columns(2)
    sensor_id = controls[0].selectbox("Sensor", range(tensor.shape[1]))
    end_default = min(287, tensor.shape[0] - 1)
    start_step, end_step = controls[1].slider(
        "Time-step range",
        min_value=0,
        max_value=tensor.shape[0] - 1,
        value=(0, end_default),
        key="analytics_time_range",
    )
    show_sensor_timeseries(
        tensor,
        sensor_id,
        channel,
        CHANNEL_NAMES[channel],
        start_step,
        end_step,
        "analytics_sensor_timeseries",
    )

with tabs[1]:
    missing_count = (~np.isfinite(tensor)).sum(axis=(0, 1))
    summary = pd.DataFrame(
        {
            "Channel": CHANNEL_NAMES,
            "Missing values": missing_count,
            "Missing (%)": (missing_count / (tensor.shape[0] * tensor.shape[1]) * 100).round(4),
        }
    )
    st.dataframe(summary, width="stretch", hide_index=True)

    missing_by_sensor = (~np.isfinite(feature)).sum(axis=0)
    missing_sensors = pd.DataFrame(
        {
            "Sensor": np.arange(tensor.shape[1]),
            "Missing values": missing_by_sensor,
        }
    )
    missing_sensors = missing_sensors.loc[missing_sensors["Missing values"] > 0]
    if missing_sensors.empty:
        st.success(f"No missing {CHANNEL_NAMES[channel].lower()} values.")
    else:
        st.dataframe(
            missing_sensors.sort_values("Missing values", ascending=False),
            width="stretch",
            hide_index=True,
        )

with tabs[2]:
    values = feature[np.isfinite(feature)]
    if values.size == 0:
        st.info("No finite values are available for this channel.")
    else:
        sample = values[:: max(1, values.size // 200_000)]
        fig = px.histogram(
            x=sample,
            nbins=60,
            labels={"x": CHANNEL_NAMES[channel]},
            title=f"{CHANNEL_NAMES[channel]} distribution",
        )
        fig.update_layout(template="plotly_white", height=420)
        st.plotly_chart(fig, width="stretch", key="pems08_distribution")

with tabs[3]:
    rows = []
    for sensor_id in range(tensor.shape[1]):
        values = feature[:, sensor_id]
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        q1, q3 = np.quantile(values, [0.25, 0.75])
        iqr = q3 - q1
        count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
        rows.append(
            {
                "Sensor": sensor_id,
                "Outliers (1.5×IQR)": count,
                "Valid samples": values.size,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("IQR outliers are reported only; source values are not modified.")
