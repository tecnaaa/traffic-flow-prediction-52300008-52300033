import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import show_correlation_heatmap
from dashboard.components.layout import render_data_status
from dashboard.utils.data import load_data


st.title("PeMSD8 Spatiotemporal Analysis")
bundle = load_data()
render_data_status(bundle)

if bundle.tensor is None:
    st.stop()

tensor = bundle.tensor
tabs = st.tabs(["Flow correlation", "Physical links", "Daily flow profile"])

with tabs[0]:
    selected_sensors = st.multiselect(
        "Sensors included in Pearson correlation",
        options=list(range(tensor.shape[1])),
        default=list(range(min(20, tensor.shape[1]))),
    )
    if len(selected_sensors) < 2:
        st.info("Select at least two sensors to calculate correlation.")
    else:
        flow = pd.DataFrame(
            tensor[:, selected_sensors, 0],
            columns=[f"Sensor {sensor}" for sensor in selected_sensors],
        )
        show_correlation_heatmap(
            flow.corr(min_periods=2),
            "pems08_flow_correlation",
        )

with tabs[1]:
    if bundle.adjacency is None:
        st.info("The physical adjacency matrix is unavailable.")
    else:
        edge_count = int(np.count_nonzero(np.triu(bundle.adjacency, k=1)))
        st.metric("Undirected physical edges", f"{edge_count:,}")
        if bundle.edges.empty:
            st.info("The road-distance edge list is unavailable.")
        else:
            st.dataframe(bundle.edges, width="stretch", hide_index=True)

with tabs[2]:
    steps_per_day = 24 * 60 // 5
    complete_days = tensor.shape[0] // steps_per_day
    if complete_days == 0:
        st.info("Not enough samples to form a complete daily profile.")
    else:
        sensor_id = st.selectbox("Sensor", range(tensor.shape[1]), key="daily_profile_sensor")
        daily = tensor[: complete_days * steps_per_day, sensor_id, 0].reshape(
            complete_days,
            steps_per_day,
        )
        profile = np.nanmean(daily, axis=0)
        fig = px.line(
            x=np.arange(steps_per_day) * 5,
            y=profile,
            labels={"x": "Minutes from day start", "y": "Mean flow"},
            title=f"Average daily flow profile · Sensor {sensor_id}",
        )
        fig.update_layout(template="plotly_white", height=420)
        st.plotly_chart(fig, width="stretch", key="pems08_daily_profile")
