import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.layout import render_data_status
from dashboard.utils.data import load_data


st.title("PeMSD8 Sensor Network")
st.caption(
    "The dataset provides road-distance edges but no GPS coordinates, "
    "so this page shows the physical sensor graph rather than a geographic map."
)
bundle = load_data()
render_data_status(bundle)

if bundle.adjacency is None:
    st.stop()

adjacency = bundle.adjacency
degrees = np.count_nonzero(adjacency, axis=1)
undirected_edges = int(np.count_nonzero(np.triu(adjacency, k=1)))

cards = st.columns(3)
cards[0].metric("Sensors", f"{adjacency.shape[0]:,}")
cards[1].metric("Physical edges", f"{undirected_edges:,}")
cards[2].metric("Mean degree", f"{degrees.mean():.2f}")

sensor_id = st.selectbox("Inspect sensor", range(adjacency.shape[0]))
neighbors = np.flatnonzero(adjacency[sensor_id]).tolist()
st.write(f"Sensor {sensor_id} connects to {len(neighbors)} neighbors.")
st.write(", ".join(str(sensor) for sensor in neighbors) if neighbors else "No neighbors.")

fig = px.imshow(
    adjacency,
    color_continuous_scale=["#f8fafc", "#2563eb"],
    zmin=0,
    zmax=1,
    labels={"x": "Sensor ID", "y": "Sensor ID", "color": "Connected"},
    title="Physical adjacency matrix",
    aspect="auto",
)
fig.update_layout(height=650, template="plotly_white")
st.plotly_chart(fig, width="stretch", key="pems08_adjacency")

if not bundle.edges.empty:
    st.subheader("Road-distance edge records")
    st.dataframe(
        bundle.edges.loc[bundle.edges["from"].eq(sensor_id) | bundle.edges["to"].eq(sensor_id)],
        width="stretch",
        hide_index=True,
    )
