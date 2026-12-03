from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def show_correlation_heatmap(correlation: pd.DataFrame, key: str) -> None:
    if correlation.empty:
        st.info("Not enough data to calculate sensor correlations.")
        return
    values = correlation.apply(pd.to_numeric, errors="coerce")
    if len(values) > 40:
        sensors = values.var(axis=1).nlargest(40).index
        values = values.loc[sensors, sensors]
        st.caption("Showing up to 40 sensors with the greatest correlation variance.")
    fig = px.imshow(
        values,
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        origin="lower",
        aspect="auto",
        labels={"x": "Sensor", "y": "Sensor", "color": "Pearson r"},
    )
    fig.update_layout(
        height=max(480, min(850, 24 * len(values))),
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, width="stretch", key=key)


def show_sensor_timeseries(
    tensor: np.ndarray,
    sensor_id: int,
    channel: int,
    channel_name: str,
    start_step: int,
    end_step: int,
    key: str,
) -> None:
    values = tensor[start_step : end_step + 1, sensor_id, channel]
    steps = np.arange(start_step, start_step + len(values))
    fig = px.line(
        x=steps,
        y=values,
        labels={"x": "Time step (5 minutes)", "y": channel_name},
        title=f"{channel_name} · Sensor {sensor_id}",
    )
    fig.update_layout(template="plotly_white", height=420, margin=dict(l=20, r=20, t=55, b=20))
    st.plotly_chart(fig, width="stretch", key=key)


def show_forecast_comparison(
    actual: np.ndarray,
    predicted: np.ndarray,
    sensor_id: int,
    horizon_minutes: int,
    key: str,
) -> None:
    samples = np.arange(len(actual))
    frame = pd.DataFrame(
        {
            "Test sample": samples,
            "Actual": actual,
            "Model forecast": predicted,
        }
    )
    fig = px.line(
        frame,
        x="Test sample",
        y=["Actual", "Model forecast"],
        labels={"value": "Flow", "variable": "Series"},
        title=f"Test forecasts · Sensor {sensor_id} · {horizon_minutes}-minute lead",
    )
    fig.update_layout(
        template="plotly_white",
        height=420,
        margin=dict(l=20, r=20, t=55, b=20),
        legend_title_text="",
    )
    st.plotly_chart(fig, width="stretch", key=key)
