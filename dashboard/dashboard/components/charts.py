from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


TEAL = "#087f77"
BLUE = "#3559ae"
PALETTE = [TEAL, BLUE, "#ac5535", "#754a9e", "#567086"]


def display_chart(fig, key: str, height: int = 420) -> None:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Arial, sans-serif", color="#283954", size=13),
        height=height,
        margin=dict(l=25, r=25, t=52 if fig.layout.title.text else 22, b=26),
        legend=dict(title_text="", orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_xaxes(gridcolor="#edf1f7", zerolinecolor="#dfe7f1")
    fig.update_yaxes(gridcolor="#edf1f7", zerolinecolor="#dfe7f1", automargin=True)
    st.plotly_chart(fig, theme=None, width="stretch", key=key, config={"displaylogo": False})


def show_correlation_heatmap(correlation: pd.DataFrame, key: str) -> None:
    fig = px.imshow(
        correlation,
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        aspect="auto",
        labels={"x": "Cảm biến", "y": "Cảm biến", "color": "Pearson r"},
    )
    if len(correlation) > 30:
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(showticklabels=False)
    display_chart(fig, key, height=min(720, max(400, 25 * len(correlation))))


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
    fig = px.line(
        x=np.arange(start_step, start_step + len(values)),
        y=values,
        labels={"x": "Bước đo (5 phút/bước)", "y": channel_name},
        title=f"{channel_name} · Cảm biến {sensor_id}",
        color_discrete_sequence=[TEAL],
    )
    fig.update_traces(line_width=2)
    display_chart(fig, key)


def show_forecast_comparison(
    actual: np.ndarray,
    predicted: np.ndarray,
    sensor_id: int,
    horizon_minutes: int,
    key: str,
    start_sample: int = 0,
) -> None:
    sample = "Cửa sổ kiểm thử"
    frame = pd.DataFrame({
        sample: np.arange(start_sample, start_sample + len(actual)),
        "Thực tế": actual,
        "Dự báo": predicted,
    })
    fig = px.line(
        frame,
        x=sample,
        y=["Thực tế", "Dự báo"],
        labels={"value": "Lưu lượng (xe/5 phút)"},
        color_discrete_sequence=[TEAL, BLUE],
    )
    fig.update_traces(line_dash="dash", selector={"name": "Dự báo"})
    fig.add_annotation(
        xref="paper", yref="paper", x=1, y=1.02, xanchor="right", yanchor="bottom",
        showarrow=False, text=f"Cảm biến {sensor_id} · {horizon_minutes} phút",
    )
    display_chart(fig, key, height=450)
