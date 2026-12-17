import json
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.layout import page_heading
from dashboard.config import MODEL_OPTIONS
from dashboard.utils.model_results import MODEL_ARTIFACT_NAMES, RESULTS_DIR


METRIC_LABELS = {
    "MAE": "MAE",
    "RMSE": "RMSE",
    "MAPE (%)": "MAPE (%)",
    "MAE (60 min)": "MAE tại 60 phút",
}
MODEL_TICKS = {
    MODEL_OPTIONS[0]: "STGCN<br>(nhóm tự cài đặt)",
    "Graph WaveNet": "Graph<br>WaveNet",
    "Naive historical average": "Naive historical<br>average",
    "Naive persistence": "Naive<br>persistence",
}
BAR_COLORS = ("#76513f", "#b87557", "#a39274", "#966449", "#8a795f")
TREND_COLORS = {"MAE": "#008b80", "RMSE": "#804ac4", "MAPE": "#b36a12"}


def show_evaluation_chart(
    fig: go.Figure, key: str, *, height: int, paper: str, grid: str,
) -> None:
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor=paper,
        plot_bgcolor=paper,
        font=dict(family="Segoe UI, sans-serif", color="#483c33", size=13),
        margin=dict(l=34, r=23, t=31, b=68),
        hoverlabel=dict(bgcolor="#4b382d", font_color="white"),
    )
    fig.update_xaxes(showgrid=False, fixedrange=True, automargin=True)
    fig.update_yaxes(
        gridcolor=grid, zerolinecolor=grid, fixedrange=True, automargin=True,
    )
    with st.container(key=f"{key}_panel"):
        st.plotly_chart(fig, theme=None, width="stretch", key=key, config={"displayModeBar": False})


def show_metric_bars(metrics: pd.DataFrame, label: str, key: str) -> None:
    metric = st.segmented_control(
        label, list(METRIC_LABELS), default="MAE", required=True,
        format_func=METRIC_LABELS.__getitem__, key=f"{key}_metric",
    )
    models = metrics["Model"].tolist()
    values = metrics[metric]
    suffix = "%" if metric == "MAPE (%)" else ""
    fig = go.Figure(go.Bar(
        x=models,
        y=values.tolist(),
        width=0.42 if len(models) > 2 else 0.23,
        marker_color=list(BAR_COLORS[:len(models)]),
        texttemplate=f"%{{y:.2f}}{suffix}",
        textposition="outside",
        textfont=dict(size=14, color="#5c4131"),
        cliponaxis=False,
        hovertemplate=f"<b>%{{x}}</b><br>{METRIC_LABELS[metric]}: %{{y:.2f}}{suffix}<extra></extra>",
    ))
    fig.update_layout(barcornerradius="13%")
    fig.update_xaxes(
        tickmode="array",
        tickvals=models,
        ticktext=[MODEL_TICKS.get(model, model) for model in models],
        tickfont=dict(size=12),
        ticklabelstandoff=9,
    )
    fig.update_yaxes(
        title_text=METRIC_LABELS[metric],
        range=[0, max(values.max() * 1.19, 0.01)],
        nticks=5,
        ticksuffix=suffix,
    )
    show_evaluation_chart(fig, key, height=470, paper="#f1e8da", grid="#d4c6b4")


def show_metrics_table(metrics: pd.DataFrame) -> None:
    table = metrics.rename(columns={
        "Model": "Mô hình",
        "MAE (60 min)": METRIC_LABELS["MAE (60 min)"],
    })
    metric_columns = list(METRIC_LABELS.values())
    st.dataframe(
        table.style.highlight_min(
            subset=metric_columns, props="background-color: #f3e6d7; color: #684733; font-weight: bold;",
        ),
        column_config={
            column: st.column_config.NumberColumn(format="%.2f")
            for column in metric_columns
        },
        hide_index=True,
        width="stretch",
    )


def load_metric_rows(sources: tuple[tuple[str, str], ...]) -> tuple[list[dict[str, str | float]], list[str]]:
    rows: list[dict[str, str | float]] = []
    errors: list[str] = []
    for model, artifact_name in sources:
        path = RESULTS_DIR / "metrics" / f"{artifact_name}.json"
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
            overall = result["overall"]
            horizon_60 = result["horizon"]["60min"]
            row = {
                "Model": model,
                "MAE": float(overall["MAE"]),
                "RMSE": float(overall["RMSE"]),
                "MAPE (%)": float(overall["MAPE"]),
                "MAE (60 min)": float(horizon_60["MAE"]),
            }
            if not all(math.isfinite(value) for value in row.values() if isinstance(value, float)):
                raise ValueError("Metrics must be finite numbers.")
            rows.append(row)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"{path}: {error}")
    return rows, errors


st.html("""
    <style>
    .st-key-saved_model_metrics_panel [data-testid="stPlotlyChart"],
    .st-key-naive_baseline_metrics_panel [data-testid="stPlotlyChart"] {
        background: #f1e8da;
        border: 1px solid #e1d3c1;
        border-radius: 18px;
        padding: clamp(.25rem, 1.4vw, 1.25rem);
    }
    .st-key-stgcn_horizon_panel {
        background:
            radial-gradient(ellipse at 0% 45%, #ffdfae, transparent 55%),
            radial-gradient(ellipse at 100% 82%, #f6c9c0, transparent 58%),
            #fbf5ef;
        border-radius: 20px;
        padding: clamp(.5rem, 4vw, 2.5rem);
    }
    .st-key-stgcn_horizon_panel [data-testid="stPlotlyChart"] {
        border: 0;
        border-radius: 16px;
        box-shadow: 0 14px 26px -14px #67452c66;
    }
    </style>
""")
page_heading(
    "Đánh giá mô hình",
    "So sánh sai số dự báo trên tập kiểm thử PeMSD8. Giá trị thấp hơn tương ứng với sai số thấp hơn.",
)
st.subheader("Kết quả mô hình đã lưu")
st.caption(
    "Chỉ số được tính trên toàn bộ tập kiểm thử của từng mô hình. STGCN dùng lần chạy seed 42. "
    "Cách chia tập và quy tắc mặt nạ có thể khác nhau giữa các mô hình."
)
model_rows, model_errors = load_metric_rows(tuple(MODEL_ARTIFACT_NAMES.items()))
if model_rows:
    model_metrics = pd.DataFrame(model_rows)
    show_metric_bars(model_metrics, "Chỉ số mô hình", "saved_model_metrics")
    show_metrics_table(model_metrics)
for error in model_errors:
    st.warning(error)

st.divider()
st.subheader("Baseline đơn giản có sẵn")
st.caption("Nguồn: các tệp chỉ số baseline trong results/PEMS08/metrics/.")
baseline_rows, baseline_errors = load_metric_rows((
    ("Naive historical average", "naive_historical_average"),
    ("Naive persistence", "naive_persistence"),
))
if baseline_rows:
    baseline_metrics = pd.DataFrame(baseline_rows)
    show_metric_bars(baseline_metrics, "Chỉ số baseline", "naive_baseline_metrics")
    show_metrics_table(baseline_metrics)
for error in baseline_errors:
    st.warning(f"Không đọc được baseline: {error}")

st.divider()
st.subheader("Lần chạy STGCN · Seed 42")
run_path = RESULTS_DIR / "metrics" / "stgcn_pems08_seed42.json"
try:
    run = json.loads(run_path.read_text(encoding="utf-8"))
except (OSError, ValueError) as error:
    st.info(f"Chưa đọc được kết quả lần chạy STGCN. {error}")
else:
    cards = st.columns(4)
    cards[0].metric("Epoch tốt nhất", run["best_epoch"])
    for column, name in zip(cards[1:], ["MAE", "RMSE", "MAPE"]):
        suffix = "%" if name == "MAPE" else ""
        column.metric(name, f"{run['overall'][name]:.2f}{suffix}")
    metric = st.segmented_control(
        "Sai số theo tầm dự báo", ["MAE", "RMSE", "MAPE"], default="MAE", required=True,
    )
    horizon = pd.DataFrame.from_dict(run["horizon"], orient="index")
    horizon.index = horizon.index.str.removesuffix("min").astype(int)
    horizon = horizon.sort_index()
    suffix = "%" if metric == "MAPE" else ""
    values = horizon[metric]
    padding = max((values.max() - values.min()) * 0.14, 0.01)
    color = TREND_COLORS[metric]
    fig = go.Figure(go.Scatter(
        x=horizon.index.tolist(),
        y=values.tolist(),
        mode="lines+markers+text",
        line=dict(color=color, width=4, shape="spline", smoothing=0.5),
        marker=dict(size=9, color=color),
        texttemplate=f"%{{y:.2f}}{suffix}",
        textposition="top center",
        textfont=dict(color="#483c33", size=13),
        hovertemplate=f"<b>%{{x}} phút</b><br>{metric}: %{{y:.2f}}{suffix}<extra></extra>",
    ))
    fig.update_xaxes(
        title_text="Tầm dự báo (phút)",
        tickvals=horizon.index.tolist(),
        range=[horizon.index.min() - 4, horizon.index.max() + 4],
    )
    fig.update_yaxes(
        title_text=metric,
        range=[max(0, values.min() - padding), values.max() + padding * 1.6],
        ticksuffix=suffix,
    )
    show_evaluation_chart(fig, "stgcn_horizon", height=345, paper="#ffffff", grid="#ede8e4")
    st.caption("Nguồn: results/PEMS08/metrics/stgcn_pems08_seed42.json.")
