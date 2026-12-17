import json

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import BLUE, TEAL, display_chart
from dashboard.components.layout import page_heading
from dashboard.config import MODEL_OPTIONS, MODEL_REPORT_FILE, REPO_ROOT


page_heading(
    "Đánh giá mô hình",
    "So sánh sai số dự báo trên tập kiểm thử PeMSD8. Giá trị thấp hơn tương ứng với sai số thấp hơn.",
)
try:
    report = json.loads(MODEL_REPORT_FILE.read_text(encoding="utf-8"))
except (OSError, ValueError) as error:
    st.error(f"Không đọc được bảng kết quả Chương 4. {error}")
    st.stop()

report_tab, run_tab = st.tabs(["Bảng kết quả Chương 4", "Lần chạy STGCN · Seed 42"])
with report_tab:
    metrics = pd.DataFrame(report["metrics"])
    metric = st.radio("Chỉ số", ["MAE", "RMSE", "MAPE (%)", "MAE (60 min)"], horizontal=True)
    ordered = metrics.sort_values(metric, ascending=False)
    fig = px.bar(
        ordered, x=metric, y="Model", orientation="h", text_auto=".2f",
        color="Model", color_discrete_map={MODEL_OPTIONS[0]: BLUE},
        color_discrete_sequence=[TEAL], labels={"Model": "Mô hình", "MAE (60 min)": "MAE tại 60 phút"},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False, xaxis_range=[0, ordered[metric].max() * 1.19])
    display_chart(fig, "report_metrics", height=360)
    st.dataframe(
        metrics.rename(columns={"Model": "Mô hình", "MAE (60 min)": "MAE tại 60 phút"}),
        column_config={column: st.column_config.NumberColumn(format="%.2f") for column in
                       ["MAE", "RMSE", "MAPE (%)", "MAE tại 60 phút"]},
        hide_index=True, width="stretch",
    )
    st.caption(
        "Nguồn: bảng kết quả Chương 4. MAE, RMSE và MAPE được tổng hợp trên 12 bước dự báo. "
        "STGODE áp dụng mặt nạ khi tính sai số, AGCRN dùng giá trị không áp dụng mặt nạ."
    )

with run_tab:
    run_path = REPO_ROOT / "results" / "PEMS08" / "metrics" / "stgcn_pems08_seed42.json"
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
        metric = st.radio("Sai số theo tầm dự báo", ["MAE", "RMSE", "MAPE"], horizontal=True)
        horizon = pd.DataFrame.from_dict(run["horizon"], orient="index")
        horizon["Tầm dự báo (phút)"] = horizon.index.str.removesuffix("min").astype(int)
        horizon = horizon.sort_values("Tầm dự báo (phút)")
        fig = px.line(horizon, x="Tầm dự báo (phút)", y=metric, markers=True, color_discrete_sequence=[BLUE])
        fig.update_xaxes(tickvals=horizon["Tầm dự báo (phút)"])
        display_chart(fig, "stgcn_horizon", height=360)
        st.caption("Nguồn: results/PEMS08/metrics/stgcn_pems08_seed42.json.")
