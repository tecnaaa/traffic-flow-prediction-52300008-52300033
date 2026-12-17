import numpy as np
import plotly.express as px
import streamlit as st

from dashboard.components.charts import BLUE, display_chart, show_forecast_comparison
from dashboard.components.layout import page_heading
from dashboard.config import EXPECTED_SENSOR_COUNT, MODEL_OPTIONS, SAMPLE_MINUTES
from dashboard.utils.model_results import METRIC_MASKS, calculate_metrics, load_model_results


page_heading(
    "Dự báo trên tập kiểm thử",
    "Đối chiếu dự báo đã lưu với lưu lượng thực tế theo cảm biến và tầm dự báo.",
)
controls = st.columns(3)
model = controls[0].selectbox("Mô hình", MODEL_OPTIONS, key="forecast_model")
sensor = controls[1].selectbox("Cảm biến", range(EXPECTED_SENSOR_COUNT))

result = load_model_results(model)
if result.error or result.predictions is None or result.truths is None:
    st.info("Chưa có dữ liệu dự báo kiểm thử khả dụng cho mô hình này.")
    st.code(result.source, language=None)
    if result.error and not result.error.startswith("Missing artifact:"):
        st.caption(result.error)
    st.caption("Xem mục 5 trong README để nạp tệp dự báo.")
    st.page_link("pages/model_evaluation.py", label="Xem kết quả đánh giá đã lưu",
                 icon=":material/leaderboard:")
    st.stop()

horizon = controls[2].selectbox(
    "Tầm dự báo", range(1, 13), index=11, format_func=lambda steps: f"{steps * SAMPLE_MINUTES} phút",
)
predicted = result.predictions[:, sensor, horizon - 1]
actual = result.truths[:, sensor, horizon - 1]
if result.preview:
    st.caption(
        f"Bản xem trước gồm {len(actual):,} cửa sổ đầu của tập kiểm thử. "
        "Xem trang Đánh giá mô hình để biết sai số trên toàn bộ tập kiểm thử."
    )
try:
    mask_value, mape_mask_value = METRIC_MASKS[model]
    metrics = calculate_metrics(
        predicted, actual, mask_value=mask_value, mape_mask_value=mape_mask_value,
    )
except ValueError:
    st.info("Cảm biến này không đủ giá trị thực tế hợp lệ để tính sai số.")
else:
    for column, (name, value) in zip(st.columns(3), metrics.items()):
        column.metric(name, f"{value:.2f}" + ("%" if name == "MAPE" else ""))
    if not result.preview:
        st.caption(f"Sai số trên toàn bộ {len(actual):,} cửa sổ kiểm thử của cảm biến và tầm dự báo đã chọn.")

first, last = 0, len(actual) - 1
if last > 0:
    first, last = st.slider("Khoảng cửa sổ hiển thị", 0, last, (0, min(last, 287)), key=f"forecast_{model}")
selection = slice(first, last + 1)
comparison_tab, residual_tab = st.tabs(["Thực tế và dự báo", "Sai số theo cửa sổ"])
with comparison_tab:
    show_forecast_comparison(
        actual[selection], predicted[selection], sensor, horizon * SAMPLE_MINUTES,
        "test_forecast", start_sample=first,
    )
with residual_tab:
    residuals = predicted[selection] - actual[selection]
    fig = px.line(
        x=np.arange(first, last + 1), y=residuals,
        labels={"x": "Cửa sổ kiểm thử", "y": "Dự báo − thực tế (xe/5 phút)"},
        color_discrete_sequence=[BLUE],
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#8998ad")
    display_chart(fig, "test_residuals")
st.caption(f"Nguồn dự báo: {result.source}")
