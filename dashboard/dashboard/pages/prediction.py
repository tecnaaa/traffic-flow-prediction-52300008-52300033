import streamlit as st

from dashboard.components.charts import show_forecast_comparison, show_sensor_timeseries
from dashboard.components.layout import render_data_status
from dashboard.config import MODEL_OPTIONS, SAMPLE_MINUTES
from dashboard.utils.data import load_data
from dashboard.utils.model_results import calculate_metrics, load_model_results


st.title("PeMSD8 Test Forecasts")
st.caption(
    "Compare saved model forecasts with ground truth from held-out test windows. "
    "These are benchmark outputs, not live forecasts."
)
bundle = load_data()
render_data_status(bundle)

if bundle.tensor is None:
    st.stop()

tensor = bundle.tensor
controls = st.columns(3)
sensor_id = controls[0].selectbox("Sensor", range(tensor.shape[1]))
model = controls[1].selectbox("Model", MODEL_OPTIONS)
horizon_steps = controls[2].selectbox(
    "Forecast horizon",
    [1, 2, 4, 12],
    format_func=lambda steps: f"{steps * SAMPLE_MINUTES} minutes",
)

result = load_model_results(model)
if result.error or result.predictions is None or result.truths is None:
    error = result.error or "Prediction arrays are unavailable."
    st.warning(f"Saved forecast for **{model}** is unavailable: {error}")
    st.info(
        "Run the model's PeMSD8 test/evaluation command to create its forecast "
        "artifact. The observed history below is shown only as context."
    )
else:
    predictions = result.predictions[:, sensor_id, horizon_steps - 1]
    truths = result.truths[:, sensor_id, horizon_steps - 1]
    try:
        sensor_metrics = calculate_metrics(predictions, truths)
    except ValueError:
        st.info("Metrics are unavailable because this sensor has no non-zero test traffic at this horizon.")
    else:
        metric_columns = st.columns(3)
        metric_columns[0].metric("MAE", f"{sensor_metrics['MAE']:.2f}")
        metric_columns[1].metric("RMSE", f"{sensor_metrics['RMSE']:.2f}")
        metric_columns[2].metric("MAPE", f"{sensor_metrics['MAPE']:.2f}%")
    show_forecast_comparison(
        truths,
        predictions,
        sensor_id,
        horizon_steps * SAMPLE_MINUTES,
        "prediction_test_forecasts",
    )
    st.caption(
        f"Showing {len(truths):,} rolling test windows at a "
        f"{horizon_steps * SAMPLE_MINUTES}-minute forecast lead."
    )

with st.expander("Recent observed flow (context)"):
    start_step = max(0, tensor.shape[0] - 288)
    show_sensor_timeseries(
        tensor,
        sensor_id,
        0,
        "Flow",
        start_step,
        tensor.shape[0] - 1,
        "prediction_sensor_history",
    )
