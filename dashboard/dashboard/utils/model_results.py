from dataclasses import dataclass
from zipfile import BadZipFile

import numpy as np
import streamlit as st

from dashboard.config import EXPECTED_SENSOR_COUNT, MODEL_OPTIONS, REPO_ROOT

AGCRN_MAPE_MASK_VALUE = 0.0
RESULTS_DIR = REPO_ROOT / "results" / "PEMS08"
MODEL_ARTIFACT_NAMES = {
    MODEL_OPTIONS[0]: "stgcn_pems08_seed42",
    "Graph WaveNet": "graph_wavenet",
    "AGCRN": "agcrn",
    "STGODE": "stgode",
    "STAEformer": "staeformer",
}
METRIC_MASKS = {
    MODEL_OPTIONS[0]: (0.0, None),
    "Graph WaveNet": (0.0, None),
    "AGCRN": (None, AGCRN_MAPE_MASK_VALUE),
    "STGODE": (0.5, None),
    "STAEformer": (0.0, None),
}


@dataclass(frozen=True)
class ModelResult:
    predictions: np.ndarray | None
    truths: np.ndarray | None
    source: str
    error: str | None
    preview: bool = False


_PREDICTION_ARCHIVES = {
    "Graph WaveNet": (
        REPO_ROOT / "baselines" / "Graph-WaveNet" / "garage" / "pems08_predictions.npz",
        "predictions",
        "truths",
    ),
    "STGODE": (
        REPO_ROOT / "baselines" / "STGODE" / "STGODE" / "stgode_pems08_test.npz",
        "preds",
        "truths",
    ),
    "STAEformer": (
        REPO_ROOT / "baselines" / "STAEformer copy" / "predictions" / "PEMS08_predictions.npz",
        "predictions",
        "truths",
    ),
}
_AGCRN_PREDICTIONS = REPO_ROOT / "baselines" / "AGCRN" / "model" / "PEMSD8_pred.npy"
_AGCRN_TRUTHS = _AGCRN_PREDICTIONS.with_name("PEMSD8_true.npy")


@st.cache_data(show_spinner=False)
def _read_npz_predictions(
    path: str,
    prediction_key: str,
    truth_key: str,
    modified_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    del modified_ns
    with np.load(path, allow_pickle=False) as archive:
        predictions = np.asarray(archive[prediction_key], dtype=np.float32)
        truths = np.asarray(archive[truth_key], dtype=np.float32)

    return predictions, truths


@st.cache_data(show_spinner=False)
def _read_agcrn_predictions(
    prediction_path: str,
    truth_path: str,
    prediction_mtime_ns: int,
    truth_mtime_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    del prediction_mtime_ns, truth_mtime_ns
    predictions = np.load(prediction_path, allow_pickle=False)
    truths = np.load(truth_path, allow_pickle=False)
    if (
        predictions.ndim != 4
        or truths.ndim != 4
        or predictions.shape[-1] != 1
        or truths.shape[-1] != 1
    ):
        raise ValueError("Expected AGCRN predictions and truths shaped (windows, 12, sensors, 1).")
    return predictions[..., 0].transpose(0, 2, 1), truths[..., 0].transpose(0, 2, 1)


def _validate_predictions(
    predictions: np.ndarray,
    truths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if predictions.shape != truths.shape:
        raise ValueError(
            f"Prediction and truth shapes differ: {predictions.shape} != {truths.shape}."
        )
    if (
        predictions.ndim != 3
        or predictions.shape[0] == 0
        or predictions.shape[1] != EXPECTED_SENSOR_COUNT
        or predictions.shape[2] < 12
    ):
        raise ValueError(
            "Expected predictions and truths shaped "
            f"(windows, {EXPECTED_SENSOR_COUNT}, at least 12), got {predictions.shape}."
        )
    return predictions, truths


def load_model_results(model: str, *, allow_preview: bool = True) -> ModelResult:
    artifact_name = MODEL_ARTIFACT_NAMES.get(model)
    if artifact_name is None:
        message = f"No saved test-prediction file is configured for {model}."
        return ModelResult(None, None, message, message)

    full_path = RESULTS_DIR / "predictions" / f"{artifact_name}.npz"
    preview_path = RESULTS_DIR / "forecast_previews" / f"{artifact_name}.npz"
    if full_path.is_file():
        path, prediction_key, truth_key = full_path, "predictions", "truths"
    elif model in _PREDICTION_ARCHIVES and _PREDICTION_ARCHIVES[model][0].is_file():
        path, prediction_key, truth_key = _PREDICTION_ARCHIVES[model]
    elif model == "AGCRN" and _AGCRN_PREDICTIONS.is_file() and _AGCRN_TRUTHS.is_file():
        source = f"{_AGCRN_PREDICTIONS} and {_AGCRN_TRUTHS}"
        try:
            predictions, truths = _read_agcrn_predictions(
                str(_AGCRN_PREDICTIONS),
                str(_AGCRN_TRUTHS),
                _AGCRN_PREDICTIONS.stat().st_mtime_ns,
                _AGCRN_TRUTHS.stat().st_mtime_ns,
            )
            predictions, truths = _validate_predictions(predictions, truths)
        except (OSError, ValueError) as error:
            return ModelResult(None, None, source, f"Could not read prediction artifact: {error}")
        return ModelResult(predictions, truths, source, None)
    elif allow_preview and preview_path.is_file():
        path, prediction_key, truth_key = preview_path, "predictions", "truths"
    else:
        return ModelResult(None, None, str(full_path), f"Missing artifact: {full_path}")

    try:
        modified_ns = path.stat().st_mtime_ns
        predictions, truths = _read_npz_predictions(
            str(path),
            prediction_key,
            truth_key,
            modified_ns,
        )
        predictions, truths = _validate_predictions(predictions, truths)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        return ModelResult(None, None, str(path), f"Could not read prediction artifact: {error}")

    return ModelResult(predictions, truths, str(path), None, preview=path == preview_path)


def calculate_metrics(
    predicted: np.ndarray,
    actual: np.ndarray,
    mask_value: float | None = None,
    *,
    mape_mask_value: float | None = None,
) -> dict[str, float]:
    predicted = np.asarray(predicted, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if predicted.shape != actual.shape or predicted.ndim != 1:
        raise ValueError("Predictions and actual values must be one-dimensional arrays of equal size.")

    valid = np.isfinite(predicted) & np.isfinite(actual)
    if mask_value is not None:
        valid &= actual > mask_value
    if not valid.any():
        raise ValueError("No matching finite prediction and actual values are available.")

    valid_actual = actual[valid]
    errors = predicted[valid] - valid_actual
    mape_valid = valid_actual != 0
    if mape_mask_value is not None:
        mape_valid &= valid_actual > mape_mask_value
    if not mape_valid.any():
        raise ValueError("No eligible actual values are available for MAPE.")

    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(np.square(errors)))),
        "MAPE": float(
            np.mean(
                np.abs(errors[mape_valid] / valid_actual[mape_valid])
            )
            * 100
        ),
    }
