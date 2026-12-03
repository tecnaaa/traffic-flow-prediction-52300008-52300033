from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st

from dashboard.config import MODEL_OPTIONS, REPO_ROOT


@dataclass(frozen=True)
class ModelResults:
    predictions: np.ndarray | None
    truths: np.ndarray | None
    source: str
    error: str | None = None


def _artifact_paths(model: str) -> tuple[Path, ...]:
    if model == MODEL_OPTIONS[0]:
        return (REPO_ROOT / "results" / "PEMS08" / "predictions" / "stgcn_pems08_seed42.npz",)
    if model == MODEL_OPTIONS[1]:
        return (REPO_ROOT / "baselines" / "Graph-WaveNet" / "garage" / "pems08_predictions.npz",)
    if model == MODEL_OPTIONS[2]:
        model_dir = REPO_ROOT / "baselines" / "AGCRN" / "model"
        return (model_dir / "PEMSD8_pred.npy", model_dir / "PEMSD8_true.npy")
    if model == MODEL_OPTIONS[3]:
        return (REPO_ROOT / "baselines" / "STGODE" / "STGODE" / "stgode_pems08_test.npz",)
    if model == MODEL_OPTIONS[4]:
        return (REPO_ROOT / "baselines" / "STAEformer" / "predictions" / "PEMS08_predictions.npz",)
    raise ValueError(f"Unknown model: {model}")


def _artifact_stamp(paths: tuple[Path, ...]) -> tuple[tuple[str, int, int], ...]:
    stamps = []
    for path in paths:
        try:
            stat = path.stat()
        except FileNotFoundError:
            stamps.append((str(path), 0, 0))
        else:
            stamps.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(stamps)


def _display_path(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


@st.cache_data(show_spinner=False)
def _load_model_results(
    model: str, stamps: tuple[tuple[str, int, int], ...]
) -> ModelResults:
    del stamps
    paths = _artifact_paths(model)
    missing = [path for path in paths if not path.is_file()]
    source = ", ".join(_display_path(path) for path in paths)
    if missing:
        missing_paths = ", ".join(_display_path(path) for path in missing)
        return ModelResults(None, None, source, f"Missing artifact: {missing_paths}")

    try:
        if model == MODEL_OPTIONS[2]:
            predictions = np.load(paths[0], allow_pickle=False)
            truths = np.load(paths[1], allow_pickle=False)
        else:
            with np.load(paths[0], allow_pickle=False) as archive:
                prediction_key = "preds" if model == MODEL_OPTIONS[3] else "predictions"
                predictions = np.asarray(archive[prediction_key])
                truths = np.asarray(archive["truths"])
    except (OSError, ValueError, EOFError, KeyError) as exc:
        return ModelResults(None, None, source, f"Could not read forecast artifact: {exc}")

    if model == MODEL_OPTIONS[2]:
        if (
            predictions.ndim != 4
            or truths.ndim != 4
            or predictions.shape[-1] != 1
            or truths.shape[-1] != 1
        ):
            return ModelResults(None, None, source, "AGCRN arrays must have shape (samples, horizon, sensors, 1).")
        predictions = predictions[..., 0].transpose(0, 2, 1)
        truths = truths[..., 0].transpose(0, 2, 1)

    predictions = np.asarray(predictions, dtype=np.float32)
    truths = np.asarray(truths, dtype=np.float32)
    if predictions.ndim != 3 or truths.ndim != 3:
        return ModelResults(None, None, source, "Forecast arrays must have shape (samples, sensors, horizon).")
    if predictions.shape != truths.shape:
        return ModelResults(
            None,
            None,
            source,
            f"Prediction shape {predictions.shape} does not match truth shape {truths.shape}.",
        )
    if predictions.shape[0] == 0 or predictions.shape[1] != 170 or predictions.shape[2] < 12:
        return ModelResults(
            None,
            None,
            source,
            f"Forecast shape {predictions.shape} must contain test samples, 170 sensors, and 12 horizons.",
        )
    if not np.isfinite(predictions).all() or not np.isfinite(truths).all():
        return ModelResults(None, None, source, "Forecast arrays contain non-finite values.")

    return ModelResults(predictions, truths, source)


def load_model_results(model: str) -> ModelResults:
    paths = _artifact_paths(model)
    return _load_model_results(model, _artifact_stamp(paths))


def calculate_metrics(predictions: np.ndarray, truths: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(predictions) & np.isfinite(truths)
    mae_mask = valid & (np.abs(truths) > 0.5)
    mape_mask = valid & (truths > 0.5)
    if not mae_mask.any() or not mape_mask.any():
        raise ValueError("No valid non-zero truth values are available for evaluation.")

    errors = predictions - truths
    mae = float(np.abs(errors[mae_mask]).mean())
    rmse = float(np.sqrt(np.square(errors[mae_mask]).mean()))
    mape = float((np.abs(errors[mape_mask]) / truths[mape_mask]).mean() * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}
