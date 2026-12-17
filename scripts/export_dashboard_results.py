"""Refresh portable dashboard results from the five full forecast archives."""

import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))

from dashboard.config import MODEL_OPTIONS
from dashboard.utils.model_results import (
    METRIC_MASKS,
    MODEL_ARTIFACT_NAMES,
    RESULTS_DIR,
    calculate_metrics,
    load_model_results,
)

PREVIEW_WINDOWS = 288
HORIZON_STEPS = (1, 2, 4, 12)


def main() -> None:
    previews = {}
    reference_metrics = {}
    for model, artifact_name in MODEL_ARTIFACT_NAMES.items():
        result = load_model_results(model, allow_preview=False)
        if result.error or result.predictions is None or result.truths is None:
            raise SystemExit(f"{model}: {result.error}")
        predicted = result.predictions[:, :, :12]
        actual = result.truths[:, :, :12]
        previews[artifact_name] = (
            predicted[:PREVIEW_WINDOWS].copy(), actual[:PREVIEW_WINDOWS].copy(),
        )
        if model == MODEL_OPTIONS[0]:
            continue
        mask_value, mape_mask_value = METRIC_MASKS[model]

        def metrics(forecast: np.ndarray, truth: np.ndarray) -> dict[str, float]:
            return calculate_metrics(
                forecast.reshape(-1), truth.reshape(-1),
                mask_value=mask_value, mape_mask_value=mape_mask_value,
            )

        reference_metrics[artifact_name] = {
            "model": model,
            "dataset": "pems08",
            "test_windows": len(actual),
            "source": result.source.replace(f"{ROOT}{os.sep}", "").replace(os.sep, "/"),
            "mask_value": mask_value,
            "mape_mask_value": mape_mask_value,
            "overall": metrics(predicted, actual),
            "horizon": {
                f"{step * 5}min": metrics(predicted[:, :, step - 1], actual[:, :, step - 1])
                for step in HORIZON_STEPS
            },
        }

    preview_dir = RESULTS_DIR / "forecast_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for artifact_name, (predicted, actual) in previews.items():
        np.savez_compressed(preview_dir / f"{artifact_name}.npz", predictions=predicted, truths=actual)
    for artifact_name, result in reference_metrics.items():
        path = RESULTS_DIR / "metrics" / f"{artifact_name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(previews)} previews and {len(reference_metrics)} reference-model metrics.")


if __name__ == "__main__":
    main()
