import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from dashboard.config import MODEL_OPTIONS
from dashboard.utils import model_results


class ModelResultsTests(unittest.TestCase):
    def test_agcrn_output_is_normalized_to_sample_sensor_horizon(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "baselines" / "AGCRN" / "model"
            model_dir.mkdir(parents=True)
            predictions = np.arange(2 * 12 * 170, dtype=np.float32).reshape(2, 12, 170, 1)
            truths = predictions + 1
            np.save(model_dir / "PEMSD8_pred.npy", predictions)
            np.save(model_dir / "PEMSD8_true.npy", truths)

            with (
                mock.patch.object(model_results, "RESULTS_DIR", root),
                mock.patch.object(model_results, "_AGCRN_PREDICTIONS", model_dir / "PEMSD8_pred.npy"),
                mock.patch.object(model_results, "_AGCRN_TRUTHS", model_dir / "PEMSD8_true.npy"),
            ):
                result = model_results.load_model_results(MODEL_OPTIONS[2])

            self.assertIsNone(result.error)
            self.assertEqual(result.predictions.shape, (2, 170, 12))
            self.assertEqual(result.predictions[1, 10, 2], predictions[1, 2, 10, 0])
            self.assertEqual(result.truths[1, 10, 2], truths[1, 2, 10, 0])

    def test_missing_artifact_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(model_results, "RESULTS_DIR", Path(directory)):
                result = model_results.load_model_results(MODEL_OPTIONS[0])

        self.assertIsNone(result.predictions)
        self.assertIn("Missing artifact", result.error)

    def test_metrics_mask_near_zero_truths_and_return_mape_as_percent(self):
        predictions = np.array([[[1.0, 102.0], [3.0, 4.0]]])
        truths = np.array([[[0.0, 0.1], [2.0, 4.0]]])

        metrics = model_results.calculate_metrics(predictions.ravel(), truths.ravel(), mask_value=0.5)

        self.assertAlmostEqual(metrics["MAE"], 0.5)
        self.assertAlmostEqual(metrics["RMSE"], np.sqrt(0.5))
        self.assertAlmostEqual(metrics["MAPE"], 25)


if __name__ == "__main__":
    unittest.main()
