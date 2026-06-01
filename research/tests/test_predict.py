import unittest
import tempfile
from pathlib import Path
import os

from research.predict import (
    average_feature_rows,
    collect_image_paths,
    default_model_paths,
    infer_condition_from_path,
    resolve_batch_size,
)


class PredictCliTest(unittest.TestCase):
    def test_defaults_to_selected_model_when_marker_missing(self):
        current_dir = os.getcwd()
        try:
            with tempfile.TemporaryDirectory(dir=".") as temp_dir:
                os.chdir(temp_dir)
                model_path, features_path = default_model_paths()
        finally:
            os.chdir(current_dir)

        self.assertEqual(model_path, "research/models/rf_model_selected.joblib")
        self.assertEqual(features_path, "research/models/features_selected.joblib")

    def test_averages_feature_rows_before_prediction(self):
        rows = [
            {"R_mean": 10.0, "G_mean": 20.0},
            {"R_mean": 20.0, "G_mean": 30.0},
            {"R_mean": 30.0, "G_mean": 40.0},
        ]

        averaged = average_feature_rows(rows)

        self.assertEqual(averaged, {"R_mean": 20.0, "G_mean": 30.0})

    def test_resolves_default_batch_size_from_condition(self):
        self.assertIsNone(resolve_batch_size("kering", None))
        self.assertIsNone(resolve_batch_size("basah", None))
        self.assertEqual(resolve_batch_size("kering", 3), 3)

    def test_infers_condition_from_path(self):
        self.assertEqual(infer_condition_from_path(Path("images_masked/kering")), "kering")
        self.assertEqual(infer_condition_from_path(Path("images_masked/basah")), "basah")
        self.assertIsNone(infer_condition_from_path(Path("images_masked/other")))

    def test_collects_sorted_images_with_batch_limit(self):
        with tempfile.TemporaryDirectory(dir=".") as temp_dir:
            folder = Path(temp_dir)
            for name in ["b.png", "a.png", "c.txt", "c.jpg"]:
                (folder / name).write_text("", encoding="utf-8")

            paths = collect_image_paths(image_dir=folder, batch_size=2)

        self.assertEqual([Path(path).name for path in paths], ["a.png", "b.png"])


if __name__ == "__main__":
    unittest.main()
