import json
import tempfile
import unittest
from pathlib import Path

from research.refit_best_model import (
    _load_source_best_params,
    _resolve_model_candidate,
    parse_args,
)


class RefitBestModelTest(unittest.TestCase):
    def test_parse_args_supports_best_model_options(self):
        args = parse_args(
            [
                "--best-model-json",
                "research/models/custom_best_model.json",
                "--best-model-label",
                "selected_features",
                "--n-jobs",
                "4",
            ]
        )

        self.assertEqual(args.best_model_json, "research/models/custom_best_model.json")
        self.assertEqual(args.best_model_label, "selected_features")
        self.assertEqual(args.n_jobs, 4)

    def test_resolve_model_candidate_auto_uses_best_model(self):
        marker = {
            "best_model": {"model_label": "selected_features"},
            "candidates": [
                {"model_label": "full_features"},
                {"model_label": "selected_features"},
            ],
        }

        candidate = _resolve_model_candidate(marker, model_label="auto")
        self.assertEqual(candidate["model_label"], "selected_features")

    def test_load_source_best_params_reads_metrics(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            metrics_path = Path(tmp_dir) / "metrics_selected.json"
            metrics_payload = {
                "best_params": {
                    "n_estimators": 500,
                    "max_depth": None,
                    "bootstrap": False,
                }
            }
            metrics_path.write_text(json.dumps(metrics_payload), encoding="utf-8")

            loaded_metrics, best_params = _load_source_best_params(str(metrics_path))

            self.assertEqual(loaded_metrics["best_params"]["n_estimators"], 500)
            self.assertEqual(best_params["bootstrap"], False)


if __name__ == "__main__":
    unittest.main()
