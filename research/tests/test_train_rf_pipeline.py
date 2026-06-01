import unittest

import pandas as pd
from sklearn.model_selection import LeaveOneOut

from research.feature_extraction import FEATURE_COLUMNS
from research.train_rf import (
    DEFAULT_CV_SPLITS,
    DEFAULT_CV_METHOD,
    DEFAULT_N_JOBS,
    DEFAULT_RANDOM_SEARCH_ITER,
    DEFAULT_TARGET,
    build_evaluation_comparison_table,
    build_combined_dataset,
    build_cv_splitter,
    build_feature_importance_table,
    format_evaluation_comparison_for_terminal,
    format_elapsed_time,
    get_feature_columns,
    parse_args,
    save_train_test_outputs,
    top_feature_names,
    write_evaluation_report,
)


class CombinedDatasetTest(unittest.TestCase):
    def test_default_target_is_converted_total_chlorophyll(self):
        self.assertEqual(DEFAULT_TARGET, "klorofil total konversi")

    def test_training_n_jobs_can_be_configured_from_cli(self):
        self.assertEqual(DEFAULT_N_JOBS, 16)

        args = parse_args(["--n-jobs", "20"])

        self.assertEqual(args.n_jobs, 20)

    def test_cv_splits_can_be_configured_from_cli(self):
        self.assertEqual(DEFAULT_CV_SPLITS, 5)

        args = parse_args(["--cv-splits", "3"])

        self.assertEqual(args.cv_splits, 3)

    def test_uses_leave_one_out_cross_validation(self):
        splitter = build_cv_splitter()

        self.assertEqual(DEFAULT_CV_METHOD, "leave_one_out")
        self.assertIsInstance(splitter, LeaveOneOut)
        self.assertEqual(splitter.get_n_splits([[1], [2], [3]]), 3)

    def test_random_search_iter_can_be_configured_from_cli(self):
        self.assertEqual(DEFAULT_RANDOM_SEARCH_ITER, 40)

        args = parse_args(["--random-search-iter", "12"])

        self.assertEqual(args.random_search_iter, 12)

    def test_verbose_can_be_configured_from_cli(self):
        args = parse_args(["--verbose", "2"])

        self.assertEqual(args.verbose, 2)

    def test_formats_elapsed_training_time(self):
        self.assertEqual(format_elapsed_time(42.25), "42.25 detik")
        self.assertEqual(format_elapsed_time(125.4), "2 menit 5 detik")
        self.assertEqual(format_elapsed_time(3725.4), "1 jam 2 menit 5 detik")

    def test_uses_requested_feature_columns_only(self):
        df = pd.DataFrame(columns=["Sampel", *FEATURE_COLUMNS, "mean_R", "std_R", "label"])

        self.assertEqual(get_feature_columns(df), FEATURE_COLUMNS)

    def test_builds_sorted_feature_importance_table(self):
        table = build_feature_importance_table(["R_mean", "G_mean", "B_mean"], [0.2, 0.5, 0.3])

        self.assertEqual(table["feature"].tolist(), ["G_mean", "B_mean", "R_mean"])
        self.assertEqual(table["rank"].tolist(), [1, 2, 3])

    def test_selects_top_feature_names(self):
        table = pd.DataFrame(
            {
                "rank": [1, 2, 3],
                "feature": ["G_mean", "B_mean", "R_mean"],
                "importance": [0.5, 0.3, 0.2],
            }
        )

        self.assertEqual(top_feature_names(table, 2), ["G_mean", "B_mean"])

    def test_saves_train_test_and_prediction_files(self):
        with self.subTest("save outputs"):
            train_df = pd.DataFrame({"R_mean": [1.0, 2.0], DEFAULT_TARGET: [10.0, 20.0]})
            test_df = pd.DataFrame({"R_mean": [3.0], DEFAULT_TARGET: [30.0]})
            predictions = [29.5]

            paths = save_train_test_outputs(
                train_df=train_df,
                test_df=test_df,
                y_test=test_df[DEFAULT_TARGET],
                y_pred=predictions,
                output_dir="research/models/test_artifacts",
                target_col=DEFAULT_TARGET,
            )

            saved_test_predictions = pd.read_csv(paths["test_predictions"])
            self.assertEqual(saved_test_predictions["actual"].tolist(), [30.0])
            self.assertEqual(saved_test_predictions["predicted"].tolist(), [29.5])

    def test_writes_readable_evaluation_report(self):
        metrics = {
            "target": DEFAULT_TARGET,
            "rows_before_average": {"basah": 10, "kering": 20},
            "rows_after_average": {"basah": 2, "kering": 2, "combined": 4},
            "averaging_method": "group_by_Sampel_and_condition",
            "feature_count": 2,
            "best_params": {"n_estimators": 100},
            "train_cv_best_mae": 0.8,
            "combined_loo": {"r2": 0.7, "accuracy_percent": 70.0, "mae": 1.0, "rmse": 1.2},
            "train": {"r2": 0.95, "accuracy_percent": 95.0, "mae": 0.5, "rmse": 0.8},
            "holdout": {"r2": 0.9, "accuracy_percent": 90.0, "mae": 1.0, "rmse": 1.2},
            "train_test_files": {
                "train_split": "research/models/train_test_split/train_split.csv",
                "test_split": "research/models/train_test_split/test_split.csv",
                "test_predictions": "research/models/train_test_split/test_predictions.csv",
            },
            "best_selected_model": None,
        }
        importance_table = pd.DataFrame(
            {"rank": [1], "feature": ["R_mean"], "importance": [0.5]}
        )

        report_path = write_evaluation_report(
            metrics=metrics,
            importance_table=importance_table,
            output_path="research/models/test_artifacts/evaluation_report.txt",
        )

        with open(report_path, encoding="utf-8") as report_file:
            report = report_file.read()
        self.assertIn("LAPORAN EVALUASI MODEL", report)
        self.assertIn("Holdout / test R2", report)

    def test_builds_train_test_evaluation_comparison_table(self):
        full_metrics = {
            "train": {"r2": 0.96, "accuracy_percent": 96.0, "mae": 0.4, "rmse": 0.5},
            "holdout": {"r2": 0.94, "accuracy_percent": 94.0, "mae": 0.5, "rmse": 0.6},
            "combined_loo": {"r2": 0.93, "accuracy_percent": 93.0, "mae": 0.55, "rmse": 0.65},
        }
        selected_metrics = {
            "feature_count": 20,
            "train": {"r2": 0.95, "accuracy_percent": 95.0, "mae": 0.45, "rmse": 0.55},
            "holdout": {"r2": 0.92, "accuracy_percent": 92.0, "mae": 0.6, "rmse": 0.7},
            "combined_loo": {"r2": 0.91, "accuracy_percent": 91.0, "mae": 0.65, "rmse": 0.75},
        }

        comparison = build_evaluation_comparison_table(
            full_metrics=full_metrics,
            selected_metrics=selected_metrics,
            full_feature_count=28,
        )

        self.assertEqual(comparison["model"].tolist(), ["full_features", "full_features", "selected_features", "selected_features"])
        self.assertEqual(comparison["split"].tolist(), ["train", "test", "train", "test"])
        self.assertEqual(comparison["feature_count"].tolist(), [28, 28, 20, 20])

    def test_formats_evaluation_comparison_for_terminal(self):
        evaluation = pd.DataFrame(
            [
                {
                    "model": "full_features",
                    "split": "test",
                    "feature_count": 28,
                    "r2": 0.5158035502464405,
                    "accuracy_percent": 51.58035502464406,
                    "mae": 0.6988643866021201,
                    "rmse": 0.7911754493208154,
                }
            ]
        )

        table = format_evaluation_comparison_for_terminal(evaluation)

        self.assertIn("model", table)
        self.assertIn("features", table)
        self.assertIn("full_features", table)
        self.assertIn("0.5158", table)
        self.assertIn("51.58%", table)

    def test_averages_each_condition_by_sample_before_combining(self):
        basah = pd.DataFrame(
            {
                "Sampel": ["B1"] * 3 + ["B2"] * 2,
                "gambar": [f"basah_{i}.png" for i in range(5)],
                "Berat": [1] * 5,
                "Volume": [1] * 5,
                "FP": [1] * 5,
                "A665": [1] * 5,
                "A649": [1] * 5,
                "klorofil total": [10] * 3 + [20] * 2,
                "klorofil total konversi": [1] * 3 + [2] * 2,
                "R_mean": list(range(5)),
                "R_std": [1] * 5,
            }
        )
        kering = pd.DataFrame(
            {
                "Sampel": ["K1"] * 10 + ["K2"] * 10,
                "gambar": [f"kering_{i}.png" for i in range(20)],
                "Berat": [1] * 20,
                "Volume": [1] * 20,
                "FP": [1] * 20,
                "A665": [1] * 20,
                "A649": [1] * 20,
                "klorofil total": [30] * 10 + [40] * 10,
                "klorofil total konversi": [3] * 10 + [4] * 10,
                "R_mean": list(range(20)),
                "R_std": [2] * 20,
            }
        )

        combined = build_combined_dataset(
            basah_df=basah,
            kering_df=kering,
        )

        self.assertEqual(len(combined), 4)
        self.assertEqual(combined["condition"].tolist(), ["basah", "basah", "kering", "kering"])
        self.assertEqual(combined["R_mean"].tolist(), [1.0, 3.5, 4.5, 14.5])
        self.assertEqual(combined["klorofil total konversi"].tolist(), [1.0, 2.0, 3.0, 4.0])


if __name__ == "__main__":
    unittest.main()
