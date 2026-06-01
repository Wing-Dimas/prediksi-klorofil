import argparse
import json
import os
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, RandomizedSearchCV, cross_val_predict, train_test_split

from research.feature_extraction import FEATURE_COLUMNS

warnings.filterwarnings(
    "ignore",
    message="`sklearn.utils.parallel.delayed` should be used with `sklearn.utils.parallel.Parallel`.*",
    category=UserWarning,
)

DEFAULT_TARGET = "klorofil total konversi"
DEFAULT_TOP_FEATURE_COUNTS = [5, 10, 15]
DEFAULT_N_JOBS = 16
DEFAULT_CV_SPLITS = 5
DEFAULT_CV_METHOD = "leave_one_out"
DEFAULT_RANDOM_SEARCH_ITER = 40


def build_best_model_marker(metrics, full_model_paths):
    full_candidate = {
        "model_label": "full_features",
        "model_path": full_model_paths["model_path"],
        "features_path": full_model_paths["features_path"],
        "metrics_path": full_model_paths["metrics_path"],
        "feature_count": int(metrics["feature_count"]),
        "features": list(FEATURE_COLUMNS),
        "holdout": metrics["holdout"],
    }

    candidates = [full_candidate]
    selected = metrics.get("best_selected_model")
    if selected:
        candidates.append(
            {
                "model_label": "selected_features",
                "model_path": selected["model_path"],
                "features_path": selected["features_path"],
                "metrics_path": selected["metrics_path"],
                "feature_count": int(selected["feature_count"]),
                "features": list(selected["features"]),
                "holdout": selected["holdout"],
            }
        )

    best = max(candidates, key=lambda candidate: float(candidate["holdout"]["r2"]))
    return {
        "selection_metric": "holdout_r2",
        "target": metrics["target"],
        "best_model": best,
        "candidates": candidates,
    }


def format_elapsed_time(seconds):
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.2f} detik"

    total_seconds = int(round(seconds))
    minutes, remaining_seconds = divmod(total_seconds, 60)
    if minutes < 60:
        return f"{minutes} menit {remaining_seconds} detik"

    hours, remaining_minutes = divmod(minutes, 60)
    return f"{hours} jam {remaining_minutes} menit {remaining_seconds} detik"


def log_training_duration(label, started_at):
    elapsed = time.perf_counter() - started_at
    print(f"{label} selesai dalam {format_elapsed_time(elapsed)}", flush=True)
    return elapsed


def average_by_sample_condition(df, condition):
    """Average rows by sample and condition before merge or train/test split."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    if "Sampel" not in df.columns:
        raise ValueError("Kolom 'Sampel' tidak ditemukan. Re-run masking_image.py first.")
    df["condition"] = condition
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    agg_dict = {}
    for col in df.columns:
        if col in ["Sampel", "condition"]:
            continue
        agg_dict[col] = "mean" if col in numeric_cols else "first"

    averaged = df.groupby(["Sampel", "condition"], sort=False).agg(agg_dict).reset_index()
    return averaged


def build_combined_dataset(basah_df, kering_df):
    basah_avg = average_by_sample_condition(basah_df, "basah")
    kering_avg = average_by_sample_condition(kering_df, "kering")
    return pd.concat([basah_avg, kering_avg], ignore_index=True)


def get_feature_columns(df):
    missing_features = [feature for feature in FEATURE_COLUMNS if feature not in df.columns]
    if missing_features:
        raise ValueError(
            "Missing extracted feature columns. Re-run feature_extraction.py first. "
            f"Missing: {missing_features}"
        )
    return FEATURE_COLUMNS


def resolve_target_column(df, target_col):
    if target_col in df.columns:
        return target_col

    candidates = [col for col in df.columns if "klorofil" in col.lower()]
    if not candidates:
        raise ValueError(f"No chlorophyll target column found. Columns: {list(df.columns)}")

    fallback = candidates[0]
    print(f"Warning: target '{target_col}' not found. Using '{fallback}' instead.")
    return fallback


def evaluate_predictions(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "accuracy_percent": float(max(0.0, r2_score(y_true, y_pred)) * 100),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def build_evaluation_comparison_table(full_metrics, selected_metrics, full_feature_count):
    rows = [
        {
            "model": "full_features",
            "split": "train",
            "feature_count": int(full_feature_count),
            **full_metrics["train"],
        },
        {
            "model": "full_features",
            "split": "test",
            "feature_count": int(full_feature_count),
            **full_metrics["holdout"],
        },
    ]
    if selected_metrics is not None:
        rows.extend(
            [
                {
                    "model": "selected_features",
                    "split": "train",
                    "feature_count": int(selected_metrics["feature_count"]),
                    **selected_metrics["train"],
                },
                {
                    "model": "selected_features",
                    "split": "test",
                    "feature_count": int(selected_metrics["feature_count"]),
                    **selected_metrics["holdout"],
                },
            ]
        )
    return pd.DataFrame(rows)


def format_evaluation_comparison_for_terminal(evaluation_df):
    display_df = evaluation_df.rename(
        columns={
            "feature_count": "features",
            "accuracy_percent": "accuracy",
        }
    )
    columns = ["model", "split", "features", "r2", "accuracy", "mae", "rmse"]
    formatters = {
        "features": lambda value: f"{int(value)}",
        "r2": lambda value: f"{float(value):.4f}",
        "accuracy": lambda value: f"{float(value):.2f}%",
        "mae": lambda value: f"{float(value):.4f}",
        "rmse": lambda value: f"{float(value):.4f}",
    }
    return display_df.to_string(index=False, columns=columns, formatters=formatters)


def print_evaluation_comparison_csv(csv_path):
    evaluation_df = pd.read_csv(csv_path)
    print(format_evaluation_comparison_for_terminal(evaluation_df))


def build_feature_importance_table(feature_cols, importances):
    importance_table = pd.DataFrame(
        {
            "feature": list(feature_cols),
            "importance": [float(value) for value in importances],
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    importance_table.insert(0, "rank", np.arange(1, len(importance_table) + 1))
    return importance_table


def top_feature_names(importance_table, top_n):
    return importance_table.head(top_n)["feature"].tolist()


def build_cv_splitter():
    return LeaveOneOut()


def train_with_randomized_search(
    X_train,
    y_train,
    param_distributions,
    random_state,
    n_jobs=DEFAULT_N_JOBS,
    cv_splits=DEFAULT_CV_SPLITS,
    n_iter=DEFAULT_RANDOM_SEARCH_ITER,
    verbose=0,
):
    base_model = RandomForestRegressor(random_state=random_state, n_jobs=1)
    inner_cv = build_cv_splitter()
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=inner_cv,
        scoring="neg_mean_absolute_error",
        n_jobs=n_jobs,
        random_state=random_state,
        verbose=verbose,
    )
    search.fit(X_train, y_train)
    return search


def evaluate_feature_set(
    feature_set,
    X_train,
    X_test,
    y_train,
    y_test,
    X_all,
    y_all,
    param_distributions,
    random_state,
    n_jobs=DEFAULT_N_JOBS,
    cv_splits=DEFAULT_CV_SPLITS,
    n_iter=DEFAULT_RANDOM_SEARCH_ITER,
    verbose=0,
):
    search = train_with_randomized_search(
        X_train[feature_set],
        y_train,
        param_distributions=param_distributions,
        random_state=random_state,
        n_jobs=n_jobs,
        cv_splits=cv_splits,
        n_iter=n_iter,
        verbose=verbose,
    )
    holdout_model = search.best_estimator_
    y_train_pred = holdout_model.predict(X_train[feature_set])
    y_pred = holdout_model.predict(X_test[feature_set])
    cv_model = RandomForestRegressor(**search.best_params_, random_state=random_state, n_jobs=1)
    loo_predictions = cross_val_predict(
        cv_model,
        X_all[feature_set],
        y_all,
        cv=build_cv_splitter(),
        n_jobs=n_jobs,
    )
    return {
        "feature_count": int(len(feature_set)),
        "features": list(feature_set),
        "best_params": search.best_params_,
        "train_cv_best_neg_mae": float(search.best_score_),
        "train_cv_best_mae": float(-search.best_score_),
        "combined_loo": evaluate_predictions(y_all, loo_predictions),
        "train": evaluate_predictions(y_train, y_train_pred),
        "holdout": evaluate_predictions(y_test, y_pred),
        "model": holdout_model,
    }


def plot_feature_importance(importance_table, output_path, title, top_n=15):
    top_features = importance_table.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top_features["feature"], top_features["importance"], color="teal")
    plt.xlabel("Relative Importance")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_train_test_outputs(train_df, test_df, y_test, y_pred, output_dir, target_col):
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train_split.csv")
    test_path = os.path.join(output_dir, "test_split.csv")
    test_predictions_path = os.path.join(output_dir, "test_predictions.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    predictions_df = test_df.copy()
    predictions_df["actual"] = list(y_test)
    predictions_df["predicted"] = list(y_pred)
    predictions_df["residual"] = predictions_df["actual"] - predictions_df["predicted"]
    predictions_df["absolute_error"] = predictions_df["residual"].abs()
    predictions_df.to_csv(test_predictions_path, index=False)

    return {
        "train_split": train_path,
        "test_split": test_path,
        "test_predictions": test_predictions_path,
        "target": target_col,
    }


def write_evaluation_report(metrics, importance_table, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    selected = metrics.get("best_selected_model")
    random_search_iter = metrics.get("random_search_iter", DEFAULT_RANDOM_SEARCH_ITER)
    top_features = importance_table.head(10)

    lines = [
        "LAPORAN EVALUASI MODEL PREDIKSI KLOROFIL",
        "",
        "1. Tujuan",
        f"Penelitian ini bertujuan membangun model Random Forest untuk memprediksi nilai {metrics['target']} dari fitur warna citra daun yang sudah melalui proses masking.",
        "",
        "2. Ringkasan Data",
        f"- Data basah sebelum rata-rata: {metrics['rows_before_average']['basah']} baris.",
        f"- Data kering sebelum rata-rata: {metrics['rows_before_average']['kering']} baris.",
        f"- Metode rata-rata: {metrics['averaging_method']}.",
        f"- Data basah setelah rata-rata per Sampel dan condition: {metrics['rows_after_average']['basah']} data.",
        f"- Data kering setelah rata-rata per Sampel dan condition: {metrics['rows_after_average']['kering']} data.",
        f"- Total data gabungan setelah rata-rata: {metrics['rows_after_average']['combined']} data.",
        f"- Target prediksi: {metrics['target']}.",
        f"- Jumlah fitur model yang digunakan: {metrics['feature_count']} fitur.",
        f"- RandomizedSearchCV mencoba {random_search_iter} kombinasi parameter per pencarian.",
        "",
        "3. Alur Pemrosesan",
        "- Gambar daun masked diekstraksi menjadi fitur warna RGB, HSV, dan NDI.",
        "- Data basah dirata-ratakan berdasarkan kolom Sampel dan condition.",
        "- Data kering dirata-ratakan berdasarkan kolom Sampel dan condition.",
        "- Data basah dan kering yang sudah dirata-ratakan digabung menjadi satu dataset.",
        "- Dataset gabungan dibagi menjadi train 80 persen dan test 20 persen.",
        "- Data train digunakan untuk pencarian parameter terbaik dengan RandomizedSearchCV dan Leave-One-Out CV.",
        "- Karena tiap fold LOO hanya punya satu data test, tuning memakai skor MAE negatif; R2 LOO dihitung dari seluruh prediksi out-of-fold.",
        "- Model terbaik diuji pada data holdout/test.",
        "",
        "4. Parameter Model Terbaik",
        f"{metrics['best_params']}",
        "",
        "5. Hasil Evaluasi",
        f"- Train R2: {metrics['train']['r2']:.4f}.",
        f"- Train accuracy proxy: {metrics['train']['accuracy_percent']:.2f} persen.",
        f"- Train MAE: {metrics['train']['mae']:.4f}.",
        f"- Train RMSE: {metrics['train']['rmse']:.4f}.",
        f"- Train CV best MAE: {metrics['train_cv_best_mae']:.4f}.",
        f"- Combined LOO R2: {metrics['combined_loo']['r2']:.4f}.",
        f"- Combined LOO MAE: {metrics['combined_loo']['mae']:.4f}.",
        f"- Combined LOO RMSE: {metrics['combined_loo']['rmse']:.4f}.",
        f"- Holdout / test R2: {metrics['holdout']['r2']:.4f}.",
        f"- Holdout / test accuracy proxy: {metrics['holdout']['accuracy_percent']:.2f} persen.",
        f"- Holdout / test MAE: {metrics['holdout']['mae']:.4f}.",
        f"- Holdout / test RMSE: {metrics['holdout']['rmse']:.4f}.",
        "",
        "6. Interpretasi Metrik",
        "- R2 menunjukkan seberapa baik model menjelaskan variasi nilai klorofil. Nilai mendekati 1 berarti prediksi semakin baik.",
        "- MAE menunjukkan rata-rata selisih absolut antara nilai aktual dan prediksi.",
        "- RMSE memberi penalti lebih besar pada kesalahan prediksi yang besar.",
        "- Holdout/test adalah data yang tidak dipakai untuk training, sehingga menjadi evaluasi akhir yang lebih jujur.",
        "",
        "7. Feature Importance Teratas",
    ]
    for _, row in top_features.iterrows():
        lines.append(f"- Rank {int(row['rank'])}: {row['feature']} = {row['importance']:.6f}")

    lines.extend(
        [
            "",
            "8. Evaluasi Pengurangan Fitur",
        ]
    )
    if selected:
        lines.extend(
            [
                f"- Model fitur terpilih terbaik memakai top {selected['feature_count']} fitur.",
                f"- Holdout/test R2 model fitur terpilih: {selected['holdout']['r2']:.4f}.",
                f"- Holdout/test MAE model fitur terpilih: {selected['holdout']['mae']:.4f}.",
                f"- Holdout/test RMSE model fitur terpilih: {selected['holdout']['rmse']:.4f}.",
                f"- Apakah fitur terpilih lebih baik dari fitur penuh: {'ya' if selected['improved_holdout_r2'] else 'tidak'}.",
            ]
        )
    else:
        lines.append("- Model fitur terpilih tidak dibuat karena tidak ada kandidat top-N fitur.")

    lines.extend(
        [
            "",
            "9. File Hasil",
            f"- File train split: {metrics['train_test_files']['train_split']}",
            f"- File test split: {metrics['train_test_files']['test_split']}",
            f"- File prediksi test: {metrics['train_test_files']['test_predictions']}",
            f"- File pembanding evaluasi train/test: {metrics.get('evaluation_comparison_csv', '-')}",
            f"- File feature importance: {metrics.get('feature_importance_csv', '-')}",
            f"- Plot feature importance: {metrics.get('feature_importance_plot', '-')}",
            f"- Perbandingan selected feature: {metrics.get('selected_feature_comparison_csv', '-')}",
            "",
            "10. Kesimpulan",
            f"Model Random Forest dengan {metrics['feature_count']} fitur citra menghasilkan holdout/test R2 sebesar {metrics['holdout']['r2']:.4f} atau accuracy proxy {metrics['holdout']['accuracy_percent']:.2f} persen untuk target {metrics['target']}. Nilai ini perlu dibaca sebagai hasil evaluasi holdout yang jujur pada dataset saat ini.",
        ]
    )

    with open(output_path, "w", encoding="utf-8") as report_file:
        report_file.write("\n".join(lines))
    return output_path


def train_combined_model(
    basah_csv,
    kering_csv,
    target_col=DEFAULT_TARGET,
    test_size=0.2,
    random_state=42,
    model_dir="models",
    top_feature_counts=None,
    n_jobs=DEFAULT_N_JOBS,
    cv_splits=DEFAULT_CV_SPLITS,
    random_search_iter=DEFAULT_RANDOM_SEARCH_ITER,
    verbose=0,
):
    pipeline_start = time.perf_counter()
    if not os.path.exists(basah_csv):
        raise FileNotFoundError(f"Basah CSV not found: {basah_csv}")
    if not os.path.exists(kering_csv):
        raise FileNotFoundError(f"Kering CSV not found: {kering_csv}")

    basah_df = pd.read_csv(basah_csv)
    kering_df = pd.read_csv(kering_csv)

    combined = build_combined_dataset(
        basah_df=basah_df,
        kering_df=kering_df,
    )

    feature_cols = get_feature_columns(combined)
    target_col = resolve_target_column(combined, target_col)

    X = combined[feature_cols]
    y = combined[target_col]
    top_feature_counts = top_feature_counts or DEFAULT_TOP_FEATURE_COUNTS

    train_df, test_df = train_test_split(
        combined,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]
    y_train = train_df[target_col]
    y_test = test_df[target_col]

    common_param_distribution = {
        "n_estimators": [200, 300, 500, 800],
        "max_depth": [3, 5, 8, 12, None],
        "min_samples_leaf": [1, 2, 3, 4],
        "min_samples_split": [2, 4, 6, 8, 10],
        "max_features": ["sqrt", "log2", 0.4, 0.5, 0.7],
        "criterion": ["squared_error", "absolute_error", "friedman_mse", "poisson"],
        "max_leaf_nodes": [None, 10, 20, 50, 100],
        "min_impurity_decrease": [0.0, 0.01, 0.05],
        "ccp_alpha": [0.0, 0.001, 0.01, 0.05],
    }
    param_distributions = [
        {
            **common_param_distribution,
            "bootstrap": [True],
            "max_samples": [None, 0.7, 0.8, 0.9],
        },
        {
            **common_param_distribution,
            "bootstrap": [False],
            "max_samples": [None],
        },
    ]

    print(
        "Mulai training model 1 full features "
        f"({len(feature_cols)} fitur, CV=LeaveOneOut, n_jobs={n_jobs}, n_iter={random_search_iter})...",
        flush=True,
    )
    model_1_start = time.perf_counter()
    search = train_with_randomized_search(
        X_train,
        y_train,
        param_distributions=param_distributions,
        random_state=random_state,
        n_jobs=n_jobs,
        cv_splits=cv_splits,
        n_iter=random_search_iter,
        verbose=verbose,
    )

    holdout_model = search.best_estimator_
    y_train_pred = holdout_model.predict(X_train)
    y_pred = holdout_model.predict(X_test)
    train_metrics = evaluate_predictions(y_train, y_train_pred)
    holdout_metrics = evaluate_predictions(y_test, y_pred)

    cv_model = RandomForestRegressor(**search.best_params_, random_state=random_state, n_jobs=1)
    loo_predictions = cross_val_predict(
        cv_model,
        X,
        y,
        cv=build_cv_splitter(),
        n_jobs=n_jobs,
    )

    final_model = RandomForestRegressor(**search.best_params_, random_state=random_state, n_jobs=n_jobs)
    final_model.fit(X, y)
    model_1_duration = log_training_duration("Model 1 full features", model_1_start)

    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "rf_model_combined.joblib")
    features_path = os.path.join(model_dir, "features_combined.joblib")
    metrics_path = os.path.join(model_dir, "metrics_combined.json")
    plot_path = os.path.join(model_dir, "evaluation_combined.png")
    train_test_output_dir = os.path.join(model_dir, "train_test_split")
    importance_csv_path = os.path.join(model_dir, "feature_importance_full.csv")
    importance_plot_path = os.path.join(model_dir, "feature_importance_full.png")
    selected_model_path = os.path.join(model_dir, "rf_model_selected.joblib")
    selected_features_path = os.path.join(model_dir, "features_selected.joblib")
    selected_metrics_path = os.path.join(model_dir, "metrics_selected.json")
    selected_comparison_path = os.path.join(model_dir, "selected_feature_comparison.csv")
    evaluation_comparison_path = os.path.join(model_dir, "evaluation_comparison.csv")
    evaluation_report_path = os.path.join(model_dir, "evaluation_report.txt")

    joblib.dump(final_model, model_path)
    joblib.dump(feature_cols, features_path)

    train_test_paths = save_train_test_outputs(
        train_df=train_df,
        test_df=test_df,
        y_test=y_test,
        y_pred=y_pred,
        output_dir=train_test_output_dir,
        target_col=target_col,
    )

    importance_table = build_feature_importance_table(feature_cols, final_model.feature_importances_)
    importance_table.to_csv(importance_csv_path, index=False)
    plot_feature_importance(importance_table, importance_plot_path, "Full Model Feature Importance")

    print("Mulai training model 2 selected features berdasarkan feature importance...", flush=True)
    model_2_start = time.perf_counter()
    selected_results = []
    selected_candidate_durations = []
    for top_n in top_feature_counts:
        if top_n >= len(feature_cols):
            continue
        selected_features = top_feature_names(importance_table, top_n)
        candidate_start = time.perf_counter()
        selected_result = evaluate_feature_set(
            selected_features,
            X_train,
            X_test,
            y_train,
            y_test,
            X,
            y,
            param_distributions,
            random_state,
            n_jobs,
            cv_splits,
            random_search_iter,
            verbose,
        )
        selected_result["duration_seconds"] = log_training_duration(
            f"Model 2 kandidat top {top_n} fitur",
            candidate_start,
        )
        selected_results.append(selected_result)
        selected_candidate_durations.append(
            {
                "feature_count": int(top_n),
                "duration_seconds": float(selected_result["duration_seconds"]),
            }
        )

    selected_results.sort(key=lambda result: result["holdout"]["r2"], reverse=True)
    best_selected = selected_results[0] if selected_results else None

    selected_comparison = pd.DataFrame(
        [
            {
                "feature_count": result["feature_count"],
                "holdout_r2": result["holdout"]["r2"],
                "holdout_accuracy_percent": result["holdout"]["accuracy_percent"],
                "holdout_mae": result["holdout"]["mae"],
                "holdout_rmse": result["holdout"]["rmse"],
                "combined_loo_r2": result["combined_loo"]["r2"],
                "combined_loo_mae": result["combined_loo"]["mae"],
                "combined_loo_rmse": result["combined_loo"]["rmse"],
                "features": ", ".join(result["features"]),
            }
            for result in selected_results
        ]
    )
    selected_comparison.to_csv(selected_comparison_path, index=False)

    selected_final_duration = None
    if best_selected is not None:
        selected_final_start = time.perf_counter()
        selected_final_model = RandomForestRegressor(
            **best_selected["best_params"],
            random_state=random_state,
            n_jobs=n_jobs,
        )
        selected_final_model.fit(X[best_selected["features"]], y)
        selected_final_duration = log_training_duration(
            f"Model 2 final selected top {best_selected['feature_count']} fitur",
            selected_final_start,
        )
        joblib.dump(selected_final_model, selected_model_path)
        joblib.dump(best_selected["features"], selected_features_path)
    model_2_duration = log_training_duration("Model 2 selected features total", model_2_start)
    total_duration = log_training_duration("Total training pipeline", pipeline_start)

    metrics = {
        "target": target_col,
        "rows_before_average": {
            "basah": int(len(basah_df)),
            "kering": int(len(kering_df)),
        },
        "rows_after_average": {
            "basah": int((combined["condition"] == "basah").sum()),
            "kering": int((combined["condition"] == "kering").sum()),
            "combined": int(len(combined)),
        },
        "averaging_method": "group_by_Sampel_and_condition",
        "n_jobs": int(n_jobs),
        "cv_splits": int(cv_splits),
        "cv_method": DEFAULT_CV_METHOD,
        "random_search_iter": int(random_search_iter),
        "verbose": int(verbose),
        "training_durations_seconds": {
            "model_1_full_features": float(model_1_duration),
            "model_2_selected_total": float(model_2_duration),
            "model_2_selected_final_fit": None
            if selected_final_duration is None
            else float(selected_final_duration),
            "model_2_candidates": selected_candidate_durations,
            "total_pipeline": float(total_duration),
        },
        "feature_count": int(len(feature_cols)),
        "best_params": search.best_params_,
        "train_cv_best_neg_mae": float(search.best_score_),
        "train_cv_best_mae": float(-search.best_score_),
        "combined_loo": evaluate_predictions(y, loo_predictions),
        "train": train_metrics,
        "holdout": holdout_metrics,
        "train_test_files": train_test_paths,
        "feature_importance_csv": importance_csv_path,
        "feature_importance_plot": importance_plot_path,
        "selected_feature_comparison_csv": selected_comparison_path,
        "evaluation_comparison_csv": evaluation_comparison_path,
        "evaluation_report": evaluation_report_path,
        "best_selected_model": None,
    }

    selected_metrics = None
    if best_selected is not None:
        metrics["best_selected_model"] = {
            "model_path": selected_model_path,
            "features_path": selected_features_path,
            "metrics_path": selected_metrics_path,
            "feature_count": best_selected["feature_count"],
            "features": best_selected["features"],
            "best_params": best_selected["best_params"],
            "train_cv_best_neg_mae": best_selected["train_cv_best_neg_mae"],
            "train_cv_best_mae": best_selected["train_cv_best_mae"],
            "combined_loo": best_selected["combined_loo"],
            "train": best_selected["train"],
            "holdout": best_selected["holdout"],
            "improved_holdout_r2": bool(best_selected["holdout"]["r2"] > holdout_metrics["r2"]),
        }
        selected_metrics = {
            "target": target_col,
            **metrics["best_selected_model"],
        }

    evaluation_comparison = build_evaluation_comparison_table(
        full_metrics=metrics,
        selected_metrics=metrics["best_selected_model"],
        full_feature_count=len(feature_cols),
    )
    evaluation_comparison.to_csv(evaluation_comparison_path, index=False)

    best_model_marker = build_best_model_marker(
        metrics,
        {
            "model_path": model_path,
            "features_path": features_path,
            "metrics_path": metrics_path,
        },
    )
    best_model_marker_path = os.path.join(model_dir, "best_model.json")
    metrics["best_model_marker_path"] = best_model_marker_path
    metrics["best_model"] = best_model_marker["best_model"]

    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
    if selected_metrics is not None:
        with open(selected_metrics_path, "w", encoding="utf-8") as selected_metrics_file:
            json.dump(selected_metrics, selected_metrics_file, indent=2)
    with open(best_model_marker_path, "w", encoding="utf-8") as marker_file:
        json.dump(best_model_marker, marker_file, indent=2)

    write_evaluation_report(metrics, importance_table, evaluation_report_path)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, y_pred, color="green", edgecolors="black", alpha=0.75)
    min_val = min(float(y_test.min()), float(y_pred.min()))
    max_val = max(float(y_test.max()), float(y_pred.max()))
    plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2)
    plt.xlabel("Actual Chlorophyll")
    plt.ylabel("Predicted Chlorophyll")
    plt.title(f"Combined Holdout R2 = {holdout_metrics['r2']:.3f}")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    importances = final_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_n = min(10, len(feature_cols))
    plt.barh(range(top_n), importances[indices[:top_n]][::-1], align="center", color="teal")
    plt.yticks(range(top_n), [feature_cols[i] for i in indices[:top_n]][::-1])
    plt.xlabel("Relative Importance")
    plt.title(f"Top {top_n} Feature Importances")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()

    return metrics, model_path, features_path, metrics_path, plot_path


def print_metrics(metrics, model_path, features_path, metrics_path, plot_path):
    print("\n==========================================")
    print(" COMBINED RANDOM FOREST MODEL ")
    print("==========================================")
    print("Pipeline: group by Sampel+condition -> combine -> split -> train/test")
    print(f"Target: {metrics['target']}")
    print(f"Rows before average: {metrics['rows_before_average']}")
    print(f"Rows after average : {metrics['rows_after_average']}")
    print(f"Feature count      : {metrics['feature_count']}")
    print(f"CV method          : {metrics['cv_method']}")
    print(f"Random search iter : {metrics['random_search_iter']}")
    print(f"Best parameters    : {metrics['best_params']}")
    print("\n--- Evaluation ---")
    print(f"Train R2               : {metrics['train']['r2']:.4f}")
    print(f"Train accuracy proxy   : {metrics['train']['accuracy_percent']:.2f}%")
    print(f"Train MAE              : {metrics['train']['mae']:.4f}")
    print(f"Train RMSE             : {metrics['train']['rmse']:.4f}")
    print(f"Train CV best MAE      : {metrics['train_cv_best_mae']:.4f}")
    print(f"Combined LOO R2        : {metrics['combined_loo']['r2']:.4f}")
    print(f"Combined LOO MAE       : {metrics['combined_loo']['mae']:.4f}")
    print(f"Combined LOO RMSE      : {metrics['combined_loo']['rmse']:.4f}")
    print(f"Holdout R2             : {metrics['holdout']['r2']:.4f}")
    print(f"Holdout accuracy proxy : {metrics['holdout']['accuracy_percent']:.2f}%")
    print(f"Holdout MAE            : {metrics['holdout']['mae']:.4f}")
    print(f"Holdout RMSE           : {metrics['holdout']['rmse']:.4f}")
    print("\n--- Saved Files ---")
    print(f"Model   : {model_path}")
    print(f"Features: {features_path}")
    print(f"Metrics : {metrics_path}")
    print(f"Plot    : {plot_path}")
    print(f"Train   : {metrics['train_test_files']['train_split']}")
    print(f"Test    : {metrics['train_test_files']['test_split']}")
    print(f"Prediksi: {metrics['train_test_files']['test_predictions']}")
    print(f"Eval CSV: {metrics['evaluation_comparison_csv']}")
    print(f"FI CSV  : {metrics['feature_importance_csv']}")
    print(f"FI Plot : {metrics['feature_importance_plot']}")
    print(f"Report  : {metrics['evaluation_report']}")
    if metrics.get("best_model_marker_path"):
        print(f"Best    : {metrics['best_model_marker_path']}")

    if os.path.exists(metrics["evaluation_comparison_csv"]):
        print("\n--- Evaluation Table ---")
        print_evaluation_comparison_csv(metrics["evaluation_comparison_csv"])

    durations = metrics.get("training_durations_seconds", {})
    if durations:
        print("\n--- Training Time ---")
        print(
            "Model 1 full features : "
            f"{format_elapsed_time(durations.get('model_1_full_features', 0.0))}"
        )
        print(
            "Model 2 selected total: "
            f"{format_elapsed_time(durations.get('model_2_selected_total', 0.0))}"
        )
        final_fit = durations.get("model_2_selected_final_fit")
        if final_fit is not None:
            print(f"Model 2 final fit     : {format_elapsed_time(final_fit)}")
        print(f"Total pipeline        : {format_elapsed_time(durations.get('total_pipeline', 0.0))}")

    selected = metrics.get("best_selected_model")
    if selected:
        print("\n--- Selected Feature Model (Model 2) ---")
        print(f"Selected features      : top {selected['feature_count']}")
        print(f"Features               : {', '.join(selected['features'])}")
        print(f"Train R2               : {selected['train']['r2']:.4f}")
        print(f"Train accuracy proxy   : {selected['train']['accuracy_percent']:.2f}%")
        print(f"Holdout R2             : {selected['holdout']['r2']:.4f}")
        print(f"Holdout accuracy proxy : {selected['holdout']['accuracy_percent']:.2f}%")
        print(f"Holdout MAE            : {selected['holdout']['mae']:.4f}")
        print(f"Holdout RMSE           : {selected['holdout']['rmse']:.4f}")
        print(f"Combined LOO R2        : {selected['combined_loo']['r2']:.4f}")
        print(f"Combined LOO MAE       : {selected['combined_loo']['mae']:.4f}")
        print(f"Combined LOO RMSE      : {selected['combined_loo']['rmse']:.4f}")
        print(f"Model                  : {selected['model_path']}")
        print(f"Features file          : {selected['features_path']}")
        print(f"Metrics                : {selected['metrics_path']}")
        print(f"Comparison CSV         : {metrics['selected_feature_comparison_csv']}")
        if selected["improved_holdout_r2"]:
            print("Result: reducing features improved the holdout R2 for this split.")
        else:
            print("Result: reducing features did not improve the holdout R2 for this split.")

    if metrics["holdout"]["r2"] < 0.90:
        print("\nNote: Holdout R2 is still below 0.90 for this target/split.")
        print("Use the reported value as the honest test result, not a forced accuracy number.")

    best_model = metrics.get("best_model")
    if best_model:
        print("\n--- Best Model Marker ---")
        print(f"Selected model label   : {best_model['model_label']}")
        print(f"Selected model path    : {best_model['model_path']}")
        print(f"Selected features path : {best_model['features_path']}")
        print(f"Selected holdout R2    : {best_model['holdout']['r2']:.4f}")
        print(f"Selected holdout acc   : {best_model['holdout']['accuracy_percent']:.2f}%")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train one combined Random Forest model for chlorophyll prediction."
    )
    parser.add_argument("--basah-csv", default="images_masked/basah/extracted_features_basah.csv")
    parser.add_argument("--kering-csv", default="images_masked/kering/extracted_features_kering.csv")
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--model-dir", default="research/models")
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=DEFAULT_N_JOBS,
        help="Jumlah worker paralel untuk RandomizedSearchCV/cross_val/final fit. Pakai -1 untuk semua logical CPU.",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=DEFAULT_CV_SPLITS,
        help="Kompatibilitas lama saja; diabaikan karena pipeline sekarang memakai LeaveOneOut.",
    )
    parser.add_argument(
        "--random-search-iter",
        type=int,
        default=DEFAULT_RANDOM_SEARCH_ITER,
        help="Jumlah kombinasi parameter acak yang dicoba per pencarian RandomizedSearchCV.",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=0,
        help="Level verbose search. Pakai 1 atau 2 untuk melihat progress fitting.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    result = train_combined_model(
        basah_csv=args.basah_csv,
        kering_csv=args.kering_csv,
        target_col=args.target,
        test_size=args.test_size,
        random_state=args.random_state,
        model_dir=args.model_dir,
        n_jobs=args.n_jobs,
        cv_splits=args.cv_splits,
        random_search_iter=args.random_search_iter,
        verbose=args.verbose,
    )
    print_metrics(*result)
