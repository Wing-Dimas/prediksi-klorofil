import argparse
import json
import os
import time
import warnings

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict, train_test_split

from research.train_rf import (
    DEFAULT_N_JOBS,
    DEFAULT_TARGET,
    build_combined_dataset,
    build_cv_splitter,
    build_feature_importance_table,
    evaluate_predictions,
    format_elapsed_time,
    get_feature_columns,
    plot_feature_importance,
    resolve_target_column,
    save_train_test_outputs,
)

DEFAULT_BEST_MODEL_JSON = os.path.join("research", "models", "best_model.json")

warnings.filterwarnings(
    "ignore",
    message="`sklearn.utils.parallel.delayed` should be used with `sklearn.utils.parallel.Parallel`.*",
    category=UserWarning,
)


def _resolve_model_candidate(marker_payload, model_label="auto"):
    candidates = marker_payload.get("candidates", [])
    if model_label == "auto":
        candidate = marker_payload.get("best_model")
        if not candidate:
            raise ValueError("Field 'best_model' tidak ditemukan di best_model.json.")
        return candidate

    for candidate in candidates:
        if candidate.get("model_label") == model_label:
            return candidate
    raise ValueError(
        f"Model label '{model_label}' tidak ditemukan pada best_model.json. "
        f"Tersedia: {[item.get('model_label') for item in candidates]}"
    )


def _load_source_best_params(metrics_path):
    if not metrics_path or not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Metrics source untuk best params tidak ditemukan: {metrics_path}")

    with open(metrics_path, encoding="utf-8") as metrics_file:
        metrics_payload = json.load(metrics_file)

    best_params = metrics_payload.get("best_params")
    if not best_params:
        raise ValueError(f"Field 'best_params' tidak ditemukan di metrics file: {metrics_path}")
    return metrics_payload, best_params


def _resolve_output_path(path_value, fallback_filename, model_dir):
    if path_value:
        return path_value
    return os.path.join(model_dir, fallback_filename)


def train_from_best_params(
    basah_csv,
    kering_csv,
    best_model_json=DEFAULT_BEST_MODEL_JSON,
    best_model_label="auto",
    target_col=DEFAULT_TARGET,
    test_size=0.2,
    random_state=42,
    model_dir=os.path.join("research", "models"),
    n_jobs=DEFAULT_N_JOBS,
):
    if not os.path.exists(best_model_json):
        raise FileNotFoundError(f"best_model.json tidak ditemukan: {best_model_json}")
    if not os.path.exists(basah_csv):
        raise FileNotFoundError(f"Basah CSV tidak ditemukan: {basah_csv}")
    if not os.path.exists(kering_csv):
        raise FileNotFoundError(f"Kering CSV tidak ditemukan: {kering_csv}")

    with open(best_model_json, encoding="utf-8") as marker_file:
        marker_payload = json.load(marker_file)
    candidate = _resolve_model_candidate(marker_payload, model_label=best_model_label)
    source_metrics_path = candidate.get("metrics_path")
    source_metrics, best_params = _load_source_best_params(source_metrics_path)

    basah_df = pd.read_csv(basah_csv)
    kering_df = pd.read_csv(kering_csv)
    combined = build_combined_dataset(basah_df=basah_df, kering_df=kering_df)
    get_feature_columns(combined)
    target_col = resolve_target_column(combined, target_col)

    selected_features = candidate.get("features") or []
    if not selected_features:
        raise ValueError("Field 'features' kosong di candidate best model.")

    missing_selected = [feature for feature in selected_features if feature not in combined.columns]
    if missing_selected:
        raise ValueError(
            "Fitur dari best model tidak ditemukan di dataset. "
            f"Missing: {missing_selected}"
        )

    X = combined[selected_features]
    y = combined[target_col]

    train_df, test_df = train_test_split(
        combined,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    X_train = train_df[selected_features]
    X_test = test_df[selected_features]
    y_train = train_df[target_col]
    y_test = test_df[target_col]

    start_time = time.perf_counter()
    holdout_model = RandomForestRegressor(**best_params, random_state=random_state, n_jobs=n_jobs)
    holdout_model.fit(X_train, y_train)
    y_train_pred = holdout_model.predict(X_train)
    y_test_pred = holdout_model.predict(X_test)

    loo_model = RandomForestRegressor(**best_params, random_state=random_state, n_jobs=1)
    loo_predictions = cross_val_predict(
        loo_model,
        X,
        y,
        cv=build_cv_splitter(),
        n_jobs=n_jobs,
    )

    final_model = RandomForestRegressor(**best_params, random_state=random_state, n_jobs=n_jobs)
    final_model.fit(X, y)
    elapsed_seconds = time.perf_counter() - start_time

    os.makedirs(model_dir, exist_ok=True)
    model_label = candidate.get("model_label", "best_model")
    model_path = _resolve_output_path(
        candidate.get("model_path"),
        f"rf_model_refit_{model_label}.joblib",
        model_dir,
    )
    features_path = _resolve_output_path(
        candidate.get("features_path"),
        f"features_refit_{model_label}.joblib",
        model_dir,
    )
    metrics_output_path = os.path.join(model_dir, f"metrics_refit_{model_label}.json")
    fi_csv_path = os.path.join(model_dir, f"feature_importance_refit_{model_label}.csv")
    fi_plot_path = os.path.join(model_dir, f"feature_importance_refit_{model_label}.png")
    refit_split_dir = os.path.join(model_dir, "train_test_split_refit")

    joblib.dump(final_model, model_path)
    joblib.dump(selected_features, features_path)
    train_test_paths = save_train_test_outputs(
        train_df=train_df,
        test_df=test_df,
        y_test=y_test,
        y_pred=y_test_pred,
        output_dir=refit_split_dir,
        target_col=target_col,
    )

    importance_table = build_feature_importance_table(selected_features, final_model.feature_importances_)
    importance_table.to_csv(fi_csv_path, index=False)
    plot_feature_importance(
        importance_table,
        output_path=fi_plot_path,
        title=f"Refit Best Model ({model_label}) Feature Importance",
        top_n=min(15, len(selected_features)),
    )

    metrics = {
        "mode": "refit_from_best_params",
        "target": target_col,
        "source_best_model_json": best_model_json,
        "source_model_label": model_label,
        "source_metrics_path": source_metrics_path,
        "source_holdout": candidate.get("holdout"),
        "best_params": best_params,
        "feature_count": len(selected_features),
        "features": selected_features,
        "rows_before_average": {
            "basah": int(len(basah_df)),
            "kering": int(len(kering_df)),
        },
        "rows_after_average": {
            "basah": int((combined["condition"] == "basah").sum()),
            "kering": int((combined["condition"] == "kering").sum()),
            "combined": int(len(combined)),
        },
        "train_cv_best_mae_from_source": source_metrics.get("train_cv_best_mae"),
        "train": evaluate_predictions(y_train, y_train_pred),
        "holdout": evaluate_predictions(y_test, y_test_pred),
        "combined_loo": evaluate_predictions(y, loo_predictions),
        "training_duration_seconds": float(elapsed_seconds),
        "model_path": model_path,
        "features_path": features_path,
        "train_test_files": train_test_paths,
        "feature_importance_csv": fi_csv_path,
        "feature_importance_plot": fi_plot_path,
    }

    with open(metrics_output_path, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
    metrics["metrics_path"] = metrics_output_path
    return metrics


def print_metrics(metrics):
    print("\n==========================================")
    print(" REFIT BEST RANDOM FOREST MODEL ")
    print("==========================================")
    print(f"Mode               : {metrics['mode']}")
    print(f"Source marker      : {metrics['source_best_model_json']}")
    print(f"Source model label : {metrics['source_model_label']}")
    print(f"Source metrics     : {metrics['source_metrics_path']}")
    print(f"Target             : {metrics['target']}")
    print(f"Feature count      : {metrics['feature_count']}")
    print(f"Features           : {', '.join(metrics['features'])}")
    print(f"Best parameters    : {metrics['best_params']}")
    if metrics.get("source_holdout"):
        print(
            "Source holdout R2  : "
            f"{metrics['source_holdout'].get('r2', 0.0):.4f}"
        )

    print("\n--- Evaluation ---")
    print(f"Train R2           : {metrics['train']['r2']:.4f}")
    print(f"Train MAE          : {metrics['train']['mae']:.4f}")
    print(f"Train RMSE         : {metrics['train']['rmse']:.4f}")
    print(f"Holdout R2         : {metrics['holdout']['r2']:.4f}")
    print(f"Holdout MAE        : {metrics['holdout']['mae']:.4f}")
    print(f"Holdout RMSE       : {metrics['holdout']['rmse']:.4f}")
    print(f"Combined LOO R2    : {metrics['combined_loo']['r2']:.4f}")
    print(f"Combined LOO MAE   : {metrics['combined_loo']['mae']:.4f}")
    print(f"Combined LOO RMSE  : {metrics['combined_loo']['rmse']:.4f}")
    print(
        "Elapsed            : "
        f"{format_elapsed_time(metrics['training_duration_seconds'])}"
    )

    print("\n--- Saved Files ---")
    print(f"Model              : {metrics['model_path']}")
    print(f"Features           : {metrics['features_path']}")
    print(f"Metrics            : {metrics['metrics_path']}")
    print(f"Train split        : {metrics['train_test_files']['train_split']}")
    print(f"Test split         : {metrics['train_test_files']['test_split']}")
    print(f"Prediksi test      : {metrics['train_test_files']['test_predictions']}")
    print(f"Feature importance : {metrics['feature_importance_csv']}")
    print(f"Feature plot       : {metrics['feature_importance_plot']}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Refit model dari parameter terbaik tanpa RandomizedSearchCV."
    )
    parser.add_argument("--basah-csv", default="images_masked/basah/extracted_features_basah.csv")
    parser.add_argument("--kering-csv", default="images_masked/kering/extracted_features_kering.csv")
    parser.add_argument("--best-model-json", default=DEFAULT_BEST_MODEL_JSON)
    parser.add_argument(
        "--best-model-label",
        choices=["auto", "full_features", "selected_features"],
        default="auto",
        help="Pilih kandidat model dari best_model.json. Default auto pakai field best_model.",
    )
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--model-dir", default="research/models")
    parser.add_argument("--n-jobs", type=int, default=DEFAULT_N_JOBS)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    result = train_from_best_params(
        basah_csv=args.basah_csv,
        kering_csv=args.kering_csv,
        best_model_json=args.best_model_json,
        best_model_label=args.best_model_label,
        target_col=args.target,
        test_size=args.test_size,
        random_state=args.random_state,
        model_dir=args.model_dir,
        n_jobs=args.n_jobs,
    )
    print_metrics(result)
