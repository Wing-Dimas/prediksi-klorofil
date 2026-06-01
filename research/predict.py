import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from research.feature_extraction import extract_features


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
CONDITIONS = ("basah", "kering")


def default_model_paths():
    marker_path = Path("research/models/best_model.json")
    if marker_path.exists():
        with open(marker_path, encoding="utf-8") as marker_file:
            marker = json.load(marker_file)
        best_model = marker.get("best_model", {})
        model_path = best_model.get("model_path")
        features_path = best_model.get("features_path")
        if model_path and features_path:
            return model_path, features_path
    return "research/models/rf_model_selected.joblib", "research/models/features_selected.joblib"


def infer_condition_from_path(path):
    path = Path(path)
    for part in reversed(path.parts):
        lower_part = part.lower()
        if lower_part in CONDITIONS:
            return lower_part
    return None


def resolve_batch_size(condition=None, batch_size=None):
    if batch_size is not None:
        if batch_size <= 0:
            raise ValueError("--batch-size harus lebih dari 0.")
        return batch_size
    return None


def load_model_and_features(model_path, features_path):
    model_path = Path(model_path)
    features_path = Path(features_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file tidak ditemukan: {model_path}")
    if not features_path.exists():
        raise FileNotFoundError(f"Features file tidak ditemukan: {features_path}")

    model = joblib.load(model_path)
    feature_cols = joblib.load(features_path)
    return model, feature_cols


def average_feature_rows(feature_rows):
    if not feature_rows:
        raise ValueError("Tidak ada fitur yang bisa dirata-ratakan.")
    df_features = pd.DataFrame(feature_rows)
    return df_features.mean(numeric_only=True).to_dict()


def collect_image_paths(image_path=None, image_paths=None, image_dir=None, batch_size=None):
    paths = []

    if image_path:
        paths.append(Path(image_path))
    if image_paths:
        paths.extend(Path(path) for path in image_paths)
    if image_dir:
        image_dir = Path(image_dir)
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Folder gambar tidak ditemukan: {image_dir}")

        dir_paths = [
            path
            for path in sorted(image_dir.iterdir(), key=lambda item: item.name)
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if batch_size is not None:
            dir_paths = dir_paths[:batch_size]
        paths.extend(dir_paths)

    if not paths:
        raise ValueError("Berikan --image, --images, atau --dir.")

    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"File gambar tidak ditemukan: {missing}")

    return [str(path) for path in paths]


def extract_batch_features(image_paths):
    feature_rows = []
    for image_path in image_paths:
        features = extract_features(image_path)
        if features is None:
            raise ValueError(f"Gagal ekstraksi fitur dari {image_path}")
        feature_rows.append(features)
    return average_feature_rows(feature_rows)


def predict_from_features(features, model_path, features_path, condition=None):
    model, feature_cols = load_model_and_features(model_path, features_path)
    df_features = pd.DataFrame([features])
    X = df_features[feature_cols]
    return float(model.predict(X)[0])


def predict_image(image_path, model_path, features_path, condition=None):
    features = extract_batch_features([image_path])
    return predict_from_features(features, model_path, features_path, condition=condition)


def predict_batch(image_paths, model_path, features_path, condition=None):
    averaged_features = extract_batch_features(image_paths)
    prediction = predict_from_features(averaged_features, model_path, features_path, condition=condition)
    return prediction, averaged_features


def print_prediction_result(image_paths, prediction, model_path, condition=None, batch_size=None):
    print("\n==========================================")
    print(" PREDIKSI KLOROFIL")
    print("==========================================")
    if condition:
        print(f"Kondisi       : {condition}")
    print(f"Jumlah gambar : {len(image_paths)}")
    if batch_size:
        print(f"Batch size    : {batch_size}")
    print(f"Model         : {model_path}")
    print("\nGambar yang dipakai:")
    for image_path in image_paths:
        print(f"- {image_path}")
    print("------------------------------------------")
    print(f"Prediksi klorofil total konversi: {prediction:.4f}")
    print("==========================================")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prediksi klorofil dari gambar daun masked. Untuk batch, fitur gambar dirata-ratakan dulu."
    )
    parser.add_argument("--image", default=None, help="Path satu gambar masked.")
    parser.add_argument("--images", nargs="+", default=None, help="Path beberapa gambar masked.")
    parser.add_argument("--dir", default=None, help="Folder gambar masked.")
    parser.add_argument(
        "--condition",
        choices=sorted(CONDITIONS),
        default=None,
        help="Kondisi daun (opsional metadata output).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Jumlah gambar pertama dari --dir.")
    parser.add_argument("--model", default=None, help="Path model .joblib.")
    parser.add_argument("--features", default=None, help="Path daftar fitur .joblib.")
    return parser.parse_args()


def main():
    args = parse_args()
    default_model, default_features = default_model_paths()
    model_path = args.model or default_model
    features_path = args.features or default_features

    condition = args.condition or infer_condition_from_path(args.dir or args.image or "")
    batch_size = resolve_batch_size(condition=condition, batch_size=args.batch_size)

    try:
        image_paths = collect_image_paths(
            image_path=args.image,
            image_paths=args.images,
            image_dir=args.dir,
            batch_size=batch_size,
        )
        prediction, _ = predict_batch(image_paths, model_path, features_path, condition=condition)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        raise SystemExit(1)

    print_prediction_result(
        image_paths=image_paths,
        prediction=prediction,
        model_path=model_path,
        condition=condition,
        batch_size=batch_size,
    )


if __name__ == "__main__":
    main()
