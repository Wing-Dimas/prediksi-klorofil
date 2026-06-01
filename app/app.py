from pathlib import Path
import tempfile
import json

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
APP_MODELS_DIR = APP_DIR / "models"
PROJECT_MODELS_DIR = PROJECT_DIR / "research" / "models"
BEST_MODEL_MARKER = APP_MODELS_DIR / "best_model.json"
FALLBACK_BEST_MODEL_MARKER = PROJECT_MODELS_DIR / "best_model.json"
DEFAULT_MODEL_PATH = APP_MODELS_DIR / "rf_model_selected.joblib"
DEFAULT_FEATURES_PATH = APP_MODELS_DIR / "features_selected.joblib"
FALLBACK_MODEL_PATH = PROJECT_MODELS_DIR / "rf_model_selected.joblib"
FALLBACK_FEATURES_PATH = PROJECT_MODELS_DIR / "features_selected.joblib"

CONDITION_BATCH_SIZES = {
    "basah": 10,
    "kering": 10,
}

FEATURE_COLUMNS = [
    "V_std",
    "H_min",
    "R_std",
    "G_std",
    "NDI_mean",
    "G_mean",
    "H_max",
    "V_mean",
    "S_mean",
    "G_min",
    "H_std",
    "V_min",
    "B_std",
    "NDI_min",
    "S_std",
    "S_min",
    "B_max",
    "NDI_std",
    "R_min",
    "G_max",
    "R_mean",
    "B_mean",
    "S_max",
    "R_max",
    "V_max",
    "NDI_max",
    "B_min",
    "H_mean",
]


def resolve_artifact_path(path_str, fallback):
    if not path_str:
        return fallback
    candidate = Path(path_str)
    if candidate.is_absolute():
        return candidate

    project_candidate = PROJECT_DIR / candidate
    if project_candidate.exists():
        return project_candidate

    app_candidate = APP_DIR / candidate
    if app_candidate.exists():
        return app_candidate

    if candidate.parts and candidate.parts[0] == "models":
        app_models_candidate = APP_DIR / candidate
        if app_models_candidate.exists():
            return app_models_candidate
        project_models_candidate = PROJECT_DIR / "research" / candidate
        if project_models_candidate.exists():
            return project_models_candidate

    return fallback


def resolve_marker_path():
    if BEST_MODEL_MARKER.exists():
        return BEST_MODEL_MARKER
    if FALLBACK_BEST_MODEL_MARKER.exists():
        return FALLBACK_BEST_MODEL_MARKER
    return None


def get_model_info_markdown():
    marker_path = resolve_marker_path()
    if marker_path is not None:
        with open(marker_path, encoding="utf-8") as marker_file:
            marker = json.load(marker_file)
        best = marker.get("best_model", {})
        holdout = best.get("holdout", {})
        features = best.get("features", [])
        features_preview = ", ".join(features) if features else "-"
        return (
            "### Informasi Model Aktif\n"
            f"- Label model: `{best.get('model_label', '-')}`\n"
            f"- Feature count: `{best.get('feature_count', '-')}`\n"
            f"- Holdout R2: `{holdout.get('r2', '-')}`\n"
            f"- Holdout accuracy proxy: `{holdout.get('accuracy_percent', '-')}`\n"
            f"- Holdout MAE: `{holdout.get('mae', '-')}`\n"
            f"- Holdout RMSE: `{holdout.get('rmse', '-')}`\n"
            f"- Features: `{features_preview}`\n"
            f"- Marker: `{marker_path}`"
        )

    return (
        "### Informasi Model Aktif\n"
        "- Marker `best_model.json` belum ditemukan.\n"
        f"- Fallback model: `{DEFAULT_MODEL_PATH}` atau `{FALLBACK_MODEL_PATH}`\n"
        f"- Fallback features: `{DEFAULT_FEATURES_PATH}` atau `{FALLBACK_FEATURES_PATH}`"
    )


def channel_stats(prefix, values):
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
    }


def mask_background(img_bgr):
    hsv_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    saturation_channel = hsv_image[:, :, 1]
    blur = cv2.GaussianBlur(saturation_channel, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, kernel)

    img_masked = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_clean)
    coverage = float(np.count_nonzero(mask_clean) / mask_clean.size * 100)
    return img_masked, mask_clean, coverage


def extract_features_from_masked_bgr(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > 5

    if np.sum(mask) == 0:
        raise ValueError("Tidak ada piksel daun yang terdeteksi setelah masking.")

    r = img_rgb[:, :, 0][mask]
    g = img_rgb[:, :, 1][mask]
    b = img_rgb[:, :, 2][mask]
    h = img_hsv[:, :, 0][mask]
    s = img_hsv[:, :, 1][mask]
    v = img_hsv[:, :, 2][mask]

    r_float = r.astype(float)
    g_float = g.astype(float)
    ndi = (g_float - r_float) / (g_float + r_float + 1e-5)

    all_stats = {}
    for prefix, values in {
        "R": r,
        "G": g,
        "B": b,
        "H": h,
        "S": s,
        "V": v,
        "NDI": ndi,
    }.items():
        all_stats.update(channel_stats(prefix, values))

    return {feature: all_stats[feature] for feature in FEATURE_COLUMNS}


def upload_path(uploaded_file):
    if isinstance(uploaded_file, str):
        return uploaded_file
    if hasattr(uploaded_file, "name"):
        return uploaded_file.name
    raise ValueError("Format file upload tidak dikenali.")


def read_uploaded_image(uploaded_file):
    path = upload_path(uploaded_file)
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Gambar tidak bisa dibaca: {Path(path).name}")
    return img_bgr, Path(path).name


def process_one_image(uploaded_file, image_size=(256, 256)):
    img_bgr, filename = read_uploaded_image(uploaded_file)
    img_resized = cv2.resize(img_bgr, image_size)
    img_masked, _, coverage = mask_background(img_resized)
    features = extract_features_from_masked_bgr(img_masked)
    preview_rgb = cv2.cvtColor(img_masked, cv2.COLOR_BGR2RGB)
    preview = Image.fromarray(preview_rgb)
    return features, preview, filename, coverage


def load_model():
    selected_model_label = "selected_features (fallback)"
    model_path = DEFAULT_MODEL_PATH if DEFAULT_MODEL_PATH.exists() else FALLBACK_MODEL_PATH
    features_path = DEFAULT_FEATURES_PATH if DEFAULT_FEATURES_PATH.exists() else FALLBACK_FEATURES_PATH

    marker_path = resolve_marker_path()
    if marker_path is not None:
        with open(marker_path, encoding="utf-8") as marker_file:
            marker = json.load(marker_file)
        best_model = marker.get("best_model", {})
        selected_model_label = best_model.get("model_label", "unknown")
        model_path = resolve_artifact_path(best_model.get("model_path"), model_path)
        features_path = resolve_artifact_path(best_model.get("features_path"), features_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")
    if not features_path.exists():
        raise FileNotFoundError(f"Daftar fitur tidak ditemukan: {features_path}")

    return joblib.load(model_path), joblib.load(features_path), selected_model_label


def predict_from_uploads(files, condition, batch_size):
    if not files:
        raise ValueError("Upload gambar terlebih dahulu.")

    expected_size = int(batch_size or CONDITION_BATCH_SIZES[condition])
    if expected_size <= 0:
        raise ValueError("Batch size harus lebih dari 0.")
    if len(files) < expected_size:
        raise ValueError(f"Kondisi {condition} membutuhkan {expected_size} gambar. Baru ada {len(files)} gambar.")

    selected_files = files[:expected_size]
    feature_rows = []
    gallery = []
    coverage_rows = []

    for file in selected_files:
        features, preview, filename, coverage = process_one_image(file)
        feature_rows.append(features)
        gallery.append((preview, f"{filename} | coverage {coverage:.1f}%"))
        coverage_rows.append({"gambar": filename, "coverage_pct": coverage})

    averaged_features = pd.DataFrame(feature_rows).mean(numeric_only=True).to_dict()
    model, feature_cols, model_label = load_model()
    X = pd.DataFrame([averaged_features])[feature_cols]
    prediction = float(model.predict(X)[0])

    features_df = pd.DataFrame(
        [{"fitur": feature, "nilai_rata_rata": averaged_features[feature]} for feature in feature_cols]
    )
    coverage_df = pd.DataFrame(coverage_rows)

    summary = (
        f"## Prediksi klorofil total konversi: {prediction:.4f}\n\n"
        f"**Kondisi:** {condition}  \n"
        f"**Gambar dipakai:** {expected_size} dari {len(files)} upload  \n"
        f"**Model:** Random Forest ({model_label})  \n"
        f"**Rata-rata coverage masking:** {coverage_df['coverage_pct'].mean():.2f}%"
    )
    return summary, features_df, coverage_df, gallery


def build_app():
    import gradio as gr

    with gr.Blocks(title="Prediksi Klorofil Daun") as demo:
        gr.Markdown(
            """
            <div class="app-title">

            # Prediksi Klorofil Daun

            Upload batch gambar daun, sistem akan melakukan masking, ekstraksi 28 fitur warna, rata-rata fitur, lalu memprediksi klorofil total konversi.

            </div>
            """
        )
        gr.Markdown(get_model_info_markdown())

        with gr.Row():
            with gr.Column(scale=1):
                files = gr.File(
                    label="Upload gambar daun",
                    file_count="multiple",
                    file_types=["image"],
                )
                condition = gr.Dropdown(
                    label="Kondisi daun",
                    choices=["kering", "basah"],
                    value="kering",
                )
                batch_size = gr.Number(
                    label="Batch size",
                    value=10,
                    precision=0,
                )
                predict_button = gr.Button("Prediksi", variant="primary")

            with gr.Column(scale=1):
                result = gr.Markdown(label="Hasil prediksi")
                coverage_table = gr.Dataframe(label="Coverage masking", wrap=True)

        with gr.Row():
            gallery = gr.Gallery(label="Preview hasil masking", columns=5, height=360)

        features_table = gr.Dataframe(label="Fitur rata-rata yang masuk ke model", wrap=True)

        def sync_batch_size(selected_condition):
            return CONDITION_BATCH_SIZES[selected_condition]

        condition.change(fn=sync_batch_size, inputs=condition, outputs=batch_size)
        predict_button.click(
            fn=predict_from_uploads,
            inputs=[files, condition, batch_size],
            outputs=[result, features_table, coverage_table, gallery],
        )

        gr.Markdown(
            """
            **Catatan:** `basah` dan `kering` menggunakan 10 gambar per prediksi, mengikuti alur training per Sampel dan condition.
            """
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch()
