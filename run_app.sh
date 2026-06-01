#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PYTHON_PATH="./.venv/bin/python"
INSTALL_DEPS=0
SKIP_MODEL_CHECK=0

usage() {
  cat <<'EOF'
Usage: ./run_app.sh [options]

Menjalankan app Gradio Prediksi Klorofil Daun.

Options:
  --python-path PATH   Path python (default: ./.venv/bin/python)
  --install-deps       Install dependency app sebelum jalan
  --skip-model-check   Lewati validasi file model research/models/
  -h, --help           Tampilkan bantuan

Contoh:
  ./run_app.sh
  ./run_app.sh --install-deps
  ./run_app.sh --python-path python3 --install-deps
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python-path)
      PYTHON_PATH="$2"
      shift 2
      ;;
    --install-deps)
      INSTALL_DEPS=1
      shift
      ;;
    --skip-model-check)
      SKIP_MODEL_CHECK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Argumen tidak dikenali: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ "$PYTHON_PATH" == "python" || "$PYTHON_PATH" == "python3" ]]; then
  if ! command -v "$PYTHON_PATH" >/dev/null 2>&1; then
    echo "Python command tidak ditemukan: $PYTHON_PATH"
    exit 1
  fi
else
  if [[ ! -x "$PYTHON_PATH" ]]; then
    echo "Python tidak ditemukan atau tidak executable: $PYTHON_PATH"
    exit 1
  fi
fi

if [[ "$INSTALL_DEPS" -eq 1 ]]; then
  echo "[INFO] Install dependency app..."
  "$PYTHON_PATH" -m pip install -r app/requirements.txt
fi

if ! "$PYTHON_PATH" -c "import gradio" >/dev/null 2>&1; then
  echo "Dependency 'gradio' belum terpasang pada interpreter: $PYTHON_PATH"
  echo "Jalankan: ./run_app.sh --install-deps"
  exit 1
fi

if [[ "$SKIP_MODEL_CHECK" -eq 0 ]]; then
  required_files=(
    "research/models/rf_model_selected.joblib"
    "research/models/features_selected.joblib"
  )

  for file_path in "${required_files[@]}"; do
    if [[ ! -f "$file_path" ]]; then
      echo "File model tidak ditemukan: $file_path"
      echo "Jalankan training pipeline dulu agar model tersimpan di folder research/models."
      exit 1
    fi
  done
fi

echo "[INFO] Menjalankan app Gradio..."
"$PYTHON_PATH" app/app.py
