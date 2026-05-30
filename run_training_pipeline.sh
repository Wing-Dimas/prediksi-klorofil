#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/prediksi-klorofil-matplotlib}"

PYTHON_PATH="./.venv/bin/python"
TARGET="klorofil total konversi"
N_JOBS="20"
RANDOM_SEARCH_ITER="40"
VERBOSE="1"
INPUT_DIR="image"
SPECTRO_XLSX="Data uji spektro.xlsx"
SKIP_MASKING=0
SKIP_TESTS=0
ZIP_OUTPUT=0
LOCK_DIR="$SCRIPT_DIR/.training.lock"
TRAINING_PID=""

usage() {
  cat <<'EOF'
Usage: ./run_training_pipeline.sh [options]

Options:
  --python-path PATH    Path python executable (default: ./.venv/bin/python)
  --target TEXT         Target kolom untuk training (default: "klorofil total konversi")
  --n-jobs N            Nilai --n-jobs untuk train_rf.py (default: 16)
  --random-search-iter N Jumlah kombinasi acak RandomizedSearchCV per search (default: 40)
  --verbose N           Level verbose search (default: 1, pakai 0 untuk senyap)
  --input-dir DIR       Folder input gambar untuk masking (default: image)
  --spectro-xlsx FILE   File Excel spektro untuk masking_image.py (default: Data uji spektro.xlsx)
  --skip-masking        Lewati langkah masking_image.py
  --skip-tests          Lewati unit tests
  --zip-output          Buat zip isi folder models di akhir pipeline
  -h, --help            Tampilkan bantuan
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python-path)
      PYTHON_PATH="$2"
      shift 2
      ;;
    --target)
      TARGET="$2"
      shift 2
      ;;
    --n-jobs)
      N_JOBS="$2"
      shift 2
      ;;
    --random-search-iter)
      RANDOM_SEARCH_ITER="$2"
      shift 2
      ;;
    --verbose)
      VERBOSE="$2"
      shift 2
      ;;
    --input-dir)
      INPUT_DIR="$2"
      shift 2
      ;;
    --spectro-xlsx)
      SPECTRO_XLSX="$2"
      shift 2
      ;;
    --skip-masking)
      SKIP_MASKING=1
      shift
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --zip-output)
      ZIP_OUTPUT=1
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

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  if [[ -n "$TRAINING_PID" ]] && kill -0 "$TRAINING_PID" 2>/dev/null; then
    echo
    echo "[INFO] Menghentikan proses training yang masih berjalan (PID: $TRAINING_PID)."
    kill -TERM "-$TRAINING_PID" 2>/dev/null || kill -TERM "$TRAINING_PID" 2>/dev/null || true
    wait "$TRAINING_PID" 2>/dev/null || true
  fi
  rm -rf "$LOCK_DIR"
  exit "$exit_code"
}
trap cleanup EXIT INT TERM

if [[ ! -x "$PYTHON_PATH" ]]; then
  echo "Python tidak ditemukan atau tidak executable: $PYTHON_PATH"
  exit 1
fi

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  if [[ -f "$LOCK_DIR/pid" ]]; then
    existing_pid="$(cat "$LOCK_DIR/pid")"
    if kill -0 "$existing_pid" 2>/dev/null; then
      echo "Training lain masih berjalan dengan PID $existing_pid."
      echo "Tunggu sampai selesai atau hentikan proses lama sebelum menjalankan lagi."
      exit 1
    fi
  fi
  echo "[WARN] Lock training lama ditemukan, tetapi prosesnya tidak aktif. Membersihkan lock."
  rm -rf "$LOCK_DIR"
  mkdir "$LOCK_DIR"
fi
echo "$$" > "$LOCK_DIR/pid"

if [[ "$INPUT_DIR" == "image" && ! -d "$INPUT_DIR" && -d "citra daun" ]]; then
  echo "[INFO] Folder '$INPUT_DIR' tidak ditemukan, memakai fallback: 'citra daun'."
  INPUT_DIR="citra daun"
fi

timestamp="$(date +"%Y%m%d_%H%M%S")"
log_dir="$SCRIPT_DIR/logs"
mkdir -p "$log_dir"
log_path="$log_dir/training_${timestamp}.log"

exec > >(tee -a "$log_path") 2>&1

print_step() {
  local name="$1"
  echo
  echo "============================================================"
  echo "STEP: $name"
  echo "============================================================"
}

echo "Training pipeline prediksi klorofil"
echo "Target          : $TARGET"
echo "Averaging method: group by Sampel + condition"
echo "N jobs          : $N_JOBS"
echo "CV method       : LeaveOneOut"
echo "Random iter     : $RANDOM_SEARCH_ITER"
echo "Verbose         : $VERBOSE"
echo "Input dir       : $INPUT_DIR"
echo "Spectro xlsx    : $SPECTRO_XLSX"
echo "Python          : $PYTHON_PATH"
echo "Log             : $log_path"

if [[ "$SKIP_MASKING" -eq 0 ]]; then
  print_step "Masking gambar dan konversi Data uji spektro.xlsx"
  "$PYTHON_PATH" masking_image.py --preview --input-dir "$INPUT_DIR" --spectro-xlsx "$SPECTRO_XLSX"
else
  echo "Skip masking sesuai parameter --skip-masking."
fi

print_step "Ekstraksi fitur dari gambar masked"
"$PYTHON_PATH" feature_extraction.py

if [[ ! -s "images_masked/basah/extracted_features_basah.csv" ]] || [[ ! -s "images_masked/kering/extracted_features_kering.csv" ]]; then
  echo "Error: File extracted features kosong atau tidak ditemukan."
  echo "Periksa data input gambar dan hasil masking di folder images_masked/."
  exit 1
fi

print_step "Training Random Forest combined model"
training_args=(
  train_rf.py
  --target "$TARGET" \
  --n-jobs "$N_JOBS" \
  --random-search-iter "$RANDOM_SEARCH_ITER" \
  --verbose "$VERBOSE"
)
setsid "$PYTHON_PATH" "${training_args[@]}" &
TRAINING_PID=$!
wait "$TRAINING_PID"
TRAINING_PID=""

print_step "Sinkron model ke folder app"
mkdir -p "app/models"
cp -f "models/rf_model_combined.joblib" "app/models/rf_model_combined.joblib"
cp -f "models/features_combined.joblib" "app/models/features_combined.joblib"
echo "Model app diperbarui."

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  print_step "Menjalankan unit tests"
  "$PYTHON_PATH" -m unittest discover -v
else
  echo "Skip tests sesuai parameter --skip-tests."
fi

if [[ "$ZIP_OUTPUT" -eq 1 ]]; then
  print_step "Membuat zip output model"
  zip_path="output_model_klorofil_konversi_${timestamp}.zip"
  rm -f "$zip_path"
  (
    cd models
    zip -r "../$zip_path" .
  )
  echo "Zip dibuat: $zip_path"
fi

print_step "Ringkasan evaluasi"
if [[ -f "models/evaluation_comparison.csv" ]]; then
  "$PYTHON_PATH" -c "from train_rf import print_evaluation_comparison_csv; print_evaluation_comparison_csv('models/evaluation_comparison.csv')"
else
  echo "models/evaluation_comparison.csv belum ditemukan."
fi

echo
echo "Pipeline selesai."
echo "Log tersimpan di: $log_path"
