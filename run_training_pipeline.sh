#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/prediksi-klorofil-matplotlib}"
# Ensure local package imports like `from research...` resolve when scripts are executed directly.
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_PATH="./.venv/bin/python"
TARGET="klorofil total konversi"
N_JOBS="8"
RANDOM_SEARCH_ITER="40"
VERBOSE="1"
REUSE_BEST_PARAMS=0
BEST_MODEL_JSON="research/models/best_model.json"
BEST_MODEL_LABEL="auto"
INPUT_DIR="image"
SPECTRO_XLSX="Data uji spektro.xlsx"
BASAH_CSV="images_masked/basah/extracted_features_basah.csv"
KERING_CSV="images_masked/kering/extracted_features_kering.csv"
TEST_SIZE="0.2"
RANDOM_STATE="42"
MODEL_DIR="research/models"
PROFILE="local"
CONFIG_FILE=""
INSTALL_DEPS=0
SKIP_MASKING=0
SKIP_FEATURE_EXTRACTION=0
SKIP_TESTS=0
ZIP_OUTPUT=0
LOCK_DIR="$SCRIPT_DIR/.training.lock"
TRAINING_PID=""

apply_profile() {
  local profile="$1"
  case "$profile" in
    local)
      ;;
    colab)
      if [[ "$PYTHON_PATH" == "./.venv/bin/python" ]]; then
        PYTHON_PATH="python3"
      fi
      if [[ "$N_JOBS" == "20" ]]; then
        N_JOBS="-1"
      fi
      if [[ "$SKIP_TESTS" == "0" ]]; then
        SKIP_TESTS=1
      fi
      if [[ "$INPUT_DIR" == "image" && ! -d "$INPUT_DIR" && -d "/content/image" ]]; then
        INPUT_DIR="/content/image"
      fi
      ;;
    *)
      echo "Profile tidak dikenali: $profile (pilihan: local|colab)"
      exit 1
      ;;
  esac
}

load_config() {
  local config_path="$1"
  if [[ ! -f "$config_path" ]]; then
    echo "File config tidak ditemukan: $config_path"
    exit 1
  fi
  local first_content
  first_content="$(grep -E -m1 '^[[:space:]]*[^#[:space:]].*' "$config_path" || true)"
  if [[ "$first_content" == *":"* ]]; then
    parse_yaml_config "$config_path"
  else
    # Backward compatible for old KEY=VALUE config
    # shellcheck disable=SC1090
    source "$config_path"
    normalize_legacy_sync_flags
  fi
}

trim_spaces() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf "%s" "$value"
}

strip_surrounding_quotes() {
  local value="$1"
  if [[ ${#value} -ge 2 ]]; then
    if [[ "${value:0:1}" == "\"" && "${value: -1}" == "\"" ]]; then
      value="${value:1:${#value}-2}"
    elif [[ "${value:0:1}" == "'" && "${value: -1}" == "'" ]]; then
      value="${value:1:${#value}-2}"
    fi
  fi
  printf "%s" "$value"
}

bool_to_int() {
  local value="${1,,}"
  case "$value" in
    1|true|yes|on)
      printf "1"
      ;;
    0|false|no|off)
      printf "0"
      ;;
    *)
      printf ""
      ;;
  esac
}

normalize_legacy_sync_flags() { :; }

apply_config_key_value() {
  local raw_key="$1"
  local value="$2"
  local key="${raw_key^^}"
  local bool_value
  case "$key" in
    PROFILE)
      PROFILE="$value"
      ;;
    PYTHON_PATH|PYTHONPATH)
      PYTHON_PATH="$value"
      ;;
    INSTALL_DEPS)
      bool_value="$(bool_to_int "$value")"
      [[ -n "$bool_value" ]] && INSTALL_DEPS="$bool_value"
      ;;
    TARGET)
      TARGET="$value"
      ;;
    BASAH_CSV)
      BASAH_CSV="$value"
      ;;
    KERING_CSV)
      KERING_CSV="$value"
      ;;
    TEST_SIZE)
      TEST_SIZE="$value"
      ;;
    RANDOM_STATE)
      RANDOM_STATE="$value"
      ;;
    MODEL_DIR)
      MODEL_DIR="$value"
      ;;
    N_JOBS)
      N_JOBS="$value"
      ;;
    CV_SPLITS)
      # Compat lama; tetap diterima walau train_rf sekarang ignore
      :
      ;;
    RANDOM_SEARCH_ITER)
      RANDOM_SEARCH_ITER="$value"
      ;;
    VERBOSE)
      VERBOSE="$value"
      ;;
    REUSE_BEST_PARAMS)
      bool_value="$(bool_to_int "$value")"
      [[ -n "$bool_value" ]] && REUSE_BEST_PARAMS="$bool_value"
      ;;
    BEST_MODEL_JSON)
      BEST_MODEL_JSON="$value"
      ;;
    BEST_MODEL_LABEL)
      BEST_MODEL_LABEL="$value"
      ;;
    INPUT_DIR)
      INPUT_DIR="$value"
      ;;
    SPECTRO_XLSX)
      SPECTRO_XLSX="$value"
      ;;
    SKIP_MASKING)
      bool_value="$(bool_to_int "$value")"
      [[ -n "$bool_value" ]] && SKIP_MASKING="$bool_value"
      ;;
    SKIP_FEATURE_EXTRACTION)
      bool_value="$(bool_to_int "$value")"
      [[ -n "$bool_value" ]] && SKIP_FEATURE_EXTRACTION="$bool_value"
      ;;
    SKIP_TESTS)
      bool_value="$(bool_to_int "$value")"
      [[ -n "$bool_value" ]] && SKIP_TESTS="$bool_value"
      ;;
    ZIP_OUTPUT)
      bool_value="$(bool_to_int "$value")"
      [[ -n "$bool_value" ]] && ZIP_OUTPUT="$bool_value"
      ;;
  esac
}

parse_yaml_config() {
  local config_path="$1"
  local raw_line
  while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
    local line key value
    line="$(trim_spaces "$raw_line")"
    [[ -z "$line" || "${line:0:1}" == "#" ]] && continue
    [[ "$line" != *:* ]] && continue
    if [[ "$line" == *" #"* ]]; then
      line="${line%% #*}"
      line="$(trim_spaces "$line")"
    fi
    key="$(trim_spaces "${line%%:*}")"
    value="$(trim_spaces "${line#*:}")"
    [[ -z "$key" ]] && continue
    value="$(strip_surrounding_quotes "$value")"
    apply_config_key_value "$key" "$value"
  done < "$config_path"
}

usage() {
  cat <<'EOF'
Usage: ./run_training_pipeline.sh [options]

Options:
  --profile NAME       Preset konfigurasi: local|colab (default: local)
  --config FILE        Load konfigurasi YAML (flat key:value). KEY=VALUE lama masih didukung
  --python-path PATH    Path python executable (default: ./.venv/bin/python)
  --install-deps        Install dependencies via `python -m pip install -r requirements.txt`
  --target TEXT         Target kolom untuk training (default: "klorofil total konversi")
  --basah-csv PATH      CSV fitur basah untuk train_rf.py (default: images_masked/basah/extracted_features_basah.csv)
  --kering-csv PATH     CSV fitur kering untuk train_rf.py (default: images_masked/kering/extracted_features_kering.csv)
  --test-size FLOAT     Nilai test-size train/test split (default: 0.2)
  --random-state N      Random seed train/test split (default: 42)
  --model-dir DIR       Folder output artifacts model (default: research/models)
  --n-jobs N            Nilai --n-jobs untuk train_rf.py (default: 20, profile colab: -1)
  --random-search-iter N Jumlah kombinasi acak RandomizedSearchCV per search (default: 40)
  --verbose N           Level verbose search (default: 1, pakai 0 untuk senyap)
  --reuse-best-params   Skip RandomizedSearchCV, refit langsung dari best_model.json + best_params
  --best-model-json PATH Path marker model terbaik (default: research/models/best_model.json)
  --best-model-label NAME Pilih kandidat marker: auto|full_features|selected_features (default: auto)
  --input-dir DIR       Folder input gambar untuk masking (default: image)
  --spectro-xlsx FILE   File Excel spektro untuk masking_image.py (default: Data uji spektro.xlsx)
  --skip-masking        Lewati langkah masking_image.py
  --skip-feature-extraction Lewati langkah feature_extraction.py
  --skip-tests          Lewati unit tests
  --zip-output          Buat zip isi folder models di akhir pipeline
  -h, --help            Tampilkan bantuan

Contoh local:
  ./run_training_pipeline.sh --config research/config/training.pipeline.local.yaml

Contoh colab:
  ./run_training_pipeline.sh --config research/config/training.pipeline.colab.yaml
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python-path)
      PYTHON_PATH="$2"
      shift 2
      ;;
    --profile)
      PROFILE="$2"
      apply_profile "$PROFILE"
      shift 2
      ;;
    --config)
      CONFIG_FILE="$2"
      load_config "$CONFIG_FILE"
      shift 2
      ;;
    --install-deps)
      INSTALL_DEPS=1
      shift
      ;;
    --target)
      TARGET="$2"
      shift 2
      ;;
    --basah-csv)
      BASAH_CSV="$2"
      shift 2
      ;;
    --kering-csv)
      KERING_CSV="$2"
      shift 2
      ;;
    --test-size)
      TEST_SIZE="$2"
      shift 2
      ;;
    --random-state)
      RANDOM_STATE="$2"
      shift 2
      ;;
    --model-dir)
      MODEL_DIR="$2"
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
    --reuse-best-params)
      REUSE_BEST_PARAMS=1
      shift
      ;;
    --best-model-json)
      BEST_MODEL_JSON="$2"
      shift 2
      ;;
    --best-model-label)
      BEST_MODEL_LABEL="$2"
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
    --skip-feature-extraction)
      SKIP_FEATURE_EXTRACTION=1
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

apply_profile "$PROFILE"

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

if [[ "$PYTHON_PATH" == "python3" || "$PYTHON_PATH" == "python" ]]; then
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

if [[ "$INSTALL_DEPS" -eq 1 ]]; then
  echo "[INFO] Menginstall dependencies..."
  "$PYTHON_PATH" -m pip install -r requirements.txt
fi

timestamp="$(date +"%Y%m%d_%H%M%S")"
log_dir="$SCRIPT_DIR/research/logs"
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
echo "Profile         : $PROFILE"
echo "Config file     : ${CONFIG_FILE:-<none>}"
echo "Target          : $TARGET"
echo "Averaging method: group by Sampel + condition"
echo "Basah CSV       : $BASAH_CSV"
echo "Kering CSV      : $KERING_CSV"
echo "Test size       : $TEST_SIZE"
echo "Random state    : $RANDOM_STATE"
echo "Model dir       : $MODEL_DIR"
echo "N jobs          : $N_JOBS"
echo "CV method       : LeaveOneOut"
echo "Random iter     : $RANDOM_SEARCH_ITER"
echo "Verbose         : $VERBOSE"
echo "Reuse best      : $REUSE_BEST_PARAMS"
echo "Best marker     : $BEST_MODEL_JSON"
echo "Best label      : $BEST_MODEL_LABEL"
echo "Input dir       : $INPUT_DIR"
echo "Spectro xlsx    : $SPECTRO_XLSX"
echo "Python          : $PYTHON_PATH"
echo "Log             : $log_path"

if [[ "$SKIP_MASKING" -eq 0 ]]; then
  print_step "Masking gambar dan konversi Data uji spektro.xlsx"
  "$PYTHON_PATH" research/masking_image.py --preview --input-dir "$INPUT_DIR" --spectro-xlsx "$SPECTRO_XLSX"
else
  echo "Skip masking sesuai parameter --skip-masking."
fi

if [[ "$SKIP_FEATURE_EXTRACTION" -eq 0 ]]; then
  print_step "Ekstraksi fitur dari gambar masked"
  "$PYTHON_PATH" research/feature_extraction.py
else
  echo "Skip feature extraction sesuai parameter --skip-feature-extraction."
fi

if [[ ! -s "$BASAH_CSV" ]] || [[ ! -s "$KERING_CSV" ]]; then
  echo "Error: File extracted features kosong atau tidak ditemukan."
  echo "Basah CSV : $BASAH_CSV"
  echo "Kering CSV: $KERING_CSV"
  echo "Periksa data input gambar, hasil masking, atau path CSV input."
  exit 1
fi

print_step "Training Random Forest combined model"
if [[ "$REUSE_BEST_PARAMS" -eq 1 ]]; then
  if [[ ! -f "$BEST_MODEL_JSON" ]]; then
    echo "Error: best_model.json tidak ditemukan: $BEST_MODEL_JSON"
    echo "Jalankan training penuh sekali dulu untuk menghasilkan marker best model."
    exit 1
  fi
  training_args=(
    research/refit_best_model.py
    --basah-csv "$BASAH_CSV" \
    --kering-csv "$KERING_CSV" \
    --best-model-json "$BEST_MODEL_JSON" \
    --best-model-label "$BEST_MODEL_LABEL" \
    --target "$TARGET" \
    --test-size "$TEST_SIZE" \
    --random-state "$RANDOM_STATE" \
    --model-dir "$MODEL_DIR" \
    --n-jobs "$N_JOBS"
  )
else
  training_args=(
    research/train_rf.py
    --basah-csv "$BASAH_CSV" \
    --kering-csv "$KERING_CSV" \
    --target "$TARGET" \
    --test-size "$TEST_SIZE" \
    --random-state "$RANDOM_STATE" \
    --model-dir "$MODEL_DIR" \
    --n-jobs "$N_JOBS" \
    --random-search-iter "$RANDOM_SEARCH_ITER" \
    --verbose "$VERBOSE"
  )
fi
setsid "$PYTHON_PATH" "${training_args[@]}" &
TRAINING_PID=$!
wait "$TRAINING_PID"
TRAINING_PID=""

if [[ "$SKIP_TESTS" -eq 0 ]]; then
  print_step "Menjalankan unit tests"
  "$PYTHON_PATH" -m unittest discover -s research/tests -v
else
  echo "Skip tests sesuai parameter --skip-tests."
fi

if [[ "$ZIP_OUTPUT" -eq 1 ]]; then
  print_step "Membuat zip output model"
  zip_path="output_model_klorofil_konversi_${timestamp}.zip"
  rm -f "$zip_path"
  (
    cd "$MODEL_DIR"
    zip -r "../$zip_path" .
  )
  echo "Zip dibuat: $zip_path"
fi

print_step "Ringkasan evaluasi"
if [[ "$REUSE_BEST_PARAMS" -eq 1 ]]; then
  if [[ "$BEST_MODEL_LABEL" == "auto" ]]; then
    resolved_label="$("$PYTHON_PATH" -c "import json; print(json.load(open('$BEST_MODEL_JSON', encoding='utf-8'))['best_model']['model_label'])")"
  else
    resolved_label="$BEST_MODEL_LABEL"
  fi
  refit_metrics_path="$MODEL_DIR/metrics_refit_${resolved_label}.json"
  if [[ -f "$refit_metrics_path" ]]; then
    "$PYTHON_PATH" -c "import json; m=json.load(open('$refit_metrics_path', encoding='utf-8')); print(f\"model={m['source_model_label']} holdout_r2={m['holdout']['r2']:.4f} holdout_mae={m['holdout']['mae']:.4f} holdout_rmse={m['holdout']['rmse']:.4f}\")"
  else
    echo "File ringkasan refit belum ditemukan: $refit_metrics_path"
  fi
elif [[ -f "$MODEL_DIR/evaluation_comparison.csv" ]]; then
  "$PYTHON_PATH" -c "from research.train_rf import print_evaluation_comparison_csv; print_evaluation_comparison_csv('$MODEL_DIR/evaluation_comparison.csv')"
else
  echo "$MODEL_DIR/evaluation_comparison.csv belum ditemukan."
fi

echo
echo "Pipeline selesai."
echo "Log tersimpan di: $log_path"
