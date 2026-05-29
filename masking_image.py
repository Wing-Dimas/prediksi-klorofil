import argparse
import random
import re
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_LABELS = ["kering", "basah"]
DEFAULT_SUHU_FOLDERS = ["T1", "T2", "T3"]
DEFAULT_EXTENSIONS = [".tif", ".tiff", ".jpg", ".jpeg", ".png", ".TIF", ".TIFF"]
OUTPUT_DATASET_COLUMNS = [
    "Sampel",
    "gambar",
    "Berat",
    "Volume",
    "FP",
    "A665",
    "A649",
    "klorofil total",
    "klorofil total konversi",
]
CANONICAL_COLUMNS = {
    "sampel": "Sampel",
    "gambar": "gambar",
    "berat": "Berat",
    "volume": "Volume",
    "fp": "FP",
    "a665": "A665",
    "a649": "A649",
    "klorofil total": "klorofil total",
    "klorofil total konversi": "klorofil total konversi",
    "klorofil total (konversi)": "klorofil total konversi",
}


def mask_background(img_bgr):
    """
    Remove background using HSV saturation channel and Otsu thresholding.

    Returns:
        img_masked: BGR image with background set to black.
        mask: binary mask where 255 means leaf and 0 means background.
    """
    hsv_image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    saturation_channel = hsv_image[:, :, 1]
    blur = cv2.GaussianBlur(saturation_channel, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, kernel)

    img_masked = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_clean)
    return img_masked, mask_clean


def calculate_coverage(mask):
    total_pixels = mask.size
    detected_pixels = np.count_nonzero(mask)
    return (detected_pixels / total_pixels) * 100


def canonical_column_name(value):
    normalized = re.sub(r"\s+", " ", str(value).strip().lower())
    return CANONICAL_COLUMNS.get(normalized)


def column_index_from_cell_ref(cell_ref):
    letters = re.match(r"([A-Z]+)", cell_ref).group(1)
    index = 0
    for letter in letters:
        index = index * 26 + (ord(letter) - ord("A") + 1)
    return index - 1


def load_shared_strings(zip_file):
    if "xl/sharedStrings.xml" not in zip_file.namelist():
        return []

    namespace = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    root = ET.fromstring(zip_file.read("xl/sharedStrings.xml"))
    shared_strings = []
    for item in root.findall("m:si", namespace):
        texts = [text_node.text or "" for text_node in item.findall(".//m:t", namespace)]
        shared_strings.append("".join(texts))
    return shared_strings


def cell_value(cell, shared_strings, namespace):
    value_node = cell.find("m:v", namespace)
    if value_node is None:
        return ""

    raw_value = value_node.text or ""
    if cell.attrib.get("t") == "s" and raw_value != "":
        return shared_strings[int(raw_value)]
    return raw_value


def workbook_sheet_paths(zip_file):
    main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package_rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"

    workbook_root = ET.fromstring(zip_file.read("xl/workbook.xml"))
    relationships_root = ET.fromstring(zip_file.read("xl/_rels/workbook.xml.rels"))
    relationship_map = {
        relationship.attrib["Id"]: relationship.attrib["Target"]
        for relationship in relationships_root.findall(f"{{{package_rel_ns}}}Relationship")
    }

    sheets = {}
    for sheet in workbook_root.find(f"{{{main_ns}}}sheets"):
        sheet_name = sheet.attrib["name"]
        relationship_id = sheet.attrib[f"{{{rel_ns}}}id"]
        target = relationship_map[relationship_id]
        sheet_path = "xl/" + target.lstrip("/") if not target.startswith("xl/") else target
        sheets[sheet_name] = sheet_path
    return sheets


def read_xlsx_sheet_rows(xlsx_path, sheet_name):
    namespace = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zip_file:
        shared_strings = load_shared_strings(zip_file)
        sheet_paths = workbook_sheet_paths(zip_file)
        if sheet_name not in sheet_paths:
            raise ValueError(f"Sheet '{sheet_name}' tidak ditemukan. Sheet tersedia: {list(sheet_paths)}")

        sheet_root = ET.fromstring(zip_file.read(sheet_paths[sheet_name]))
        rows = []
        for row_node in sheet_root.findall(".//m:sheetData/m:row", namespace):
            row_values = {}
            max_index = -1
            for cell in row_node.findall("m:c", namespace):
                cell_ref = cell.attrib["r"]
                col_index = column_index_from_cell_ref(cell_ref)
                row_values[col_index] = cell_value(cell, shared_strings, namespace)
                max_index = max(max_index, col_index)
            rows.append([row_values.get(index, "") for index in range(max_index + 1)])
        return rows


def normalize_spectro_rows(rows):
    if not rows:
        return pd.DataFrame(columns=OUTPUT_DATASET_COLUMNS)

    required = {"Sampel", "gambar", "klorofil total", "klorofil total konversi"}
    header_index = None
    column_map = {}

    for row_index, header in enumerate(rows):
        candidate_map = {}
        for index, column_name in enumerate(header):
            canonical = canonical_column_name(column_name)
            if canonical:
                candidate_map[index] = canonical

        if required.issubset(set(candidate_map.values())):
            header_index = row_index
            column_map = candidate_map
            break

    if header_index is None:
        found = set()
        for row in rows:
            for column_name in row:
                canonical = canonical_column_name(column_name)
                if canonical:
                    found.add(canonical)
        missing = required - found
        raise ValueError(f"Kolom wajib tidak ditemukan di data spektro: {sorted(missing)}")

    found = set(column_map.values())
    missing = required - found
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan di data spektro: {sorted(missing)}")

    current_metadata = {}
    output_rows = []
    metadata_columns = [column for column in OUTPUT_DATASET_COLUMNS if column != "gambar"]

    for row in rows[header_index + 1:]:
        row_data = {}
        for index, canonical in column_map.items():
            row_data[canonical] = row[index] if index < len(row) else ""

        if not any(str(value).strip() for value in row_data.values()):
            continue

        for column in metadata_columns:
            value = row_data.get(column, "")
            if str(value).strip() != "":
                current_metadata[column] = value

        image_name = row_data.get("gambar", "")
        if str(image_name).strip() == "":
            continue
        if canonical_column_name(image_name) == "gambar":
            continue

        if not current_metadata.get("Sampel"):
            raise ValueError(f"Baris gambar '{image_name}' tidak memiliki Sampel sebelumnya.")

        output_row = {column: current_metadata.get(column, "") for column in metadata_columns}
        output_row["gambar"] = image_name
        output_rows.append(output_row)

    df = pd.DataFrame(output_rows, columns=OUTPUT_DATASET_COLUMNS)
    for column in OUTPUT_DATASET_COLUMNS:
        if column not in ["Sampel", "gambar"]:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def convert_spectro_workbook(xlsx_path, output_dir, labels):
    xlsx_path = Path(xlsx_path)
    output_dir = Path(output_dir)
    if not xlsx_path.exists():
        print(f"[WARN] File spektro tidak ditemukan, konversi CSV dilewati: {xlsx_path}")
        return {}

    written_paths = {}
    with zipfile.ZipFile(xlsx_path) as zip_file:
        available_sheets = workbook_sheet_paths(zip_file)

    for label in labels:
        sheet_name = next((sheet for sheet in available_sheets if sheet.lower() == label.lower()), None)
        if sheet_name is None:
            print(f"[WARN] Sheet untuk label '{label}' tidak ditemukan di {xlsx_path.name}.")
            continue

        rows = read_xlsx_sheet_rows(xlsx_path, sheet_name)
        df = normalize_spectro_rows(rows)
        destination = output_dir / label / f"dataset_daun_{label}.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(destination, index=False)
        written_paths[label] = destination
        print(f"[INFO] Dataset spektro '{label}' disimpan: {destination} ({df.shape[0]} baris)")

    return written_paths


def find_original_image(input_dir, output_dir, output_file, suhu_folders, extensions):
    relative_output = output_file.relative_to(output_dir)
    original_stem = relative_output.with_suffix("")

    for suhu in suhu_folders:
        for ext in extensions:
            candidate = input_dir / suhu / original_stem.with_suffix(ext)
            if candidate.exists():
                return candidate
    return None


def save_preview(input_dir, output_dir, suhu_folders, extensions, image_size, n_sample=6):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_files = list(output_dir.rglob("*.png"))

    if not output_files:
        print("[WARN] Belum ada gambar output untuk preview.")
        return None

    sample_files = random.sample(output_files, min(n_sample, len(output_files)))
    row_count = len(sample_files)
    fig, axes = plt.subplots(row_count, 2, figsize=(8, row_count * 3))

    if row_count == 1:
        axes = np.expand_dims(axes, 0)

    fig.suptitle(
        "Preview Masking - Kiri: Original | Kanan: Hasil Masking",
        fontsize=12,
        fontweight="bold",
    )

    for i, output_file in enumerate(sample_files):
        original_file = find_original_image(input_dir, output_dir, output_file, suhu_folders, extensions)

        ax_original = axes[i][0]
        if original_file:
            original_bgr = cv2.imread(str(original_file))
            if original_bgr is not None:
                original_bgr = cv2.resize(original_bgr, image_size)
                ax_original.imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
            else:
                ax_original.text(0.5, 0.5, "Original tidak bisa dibaca", ha="center", va="center", color="red")
        else:
            ax_original.text(0.5, 0.5, "Original tidak ditemukan", ha="center", va="center", color="red")
        ax_original.set_title(f"Original\n{output_file.stem}", fontsize=8)
        ax_original.axis("off")

        ax_masked = axes[i][1]
        masked_bgr = cv2.imread(str(output_file))
        if masked_bgr is not None:
            ax_masked.imshow(cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2RGB))
        else:
            ax_masked.text(0.5, 0.5, "Masked tidak bisa dibaca", ha="center", va="center", color="red")
        ax_masked.set_title("Hasil Masking", fontsize=8)
        ax_masked.axis("off")

    plt.tight_layout()
    preview_path = output_dir / "preview_masking.png"
    plt.savefig(str(preview_path), dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Preview disimpan: {preview_path}")
    return preview_path


def collect_images(input_dir, label, suhu_folders, extensions):
    input_dir = Path(input_dir)
    image_files = []

    for suhu in suhu_folders:
        source_dir = input_dir / suhu / label
        if not source_dir.exists():
            continue
        for ext in extensions:
            image_files.extend(source_dir.rglob(f"*{ext}"))

    return sorted(image_files)


def find_source_root(input_dir, image_path, label, suhu_folders):
    for suhu in suhu_folders:
        source_dir = Path(input_dir) / suhu / label
        try:
            image_path.relative_to(source_dir)
            return source_dir
        except ValueError:
            continue
    return None


def segment_images(
    input_dir,
    output_dir,
    image_size,
    labels,
    suhu_folders,
    extensions,
    min_coverage=5.0,
):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    log_rows = []

    for label in labels:
        destination_dir = output_dir / label
        destination_dir.mkdir(parents=True, exist_ok=True)

        image_files = collect_images(input_dir, label, suhu_folders, extensions)
        if not image_files:
            print(f"[WARN] Tidak ada gambar ditemukan untuk label '{label}' di {input_dir}.")
            continue

        print(f"[INFO] Ditemukan {len(image_files)} gambar untuk label '{label}'.")
        print(f"[INFO] Menyimpan hasil ke: {destination_dir}\n")

        for i, image_path in enumerate(image_files, start=1):
            source_root = find_source_root(input_dir, image_path, label, suhu_folders)
            if source_root is None:
                print(f"  [SKIP] Gagal menentukan path relatif untuk {image_path}")
                continue

            relative_path = image_path.relative_to(source_root)
            output_path = (destination_dir / relative_path).with_suffix(".png")
            output_path.parent.mkdir(parents=True, exist_ok=True)

            img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if img is None:
                print(f"  [SKIP] Tidak bisa dibaca: {image_path.name}")
                continue

            img_resized = cv2.resize(img, image_size)
            img_masked, mask = mask_background(img_resized)
            coverage = calculate_coverage(mask)
            cv2.imwrite(str(output_path), img_masked)

            log_rows.append(
                {
                    "nama_file": image_path.name,
                    "input_file": str(image_path),
                    "output_file": str(output_path),
                    "label": label,
                    "coverage_pct": round(coverage, 2),
                    "status": "OK" if coverage > min_coverage else "PERIKSA",
                }
            )

            if i % 10 == 0 or i == len(image_files):
                print(f"  [{i:3d}/{len(image_files)}] {image_path.name} - coverage: {coverage:.1f}%")

        print(f"\n[SELESAI] Label '{label}' selesai diproses.\n")

    low_coverage = [row for row in log_rows if row["status"] == "PERIKSA"]
    if low_coverage:
        print(f"\n[PERINGATAN] {len(low_coverage)} gambar coverage <= {min_coverage}%:")
        for row in low_coverage:
            print(f"  {row['nama_file']} ({row['coverage_pct']}%)")

    return log_rows


def save_log(log_rows, log_path):
    if not log_rows:
        print("[WARN] Tidak ada log masking untuk disimpan.")
        return None

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    df_log = pd.DataFrame(log_rows)
    df_log.to_csv(log_path, index=False)

    print(f"\n[INFO] Log disimpan: {log_path}")
    print("\nStatistik Coverage:")
    print(df_log.groupby("label")["coverage_pct"].describe())
    return log_path


def parse_args():
    parser = argparse.ArgumentParser(description="Mask background gambar daun dari folder image.")
    parser.add_argument("--input-dir", default="image", help="Folder input berisi T1/T2/T3 dan label basah/kering.")
    parser.add_argument("--output-dir", default="images_masked", help="Folder output gambar hasil masking.")
    parser.add_argument("--log-path", default="log_masking.csv", help="Path CSV log masking.")
    parser.add_argument("--spectro-xlsx", default="Data uji spektro.xlsx", help="File Excel data spektro yang ikut dikonversi ke CSV dataset.")
    parser.add_argument("--skip-masking", action="store_true", help="Lewati proses masking gambar dan hanya jalankan proses lain seperti konversi spektro.")
    parser.add_argument("--skip-spectro-csv", action="store_true", help="Lewati konversi Excel spektro ke dataset CSV.")
    parser.add_argument("--labels", nargs="+", default=DEFAULT_LABELS, help="Label folder yang diproses.")
    parser.add_argument("--suhu-folders", nargs="+", default=DEFAULT_SUHU_FOLDERS, help="Folder suhu/sesi, misalnya T1 T2 T3.")
    parser.add_argument("--width", type=int, default=256, help="Lebar resize gambar.")
    parser.add_argument("--height", type=int, default=256, help="Tinggi resize gambar.")
    parser.add_argument("--min-coverage", type=float, default=5.0, help="Batas coverage minimum sebelum status PERIKSA.")
    parser.add_argument("--preview", action="store_true", help="Simpan preview before/after masking.")
    parser.add_argument("--preview-samples", type=int, default=6, help="Jumlah sampel preview.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    image_size = (args.width, args.height)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  MEMULAI PROSES MASKING")
    print("=" * 60)
    print(f"INPUT_DIR  : {input_dir}")
    print(f"OUTPUT_DIR : {output_dir}")
    print(f"LABEL      : {args.labels}")
    print(f"SUHU       : {args.suhu_folders}")
    print(f"IMAGE_SIZE : {image_size}")

    log_rows = []
    if not args.skip_masking:
        log_rows = segment_images(
            input_dir=input_dir,
            output_dir=output_dir,
            image_size=image_size,
            labels=args.labels,
            suhu_folders=args.suhu_folders,
            extensions=DEFAULT_EXTENSIONS,
            min_coverage=args.min_coverage,
        )
        save_log(log_rows, args.log_path)
    else:
        print("[INFO] Proses masking gambar dilewati.")

    if not args.skip_spectro_csv:
        convert_spectro_workbook(
            xlsx_path=args.spectro_xlsx,
            output_dir=output_dir,
            labels=args.labels,
        )

    if args.preview and log_rows:
        save_preview(
            input_dir=input_dir,
            output_dir=output_dir,
            suhu_folders=args.suhu_folders,
            extensions=DEFAULT_EXTENSIONS,
            image_size=image_size,
            n_sample=args.preview_samples,
        )

    print("\nSTEP MASKING SELESAI.")


if __name__ == "__main__":
    main()
