---
title: Prediksi Klorofil Daun
sdk: gradio
app_file: app.py
pinned: false
---

# Prediksi Klorofil Daun

Aplikasi Gradio untuk deploy di Hugging Face Spaces.

Alur aplikasi:

1. Upload gambar daun.
2. Pilih kondisi daun: `kering` atau `basah`.
3. Aplikasi melakukan masking otomatis.
4. Aplikasi mengekstrak fitur warna dari hasil masking.
5. Fitur gambar dalam satu sampel dirata-ratakan.
6. Model Random Forest memprediksi nilai klorofil total konversi.

Ukuran upload mengikuti data per sampel:

- `kering`: 10 gambar per prediksi.
- `basah`: 10 gambar per prediksi.

Model yang dipakai:

- Aplikasi memprioritaskan marker `models/best_model.json` (di dalam folder `app`).
- Jika marker belum ada, fallback ke:
  - `models/rf_model_selected.joblib`
  - `models/features_selected.joblib`
- Untuk kebutuhan pengembangan lokal, aplikasi masih bisa fallback ke `../research/models/...` bila artefak di `app/models` tidak ada.

Cara menjalankan lokal:

```bash
./run_app.sh --install-deps
./run_app.sh
```

Untuk deploy ke Hugging Face Spaces, upload seluruh isi folder `app`.
