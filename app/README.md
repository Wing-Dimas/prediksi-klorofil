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
4. Aplikasi mengekstrak 28 fitur warna.
5. Fitur gambar dalam satu sampel dirata-ratakan.
6. Model Random Forest memprediksi nilai klorofil total konversi.

Ukuran upload mengikuti data per sampel:

- `kering`: 10 gambar per prediksi.
- `basah`: 10 gambar per prediksi.

Model yang dipakai:

- `models/rf_model_combined.joblib`
- `models/features_combined.joblib`

Cara menjalankan lokal:

```bash
pip install -r requirements.txt
python app.py
```

Untuk deploy ke Hugging Face Spaces, upload seluruh isi folder `app`.
