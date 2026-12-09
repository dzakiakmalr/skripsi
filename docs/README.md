# Project Context Index — Prediksi Stunting Balita Jeneponto

Dokumen-dokumen di folder `docs/` ini dibuat sebagai **memori konteks persisten** agar AI assistant (maupun kolaborator) langsung memahami struktur, metodologi, aturan anti-leakage, dan hasil final project tanpa harus membaca ulang seluruh notebook (`1.5 MB`) atau menebak-nebak isi eksperimen.

## Ringkasan Singkat Project
- **Topik:** Klasifikasi status stunting balita (Kabupaten Jeneponto) menggunakan **XGBoost** dan **LightGBM** dengan perbandingan metode penanganan *class imbalance*.
- **Notebook Kanonik (Saat Ini / v2):** [`notebooks/master_notebook_v2_smote_nc_classweight.ipynb`](../notebooks/master_notebook_v2_smote_nc_classweight.ipynb)
- **Direktori Output Kanonik (v2):** [`results/master_v2/`](../results/master_v2/)
- **Dataset Mentah:** [`data/raw/Overall Data.xlsx`](../data/raw/Overall%20Data.xlsx) (40.071 baris × 11 kolom)
- **Target & Kelas Positif:** `Height for Age` → `Not Stunted = 0`, **`Stunted = 1`** (`POS_LABEL = 1`).
- **Fitur Predictor (Hanya 4 Fitur Mentah):** `Gender`, `Age (Month)`, `Weight`, `Height`.

## Daftar Dokumen di `docs/`
1. **[`01_data_and_cleaning.md`](./01_data_and_cleaning.md)** — Skema dataset, perbaikan bug tipe data `Weight` (`day.month` & gram→kg), rincian 7 baris yang di-drop, aturan anti-data-leakage (`FORBIDDEN` columns), encoding, dan split stratified 80:20.
2. **[`02_methodology_and_experiments.md`](./02_methodology_and_experiments.md)** — Desain eksperimen `master_v2` (8 kombinasi: 2 algoritma × 4 metode imbalance), konfigurasi `ImbPipeline` di dalam 5-fold CV, grid hyperparameter, batasan metodologi, serta perbedaan dengan eksperimen lama (v1 di [`ringkasan.md`](../ringkasan.md)).
3. **[`03_results_and_shap.md`](./03_results_and_shap.md)** — Tabel metrik final seluruh 8 model (`comparison.csv`), hyperparameter terbaik (`best_parameters.json`), poin interpretasi otomatis (`interpretation.txt`), dan hasil analisis SHAP (`shap_comparison.csv`, `shap_interpretation.txt`).
4. **[`04_artifacts_and_environment.md`](./04_artifacts_and_environment.md)** — Peta file artefak (`results/master_v2/`, `data/processed/`, `models/`), environment Python (`.venv`), dependensi, dan status verifikasi eksekusi notebook.

## Aturan Kritis untuk AI (Jangan Dilanggar)
1. **Jangan campurkan hasil v1 dan v2:** [`ringkasan.md`](../ringkasan.md) di root adalah catatan eksperimen **v1** (notebook `01_eda`–`07_comparison` yang sudah dihapus, memakai `SMOTE-ENN` sebelum CV dan baseline tanpa tuning). Sumber kebenaran terbaru adalah **`master_v2`** di `notebooks/master_notebook_v2_smote_nc_classweight.ipynb` dan `results/master_v2/`.
2. **Anti-Data-Leakage:** Kolom turunan antropometri (`Weight for Age`, `Z-Score W/A`, `Z-Score H/A`, `Weight for Height`, `Z-Score W/H`, `No.`, `Height for Age`) **dilarang** masuk sebagai fitur (`FORBIDDEN`). Resampling (`SMOTE-NC`, `ENN`) wajib berada di dalam `ImbPipeline` pada training fold CV, **bukan** sebelum split atau sebelum CV.
3. **Metrik Utama:** Kelas positif adalah `Stunted (1)`. Fokus evaluasi pada **Recall (Stunted)**, **F1-Score (Stunted)**, dan **ROC-AUC** (bukan sekadar Accuracy).
4. **Kejujuran Fakta:** Hanya laporkan angka, nama file, dan temuan yang benar-benar ada di `results/master_v2/` atau output eksekusi notebook. Jangan mengklaim uji signifikansi statistik (mis. McNemar) atau benchmark multi-run jika belum dijalankan.
