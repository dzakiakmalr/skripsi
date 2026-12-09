# Environment, Artefak, dan Status Verifikasi

Dokumen ini memetakan seluruh file artefak hasil eksekusi dan spesifikasi environment agar mudah direproduksi atau dilanjutkan.

## 1. Environment & Dependensi
- **Virtual Environment:** `.venv/` di root project.
- **Python (tercatat di `model_manifest.json`):** `3.14.3` (Windows AMD64).
- **Paket utama (`requirements.txt` & `model_manifest.json`):**
  - `pandas` (`3.0.5`), `numpy` (`2.5.2`), `scipy`, `openpyxl`, `jinja2`
  - `scikit-learn`, `imbalanced-learn` (`0.14.2`)
  - `xgboost` (`3.4.1`), `lightgbm` (`4.7.0`), `shap`
  - `joblib` (`1.5.3`), `threadpoolctl`, `matplotlib`, `seaborn`
  - `jupyter`, `ipykernel`, `ipython`

## 2. Peta Artefak `results/master_v2/`
Semua output kanonik eksperimen `master_v2` tersimpan di [`results/master_v2/`](../results/master_v2/):

### Data & Metrik
- `comparison.csv` — Tabel metrik lengkap 8 kombinasi (Accuracy, Precision, Recall, F1, ROC-AUC, TN/FP/FN/TP, Best CV F1, Tuning/Refit Time, Best Hyperparameters).
- `comparison_deltas.csv` — Selisih metrik antar metode (mis. Class Weight vs Baseline, SMOTE-NC vs Baseline, ENN vs SMOTE-NC).
- `best_parameters.json` — Hyperparameter terbaik hasil `GridSearchCV` untuk 8 model.
- `resampling_distribution.csv` — Distribusi kelas Original vs SMOTE-NC vs SMOTE-NC + ENN pada `X_train`.
- `cv_xgboost_1.csv` .. `cv_xgboost_4.csv` & `cv_lightgbm_1.csv` .. `cv_lightgbm_4.csv` — Hasil lengkap seluruh kombinasi CV per eksperimen.
- `test_predictions.csv` — Prediksi kelas & probabilitas seluruh 8 model pada `8.013` baris test set.
- `interpretation.txt` — Ringkasan interpretasi otomatis perbandingan metrik.
- `run_manifest.json` & `verification.json` — Manifest eksekusi dan verifikasi otomatis.

### Model Tersimpan (`results/master_v2/models/`)
- `best_models.joblib` — 8 pipeline model terbaik siap pakai tanpa re-training.
- `experiment_state.joblib` — State eksperimen lengkap.
- `model_manifest.json` — Metadata, SHA256 kedua file `.joblib`, versi paket, dan validasi bahwa kedua arsip mereproduksi seluruh 8 prediksi dan probabilitas test set secara identik.

### Artefak SHAP
- `shap_comparison.csv`, `shap_importance_xgboost.csv`, `shap_importance_lightgbm.csv`
- `shap_local_examples.csv`, `shap_interpretation.txt`, `shap_metadata.json`, `shap_section_review.json`
- Plot SHAP (`.png`): `shap_bar_*`, `shap_beeswarm_*`, `shap_dependence_*_age_month.png`, `shap_dependence_*_height.png`, `shap_local_*_tp.png`, `shap_local_*_fn.png`.

### Visualisasi Evaluasi (`.png`)
- `confusion_matrices.png`, `roc_curves.png`, `recall.png`, `f1.png`, `roc_auc.png`, `tuning_time.png`, `refit_time.png`.

## 3. Status Verifikasi Terakhir (`verification.json`)
```json
{
  "executed_code_cells": 57,
  "notebook_error_outputs": 0,
  "eda_cleaning_code_preserved": true,
  "experiments": 8,
  "cv_fits": 3240,
  "test_rows": 8013,
  "metrics_recomputed_from_saved_predictions": "passed"
}
```

## 4. Catatan File Legacy (v1)
- [`ringkasan.md`](../ringkasan.md) di root dan file `.joblib` di [`data/processed/`](../data/processed/) (`X_train.joblib`, `X_train_resampled.joblib`, dll.) berasal dari alur v1 sebelum konsolidasi ke `master_notebook_v2_smote_nc_classweight.ipynb`. Jangan gunakan angka metrik dari `ringkasan.md` untuk melaporkan hasil `master_v2`.
