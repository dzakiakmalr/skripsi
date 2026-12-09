# Metodologi & Desain Eksperimen (`master_v2`)

Dokumen ini menjelaskan desain eksperimen di [`notebooks/master_notebook_v2_smote_nc_classweight.ipynb`](../notebooks/master_notebook_v2_smote_nc_classweight.ipynb) serta perubahannya dari versi lama (v1).

## 1. Evolusi dari v1 ke v2
File [`ringkasan.md`](../ringkasan.md) di root mencatat eksperimen **v1** (notebook `01_eda` s.d. `07_comparison` yang kini sudah dihapus). Audit metodologi terhadap v1 menemukan dua kelemahan utama:
1. **Resampling sebelum CV:** Di v1, `SMOTE-ENN` diterapkan sekali ke seluruh `X_train` sebelum `GridSearchCV`, sehingga sampel sintetis dan induknya bisa terpisah antara fold train dan validasi (menyebabkan skor CV terlalu optimistik ≈ `0.996`).
2. **Perbandingan tidak setara:** Di v1, skenario *Baseline* memakai parameter *default* tanpa tuning, sedangkan *SMOTE-ENN* di-tuning. Selain itu, `SMOTE` biasa tidak mengenali fitur nominal `Gender`.

**Revisi `master_v2` memperbaiki seluruh hal di atas:**
- Semua 8 kombinasi (2 algoritma × 4 metode) di-tuning dengan grid yang sama per algoritma dan 5-fold CV identik.
- Resampling dipindahkan ke dalam **`imblearn.pipeline.Pipeline` (`ImbPipeline`)** sehingga hanya berjalan di dalam masing-masing training fold CV.
- Menggunakan **`SMOTE-NC`** (`categorical_features=[0]`) agar `Gender` diperlakukan sebagai fitur nominal, bukan kontinu.

## 2. Matriks Eksperimen (8 Kombinasi)
- **Algoritma:** `XGBoost` (`XGBClassifier`, `tree_method="hist"`, `eval_metric="logloss"`) dan `LightGBM` (`LGBMClassifier`).
- **4 Metode Penanganan Imbalance (`METHODS`):**
  1. **`Baseline`**: Tanpa resampling, tanpa class weight (`scale_pos_weight=1` untuk XGBoost; `is_unbalance=False` untuk LightGBM).
  2. **`Class Weight`** *(Algorithm-level)*:
     - XGBoost: `scale_pos_weight = 19091 / 12960` (`≈ 1.473071`).
     - LightGBM: `is_unbalance=True`, `class_weight=None`.
  3. **`SMOTE-NC`** *(Data-level)*: `SMOTENC(categorical_features=[0], random_state=42, k_neighbors=5, sampling_strategy="auto")`.
  4. **`SMOTE-NC + ENN`** *(Hybrid data-level)*: `SMOTENC(...)` diikuti `EditedNearestNeighbours(n_neighbors=3)`.

### Distribusi Kelas pada Demo Resampling (`X_train`, 32.051 baris)
Sumber: [`results/master_v2/resampling_distribution.csv`](../results/master_v2/resampling_distribution.csv)
| Kondisi | Not Stunted (0) | Stunted (1) | Total |
|---|---:|---:|---:|
| Original (`X_train`) | 19.091 | 12.960 | 32.051 |
| `SMOTE-NC` | 19.091 | 19.091 | 38.182 |
| `SMOTE-NC + ENN` | 19.091 | 17.534 | 36.625 |

*(Catatan: validasi pasca-resampling memastikan `Gender` tetap bernilai diskret `{0, 1}`.)*

## 3. Hyperparameter Tuning & Cross-Validation
- **Skema CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` — *fold* identik (`cv_splits`) dipakai untuk semua 8 eksperimen.
- **Metrik Optimasi:** `scoring="f1"` (kelas positif `Stunted = 1`), `refit=True`.
- **Search Space (masing-masing 81 kombinasi × 5 fold = 405 fit per eksperimen; total `3.240` CV fits):**
  - **XGBoost (`xgb_grid`):**
    - `model__n_estimators`: `[100, 200, 300]`
    - `model__max_depth`: `[3, 5, 7]`
    - `model__learning_rate`: `[0.05, 0.1, 0.2]`
    - `model__gamma`: `[0, 0.1, 0.3]`
  - **LightGBM (`lgbm_grid`):**
    - `model__n_estimators`: `[100, 200, 300]`
    - `model__max_depth`: `[3, 5, 7]`
    - `model__learning_rate`: `[0.05, 0.1, 0.2]`
    - `model__num_leaves`: `[15, 31, 63]`
- **Konfigurasi Komputasi:** `RANDOM_STATE = 42`, `GRID_N_JOBS = 4`, `MODEL_N_JOBS = 1`, `joblib.Memory` cache sementara per eksperimen.

## 4. Batasan Metodologi yang Diakui di Notebook
1. Pemulihan nilai `Weight` bertipe tanggal menggunakan asumsi format `day.month` (validitas bergantung pada konvensi sistem pencatatan Excel asal).
2. Penghapusan 5 baris akibat `Weight for Height` kosong tetap dipertahankan demi konsistensi kohort, meski kolom tersebut tidak dipakai sebagai fitur.
3. EDA dilakukan pada keseluruhan data bersih sebelum split sebagai deskripsi kohort, tidak digunakan untuk memilih parameter model.
4. Fitur `Height`, `Age (Month)`, dan `Gender` secara klinis/antropometri berkaitan langsung dengan definisi label `Height for Age`, sehingga performa model mencerminkan pembelajaran fungsi batas antropometri tersebut.
5. Pengukuran `Tuning Time` dan `Refit Time` adalah pengukuran satu-kali (*single-run*) pada mesin lokal (indikatif, bukan benchmark statistik multi-run).
