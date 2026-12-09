# Data, Cleaning, dan Aturan Anti-Leakage

Dokumen ini merangkum asal data, temuan *data quality*, aturan pembersihan, pemilihan fitur, dan pembagian train/test pada eksperimen kanonik (`master_v2`).

## 1. Sumber Data
- **File utama yang dibaca notebook:** `data/raw/Overall Data.xlsx` (40.071 baris × 11 kolom).
- **File sumber tahunan di `dataset/`:** `2021.xlsx`, `2022.xlsx`, `2023.xlsx`, `2024.xlsx`, serta salinan `Overall Data.xlsx`.
- Notebook hanya membaca `data/raw/Overall Data.xlsx` satu kali di awal (Cell 3).

## 2. Pembersihan Data (`40.071` → `40.064` baris)

### A. Perbaikan Kolom `Weight` (Bug Parsing Excel)
- **Masalah:** Kolom `Weight` di file Excel terbaca bercampur tipe data (`datetime`, `int`/`float`, `str`) karena Excel di *locale* Indonesia mengonversi angka desimal (mis. `13.9` atau `3.5`) menjadi tanggal dengan format **`DD.MM`** (`day.month`).
- **Perbaikan:** Nilai bertipe `datetime` direkonstruksi ke desimal menggunakan pola **`day.month`** (bukan `month.day` yang sempat menjadi bug di iterasi awal v1). Total perbaikan menyentuh 20.158 nilai `Weight`.
- **Koreksi satuan gram → kg (5 baris, tidak di-drop):** Baris `No.` `39449`, `39991`, `40013`, `40028`, `40035` semuanya berusia `0` bulan (bayi baru lahir) dengan nilai mentah `2800`–`3100` gram → dibagi `1000` menjadi `2.8`–`3.1` kg.

### B. Baris yang Dihapus (Total 7 Baris)
Konvensi: `No.` adalah ID 1-based (`baris fisik Excel = No. + 1`).
1. **Outlier `Weight = 91` (1 baris):** `No. 26337` (Gender `F`, Age `28.0`, Weight `91`, Height `84.0`, `Weight for Height = NaN`) — mustahil secara biologis untuk balita 28 bulan.
2. **Missing `Age (Month)` (2 baris):** `No. 38602` (`M`, Weight `5`, Height `60.0`) dan `No. 38716` (`F`, Weight `3.5`, Height `48.0`) — fitur kunci kosong, tidak diimputasi agar tidak menyuntikkan nilai sintetis.
3. **Missing `Weight for Height` (5 baris):** `No. 619`, `2336`, `5959`, `14395`, dan `26337` (irisan dengan outlier di atas). Meskipun `Weight for Height` dibuang pada tahap *feature selection*, aturan *drop* ini tetap dipertahankan di `master_v2` demi konsistensi kohort dengan baseline master (`40.071 - 7 = 40.064`).

## 3. Feature Selection & Anti-Data-Leakage
- **Target (`TARGET_COL`):** `Height for Age`
  - Mapping: `Not Stunted = 0`, `Stunted = 1` (`POS_LABEL = 1`).
- **Predictor (`FEATURES` — 4 fitur mentah):**
  1. `Gender` — di-encode manual: `{"M": 0, "F": 1}` (index kolom `0`, ditandai sebagai `categorical_indices = [0]` untuk `SMOTE-NC`).
  2. `Age (Month)` — numerik (bulan).
  3. `Weight` — numerik (kg).
  4. `Height` — numerik (cm).
- **Kolom Terlarang (`FORBIDDEN`):**
  `{"Weight for Age", "Z-Score W/A", "Z-Score H/A", "Weight for Height", "Z-Score W/H", "No.", "Height for Age"}`
  Kolom-kolom ini dibuang sebelum pemodelan karena merupakan turunan langsung Z-score/status gizi WHO yang akan menyebabkan *target leakage*.

## 4. Train-Test Split (`80:20` Stratified)
- Menggunakan `train_test_split(..., test_size=0.20, stratify=y, random_state=42)`.
- **Total data bersih:** `40.064` baris.
- **Training set (`X_train`, `y_train`):** `32.051` baris (`80%`)
  - `Not Stunted (0)`: `19.091` (`59.56%`)
  - `Stunted (1)`: `12.960` (`40.44%`)
  - Rasio `scale_pos_weight = 19091 / 12960 ≈ 1.473071`
- **Test set (`X_test`, `y_test`):** `8.013` baris (`20%`)
  - `Not Stunted (0)`: `4.773` (`59.57%`)
  - `Stunted (1)`: `3.240` (`40.43%`)
- **Validasi Integritas:** Notebook menyimpan `X_train_snapshot`, `y_train_snapshot`, `X_test_snapshot`, `y_test_snapshot` dan memanggil `assert_original_data()` sebelum setiap eksperimen tuning, evaluasi, dan SHAP untuk memastikan data split asli tidak pernah termodifikasi.
