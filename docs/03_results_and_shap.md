# Hasil Eksperimen Final & Interpretasi SHAP (`master_v2`)

Semua angka di bawah bersumber langsung dari file output di [`results/master_v2/`](../results/master_v2/) (`comparison.csv`, `best_parameters.json`, `interpretation.txt`, `shap_comparison.csv`, dan `shap_interpretation.txt`).

## 1. Performa pada Test Set (`8.013` baris; Stunted = `3.240`, Not Stunted = `4.773`)

| Model | Imbalance Method | Accuracy | Precision | **Recall** | **F1** | **ROC-AUC** | TN / FP / FN / TP | Best CV F1 |
|---|---|---:|---:|---:|---:|---:|---|---:|
| XGBoost | Baseline | 0.9609 | 0.9612 | 0.9414 | 0.9512 | 0.9928 | 4650 / 123 / 190 / 3050 | 0.9508 |
| XGBoost | Class Weight | 0.9579 | 0.9476 | 0.9485 | 0.9480 | 0.9926 | 4603 / 170 / 167 / 3073 | 0.9486 |
| XGBoost | SMOTE-NC | 0.9578 | 0.9459 | **0.9500** | 0.9480 | 0.9926 | 4597 / 176 / 162 / 3078 | 0.9483 |
| XGBoost | SMOTE-NC + ENN | 0.9568 | **0.9668** | 0.9250 | 0.9454 | 0.9911 | 4670 / 103 / 243 / 2997 | 0.9466 |
| LightGBM | Baseline | **0.9613** | 0.9584 | 0.9454 | 0.9518 | 0.9932 | 4640 / 133 / 177 / 3063 | 0.9507 |
| **LightGBM** | **Class Weight** | 0.9611 | 0.9469 | **0.9574** | **0.9521** | **0.9934** | 4599 / 174 / **138** / **3102** | 0.9490 |
| LightGBM | SMOTE-NC | 0.9577 | 0.9453 | 0.9503 | 0.9478 | 0.9930 | 4595 / 178 / 161 / 3079 | 0.9488 |
| LightGBM | SMOTE-NC + ENN | 0.9586 | **0.9690** | 0.9272 | 0.9476 | 0.9912 | 4677 / 96 / 236 / 3004 | 0.9462 |

*(Nilai dibulatkan 4 desimal untuk keterbacaan; nilai presisi penuh tersedia di `results/master_v2/comparison.csv`.)*

## 2. Hyperparameter Terbaik (`best_parameters.json`)
- **XGBoost — Baseline:** `n_estimators=300, max_depth=7, learning_rate=0.1, gamma=0.1`
- **XGBoost — Class Weight:** `n_estimators=300, max_depth=7, learning_rate=0.05, gamma=0.3`
- **XGBoost — SMOTE-NC:** `n_estimators=100, max_depth=7, learning_rate=0.2, gamma=0`
- **XGBoost — SMOTE-NC + ENN:** `n_estimators=300, max_depth=3, learning_rate=0.2, gamma=0.3`
- **LightGBM — Baseline:** `n_estimators=300, max_depth=5, learning_rate=0.1, num_leaves=63`
- **LightGBM — Class Weight:** `n_estimators=200, max_depth=7, learning_rate=0.1, num_leaves=63`
- **LightGBM — SMOTE-NC:** `n_estimators=300, max_depth=7, learning_rate=0.05, num_leaves=63`
- **LightGBM — SMOTE-NC + ENN:** `n_estimators=200, max_depth=5, learning_rate=0.2, num_leaves=15`

## 3. Poin Analisis Utama (`interpretation.txt`)
1. **Model Terbaik Secara Keseluruhan:** **LightGBM — Class Weight** meraih **Recall tertinggi (`0.957407`)**, **F1 tertinggi (`0.952118`)**, dan **ROC-AUC tertinggi (`0.993406`)**, dengan jumlah *False Negative* paling rendah (`138` kasus stunting terlewat dari `3.240`).
2. **Algorithm-Level vs Data-Level:**
   - Pada LightGBM, `Class Weight` mengungguli `SMOTE-NC` baik di Recall (`+0.007099`) maupun F1 (`+0.004296`).
   - Pada XGBoost, `SMOTE-NC` sedikit lebih tinggi di Recall dibanding `Class Weight` (`0.9500` vs `0.9485`), tetapi F1 dan Accuracy justru lebih rendah dibanding `Baseline`.
   - **Kesimpulan untuk dataset ini (mild imbalance ~60:40):** Resampling (`SMOTE-NC` / `SMOTE-NC + ENN`) **tidak diperlukan** untuk mencapai F1 terbaik pada split ini.
3. **Dampak ENN (`SMOTE-NC + ENN` vs `SMOTE-NC`):**
   - Menurunkan Recall secara konsisten (XGBoost `-0.025000`, FN `+81`; LightGBM `-0.023148`, FN `+75`) dan sedikit menurunkan F1, sambil menaikkan Precision (`+0.0209` XGBoost; `+0.0237` LightGBM).
4. **Trade-off Recall–Precision:** Dibanding Baseline, `Class Weight` dan `SMOTE-NC` menaikkan Recall dengan konsekuensi penurunan Precision; sebaliknya `SMOTE-NC + ENN` menaikkan Precision dengan mengorbankan Recall.

## 4. Interpretabilitas Model dengan SHAP
Dilakukan pada **1 model terpilih per algoritma** (F1 terbaik per algoritma): **XGBoost (Baseline)** dan **LightGBM (Class Weight)** menggunakan sampel `2.000` baris dari `X_test`.

Sumber: [`results/master_v2/shap_comparison.csv`](../results/master_v2/shap_comparison.csv)
| Feature | Mean \|SHAP\| XGBoost (Baseline) | Rank XGBoost | Mean \|SHAP\| LightGBM (Class Weight) | Rank LightGBM |
|---|---:|---:|---:|---:|
| `Height` | 5.8077 | 1 | 5.3287 | 1 |
| `Age (Month)` | 4.6064 | 2 | 4.1632 | 2 |
| `Gender` | 0.7527 | 3 | 0.5935 | 3 |
| `Weight` | 0.1900 | 4 | 0.2373 | 4 |

- **Ranking global identik** di kedua algoritma: **`Height > Age (Month) > Gender > Weight`** (korelasi Spearman = `1.000000`).
- Nilai SHAP positif mendorong prediksi ke arah `Stunted (1)` relatif terhadap *base value* (dalam skala log-odds).
- Catatan: Mean |SHAP| menunjukkan kontribusi fitur terhadap keputusan model, bukan bukti kausalitas atau signifikansi statistik.
