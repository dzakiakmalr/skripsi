### **Checklist PENGEMBANGAN / REVISI KODINGAN NOTEBOOK (Action Items Baru)**

Bagian ini merupakan pekerjaan rumah (PR) kodingan yang **belum ada di** **master\_notebook\_v2** dan wajib ditambahkan berdasarkan instruksi pak endra:

* [ ] **Eksperimen Pemilihan Fitur Otomatis (** **Feature Selection / RFECV** **)**
  * *Kondisi saat ini:* Notebook langsung menetapkan 4 fitur (`Gender`, `Age (Month)`, `Weight`, `Height`) secara manual (*hardcoded*)[80]. Dosen menuntut adanya dasar metodologis kuantitatif[81].
  * **Tugas Koding:**
    * [ ] Buat sel baru sebelum tahap pembagian data untuk menjalankan **RFECV** (*Recursive Feature Elimination with Cross-Validation*) dari `sklearn.feature_selection`.
    * [ ] Gunakan estimator pohon (seperti `RandomForestClassifier` atau `DecisionTreeClassifier`) untuk membuktikan secara empiris bahwa pemilihan 4 fitur antropometri tersebut memang menghasilkan skor optimal dan tidak ada fitur redundan[84].
    * [ ] Simpan grafik eliminasi fitur (*number of features vs cross-validation score*) untuk dimasukkan ke Bab III naskah skripsi.
* [ ] **Eksperimen Kurva Pembelajaran (** **Learning Curve** **) untuk Verifikasi** **Overfitting**
  * *Kondisi saat ini:* Dosen menyoroti nilai ROC-AUC yang sangat tinggi (\~0,99) dan menyatakan bahwa ROC-AUC saja tidak cukup membuktikan model bebas *overfitting*; dosen meminta grafik perbandingan performa *train* vs *validation/test*[85]. Di notebook baru ada kurva ROC, belum ada kurva *learning curve*[35][36].
  * **Tugas Koding:**
    * [ ] Buat fungsi menggunakan `sklearn.model_selection.learning_curve` untuk model terbaik (LightGBM *Class Weight* dan XGBoost *Baseline*).
    * [ ] Plot perbandingan nilai *loss/error* atau *F1-score* antara data latih (*training score*) dan data validasi (*validation score*) terhadap penambahan ukuran data pelatihan (*training examples*).
    * [ ] Pastikan selisih (*gap*) antara kurva *training* dan *validation* stabil dan menyempit, membuktikan model tergeneralisasi dengan baik tanpa mengalami *overfitting*[86].
* [x] **Penyederhanaan dan Kurasi Output SHAP**
  * *Kondisi saat ini:* Notebook menghasilkan terlalu banyak plot dependensi/scatter untuk setiap kombinasi fitur[65][66]. Dosen meminta grafik SHAP tidak terlalu banyak agar fokus dan mudah dibaca penguji[88].
  * **Tugas Koding:**
    * [x] Cukup pertahankan dan ekspor 1 *Beeswarm Summary Plot* global representatif untuk masing-masing model terbaik (LightGBM dan XGBoost)[63][64].
    * [x] Cukup pertahankan 1 contoh representatif *Waterfall Plot* lokal untuk kasus *True Positive* (TP) dan 1 untuk *False Negative* (FN)[67].
