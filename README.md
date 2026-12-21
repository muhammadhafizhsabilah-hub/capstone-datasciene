# Capstone Data Science: Prediksi Pengajuan Retur Pesanan E-Commerce

| File | Isi |
|---|---|
| `Capstone_Retur_Ecommerce.ipynb` | EDA, 9 model, perbandingan, interpretasi |
| `utils.py` | Fungsi preprocessing (dipakai notebook dan aplikasi) |
| `app.py`, `model.joblib` | Aplikasi Streamlit dan model terbaik |

## Hasil (data uji, kelas retur)

| Model | F1 Direct* | F1 Preprocessing | F1 Tuning |
|---|---|---|---|
| Logistic Regression | 0.848 | 0.690 | 0.698 |
| Random Forest | 0.923 | 0.809 | **0.808** |
| Voting (LR+KNN+DT) | 0.843 | 0.762 | 0.704 |

\*Skor Direct terlalu optimistis karena `return_reason` (data leakage) ikut menjadi fitur.

## Analisis
- **Direct ke Preprocessing:** skor turun karena `return_reason` dibuang. Ini penurunan yang wajar, hasilnya lebih jujur.
- **Tuning Logistic Regression:** F1 naik sedikit (0.690 ke 0.698). Model linear tetap terbatas.
- **Tuning Random Forest:** praktis setara (0.809 ke 0.808); recall naik (0.786 ke 0.814), precision turun.
- **Tuning Voting:** F1 data uji turun (0.762 ke 0.704). Pencarian hanya 6 kombinasi dan tidak mencakup konfigurasi default (misalnya pohon tanpa batas kedalaman), sehingga hasilnya lebih lemah.
- **Model terbaik:** Random Forest tuning, dipilih dari CV F1 data latih tertinggi (0.790), bukan dari data uji.
- **Faktor utama:** jumlah kontak ke layanan dukungan, kenaikan nilai pesanan, skor survei, dan rating. Ini hubungan prediktif, belum tentu sebab-akibat.
- **Keterbatasan:** kontak dukungan dan skor survei bisa saja tercatat setelah retur diajukan. Waktu pencatatannya perlu dipastikan sebelum model dipakai sungguhan.

## Menjalankan
```
pip install -r requirements.txt
streamlit run app.py
```
Deploy: share.streamlit.io, pilih repo ini, branch `main`, file `app.py`, Python 3.12.
