# Bedah Jurnal dan Praktik Komputasi MANOVA (Kelompok Josjis)

Repositori ini berisi laporan bedah jurnal, skrip replikasi komputasi **Two-Way MANOVA** dan **Descriptive Discriminant Analysis (DDA)**, dataset, grafik diagnostik, serta arsip verifikasi sitasi untuk tugas mata kuliah **Statistika Multivariat** (Program Studi S1 Matematika, FMIPA, Universitas Negeri Surabaya).

## Artikel Utama yang Dibedah
- **Judul:** *Progression in training volume and perceived psychological and physiological training distress in Norwegian student athletes: A cross-sectional study*
- **Penulis:** C. Nyhus Hagum, E. Tønnessen, & S. A. I. Shalfawi (2022)
- **Jurnal:** *PLOS ONE*, 17(2), e0263575
- **DOI:** `10.1371/journal.pone.0263575`

## Struktur Folder
- `Laporan_Bedah_Jurnal_MANOVA_Kelompok_Josjis.tex` — Sumber LaTeX laporan lengkap (siap dikompilasi di Overleaf, TeX Live, atau MiKTeX).
- `praktik_manova_hagum2022.py` — Skrip Python untuk replikasi matriks korelasi, uji asumsi multivariat (Mardia & Box's M), 4 model Two-Way MANOVA Tipe III, DDA, dan pembuatan 5 grafik.
- `S1_Dataset_Hagum_2022.xlsx` — Dataset mentah suplemen dari PLOS ONE ($N = 608$).
- `dataset_bersih_hagum2022.csv` — Dataset hasil pembersihan (nilai `-999` dikonversi menjadi `NaN`).
- `hasil_replikasi_python.json` — Ringkasan hasil perhitungan numerik dalam format JSON.
- `fig1_matriks_korelasi.png` s.d. `fig5_interaksi_tv_schoolyear.png` — Lima gambar hasil analisis yang direferensikan oleh file `.tex`.
- `Jurnal_Hagum_2022_PLOS_ONE.json` — Metadata dan konten artikel utama.
- `sitasi_referensi_json/` — Arsip JSON verifikasi sitasi dan audit klaim pustaka.

## Cara Menjalankan Replikasi Python
```bash
pip install -r requirements.txt
python praktik_manova_hagum2022.py
```

## Cara Kompilasi Laporan LaTeX
Pastikan file `.tex` berada dalam satu folder yang sama dengan `fig1_matriks_korelasi.png` hingga `fig5_interaksi_tv_schoolyear.png`, lalu kompilasi menggunakan `pdflatex` (2x run) atau unggah ke Overleaf.
