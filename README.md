# Mixture Weibull Studio — Dashboard Interaktif SA & GA

Aplikasi web interaktif **1 file tunggal (`app.py`)** untuk estimasi parameter **Maximum Likelihood Estimation (MLE)** pada distribusi *Two-Component Mixture Weibull* menggunakan **Simulated Annealing (SA)** dan **Genetic Algorithm (GA)** (*Fixed Bounds* & *EM-Adaptive Search Space*), dibandingkan terhadap metode klasik **Newton–Raphson (NR)** dan **Expectation–Maximization (EM)**.

- **Pengembang:** Reisaldy F.J.T (NRP `6003252005`)
- **Mata Kuliah:** Komputasi Statistika Intensif (KSI) — Topik B
- **Rujukan Utama:** Kılıç, M. B., Şahin, Y., & Koca, M. B. (2021). *Genetic algorithm approach with an adaptive search space based on EM algorithm in two-component mixture Weibull parameter estimation*. *Computational Statistics*, 36(2), 1219–1242. `https://doi.org/10.1007/s00180-020-01044-5`

---

## Cara Menjalankan di Komputer Lokal

1. Pastikan Python 3.10+ sudah terpasang, lalu pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
3. Browser akan otomatis terbuka di `http://localhost:8501`.

---

## Fitur Utama Dashboard

1. **Overview & Kurva Distribusi (Soft-UI):** Ringkasan KPI pemenang, *overlay* histogram dan kurva **PDF, CDF, Survival $S(x)$, serta Hazard $h(x)$**, *Donut Chart* skor $R^2$, daftar status konvergensi, tabel perbandingan metrik `DEF / Bias / MSE / AD / CVM / RMSE / R² / KS`, serta tombol unduh CSV.
2. **Lanskap 3D & Animasi Bergerak (SA vs GA):** Permukaan **3D Log-Likelihood Surface** yang dapat diputar 360°, animasi bergerak **▶ Play / ⏸ Pause** lintasan titik SA vs populasi GA di peta kontur maupun perubahan kurva PDF dari iterasi awal hingga konvergen, serta visualisasi penyempitan ruang pencarian **EM-Adaptive**.
3. **Eksperimen Simulasi & Sensitivitas Parameter (Bab IV):** Eksplorasi hasil Monte Carlo (4 Skenario × 4 ukuran sampel), pengaruh *initial solution* (`Dekat`, `Sedang`, `Jauh`), analisis sensitivitas parameter SA & GA, plus fitur **Mini Monte Carlo Langsung**.
4. **Panduan Penggunaan (*Help / User Manual*) & Metodologi:** Dokumentasi lengkap rumus, alur algoritma, cara pakai aplikasi, dan interpretasi metrik.

---

## Cara Deploy ke Streamlit Community Cloud (Gratis)

1. Unggah isi folder `program_aplikasi/` (minimal `app.py`, `requirements.txt`, `.streamlit/config.toml`, dan `hasil_eksperimen/*.csv` agar Tab 3 langsung terisi) ke repositori GitHub.
2. Masuk ke `https://share.streamlit.io`, klik **New app**, pilih repositori Anda dan atur **Main file path** ke `app.py` (atau `program_aplikasi/app.py` sesuai struktur repo).
3. Klik **Deploy** untuk mendapatkan URL publik aplikasi.
