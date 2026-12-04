#!/bin/bash
echo "1. Merender laporan web ke index.html..."
quarto render index.py --to html -o index.html

echo "2. Membuat halaman depan README.md dengan link ke web..."
cat << 'MD' > README.md
# Analisis Pengaruh Tarif, Waktu Tunggu, dan Keamanan Layanan Maxim terhadap Kepuasan Mahasiswa FT Untirta

Laporan analisis data interaktif lengkap dengan tabel statistik, pengujian regresi, dan visualisasi grafik dapat dibaca langsung melalui halaman web berikut:

👉 **[Buka Laporan Analisis Interaktif](https://admlikkdev.github.io/tugas-statistika-analisis-data/)**

---

### Ringkasan File dalam Repositori
* `index.html` — Halaman laporan utama yang telah di-render.
* `index.py` — Kode sumber analisis (Python & Quarto).
* `PENGARUH TARIF, WAKTU TUNGGU, DAN KEAMANAN LAYANAN MAXIM TERHADAP KEPUASAN MAHASISWA FAKULTAS TEKNIK UNTIRTA.csv` — Dataset kuesioner ($n = 47$).
MD

echo "3. Mengirim perubahan ke GitHub..."
git add .
git commit -m "Update web laporan ke index.html $(date +'%Y-%m-%d %H:%M')"
git push

echo "Selesai! Tunggu 1-2 menit lalu buka https://admlikkdev.github.io/tugas-statistika-analisis-data/"
