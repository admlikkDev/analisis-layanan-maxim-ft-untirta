#!/bin/bash
echo "1. Merender ulang README.md dan HTML..."
quarto render index.py --to gfm -o README.md
quarto render index.py --to html

echo "2. Mengirim perubahan ke GitHub..."
git add .
git commit -m "Update laporan analisis $(date +'%Y-%m-%d %H:%M')"
git push

echo "Selesai! Halaman GitHub sudah terbarui."