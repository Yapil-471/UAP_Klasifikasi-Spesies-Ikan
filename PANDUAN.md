# Panduan pengerjaan

## A. Konfirmasi ke asisten lab (lakukan lebih dulu)
Foto asli dataset hanya sekitar 430, sedangkan modul meminta minimal 3.000 gambar dengan augmentasi maksimal 1:4 (430 x 5 = 2.150).
- Jika 2.150 diterima: lanjut apa adanya.
- Jika tidak: tambahkan minimal 170 foto asli (total 600) dari sumber lain yang boleh dipakai, taruh di `tambahan/<Nama Kelas>/`, lalu tambahkan folder itu ke `--raw`. Cantumkan sumbernya di README. Nama folder kelas harus sama persis.

## B. Training di Google Colab
1. Buka colab.research.google.com, unggah `notebooks/training_colab.ipynb`.
2. Aktifkan T4 GPU, jalankan sel dari atas, unggah `klasifikasi-ikan.zip` saat diminta.
3. Unduh `hasil.zip`, ekstrak ke folder proyek (timpa berkas lama).

## C. Coba di laptop
`pip install pdm`, lalu `pdm install` dan `pdm run web`. Uji dengan foto uji (lihat `reports/split.csv`) dan foto dari internet.

## D. GitHub
Buat repository kosong, lalu di folder proyek:
```bash
git init
git add .
git commit -m "Klasifikasi ikan ResNet50 vs MobileNetV2 dengan Grad-CAM"
git branch -M main
git remote add origin https://github.com/USERNAME/klasifikasi-ikan.git
git push -u origin main
```
Gunakan `git push`, bukan unggah lewat browser: `resnet50.onnx` sekitar 94 MB (batas unggah browser 25 MB, batas push 100 MB per berkas). Peringatan untuk berkas di atas 50 MB itu wajar.

## E. Deploy di Render (paket gratis)
1. Masuk ke render.com dengan akun GitHub.
2. New > Blueprint, pilih repository (memakai `render.yaml`).
3. Setelah aktif, salin URL ke bagian Live Demo di README.

Layanan gratis tidur setelah 15 menit tanpa pengunjung dan butuh sekitar 1 menit untuk bangun. CPU-nya kecil, jadi ResNet50 akan terasa lambat. **Buka situsnya beberapa menit sebelum demo.**

## F. Sebelum dikumpulkan
- [ ] Bagian Analisis di README sudah diisi dengan angkamu sendiri
- [ ] Tautan live demo berfungsi
- [ ] Kedua tautan (GitHub dan demo) sudah dimasukkan ke spreadsheet
- [ ] Sudah membaca `TANYA_JAWAB.md` dan memahami kodenya
