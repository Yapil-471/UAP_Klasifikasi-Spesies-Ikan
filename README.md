# 🐟 FishLens: Fish Species Recognition System

### Klasifikasi Spesies Ikan pada Citra Digital: ResNet50 vs MobileNetV2 dengan Visualisasi Grad-CAM Berbasis Web

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Training-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Inference-005CED?logo=onnx&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit&logoColor=white)
![PDM](https://img.shields.io/badge/PDM-Package_Manager-AC75D7)

---

🔗 **Live demo:** https://uapklasifikasi-spesies-ikan.streamlit.app/

## 📑 Daftar Isi
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Arsitektur Model](#-arsitektur-model)
- [Perbandingan Performa](#-perbandingan-performa)
- [Performa per Kelas](#-performa-per-kelas)
- [Analisis](#-analisis)
- [Fitur Aplikasi](#-fitur-aplikasi)
- [Instalasi](#-instalasi)
- [Cara Menggunakan](#-cara-menggunakan)
- [Live Demo](#-live-demo)
- [Struktur Proyek](#-struktur-proyek)
- [Pengembangan Selanjutnya](#-pengembangan-selanjutnya)
- [Referensi](#-referensi)
- [Penyusun](#-penyusun)

---

## 🔎 Overview
Mengenali jenis ikan secara manual membutuhkan pengetahuan khusus dan waktu, misalnya saat menyortir hasil tangkapan. Proyek ini membangun aplikasi web berbasis Streamlit yang mengklasifikasikan 9 jenis hewan laut (8 ikan dan udang), membandingkan dua model deep learning, dan memperlihatkan area gambar yang memengaruhi prediksi dengan Grad-CAM.

**Konteks akademik:** Ujian Akhir Praktikum (UAP) Machine Learning, Laboratorium Informatika, Universitas Muhammadiyah Malang.

**Sorotan**
- ✅ Dua model transfer learning: **ResNet50** dan **MobileNetV2**
- ✅ Visualisasi **Grad-CAM** untuk tiga kelas teratas
- ✅ Perbandingan kedua model pada satu gambar yang sama
- ✅ Halaman metrik evaluasi di dalam aplikasi

---

## 📊 Dataset
| Informasi | Keterangan |
|---|---|
| Nama | [A Large Scale Fish Dataset](https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset) |
| Sumber | Kaggle (Ulucan, Karakaya, Turkan) |
| Data yang dipakai | 429 foto asli (`NA_Fish_Dataset`) |
| Setelah augmentasi 1:4 | 2.145 gambar (429 asli + 1.716 augmentasi) |
| Jumlah kelas | 9 |

**Kelas:** Black Sea Sprat, Gilt-Head Bream, Hourse Mackerel (ikan selar), Red Mullet, Red Sea Bream, Sea Bass, Shrimp (udang), Striped Red Mullet, dan Trout. Jumlah foto per kelas ada di [`reports/data_summary.json`](reports/data_summary.json).

> Penulisan "Hourse Mackerel" mengikuti nama folder asli pada dataset.

### Pembagian Data
| Bagian | Foto asli | Total setelah augmentasi |
|---|---:|---:|
| Train | 295 | 1.475 |
| Validasi | 67 | 335 |
| Uji | 67 | 335 |
| **Total** | **429** | **2.145** |

### Preprocessing dan Augmentasi
- Split 70/15/15 dilakukan pada foto asli **sebelum** augmentasi, agar variasi satu foto tidak bocor antar bagian
- Augmentasi 1:4: flip horizontal, rotasi, zoom/crop, kecerahan, dan kontras
- Ukuran input 224 x 224 piksel, normalisasi ImageNet
- Bobot kelas untuk mengimbangi jumlah foto yang tidak sama

> ⚠️ Total 2.145 gambar masih **di bawah minimum 3.000** pada modul UAP. Foto asli yang tersedia hanya 429, dan augmentasi dibatasi 1:4.

---

## 🧠 Arsitektur Model
Keduanya memakai bobot awal ImageNet, dan lapisan terakhirnya diganti menjadi 9 kelas.

### 1. ResNet50
```text
Input 224x224x3
  -> Conv 7x7 + MaxPool
  -> 4 tahap residual block (3, 4, 6, 3)
  -> Global Average Pooling
  -> Linear (9 kelas)
```
Koneksi residual (skip connection) membuat gradien tetap mengalir pada jaringan yang dalam. Parameter: **23,53 juta**.

### 2. MobileNetV2
```text
Input 224x224x3
  -> Conv 3x3
  -> 17 inverted residual block (depthwise separable)
  -> Conv 1x1
  -> Global Average Pooling
  -> Dropout -> Linear (9 kelas)
```
Konvolusi depthwise separable menghemat komputasi. Parameter: **sekitar 2,2 juta**.

### Strategi Training
| Tahap | Yang dilatih | Learning rate | Epoch maksimal |
|---|---|---|---:|
| 1 | Lapisan klasifikasi | 1e-3 | 5 |
| 2 | Seluruh jaringan (fine-tuning) | 1e-4 | 15 |

Optimizer AdamW, cosine scheduler, batch 32, early stopping (patience 5) berdasarkan F1 validasi.

---

## 🏆 Perbandingan Performa
| Model | Akurasi | Presisi | Recall | F1 Macro | Ukuran | Inferensi CPU |
|---|---:|---:|---:|---:|---:|---:|
| ResNet50 | 100% | 100% | 100% | 100% | 94,0 MB | 77,2 ms |
| MobileNetV2 | 100% | 100% | 100% | 100% | **8,9 MB** | **28,0 ms** |

### Kurva Training
#### ResNet50
![Kurva training ResNet50](reports/history_resnet50.png)

#### MobileNetV2
![Kurva training MobileNetV2](reports/history_mobilenet_v2.png)

---

## 🎯 Performa per Kelas
Kedua model menebak benar seluruh 335 gambar uji (berasal dari 67 foto asli), sehingga presisi, recall, dan F1 semua kelas bernilai 100%.

| ResNet50 | MobileNetV2 |
|---|---|
| ![Confusion matrix ResNet50](reports/cm_resnet50.png) | ![Confusion matrix MobileNetV2](reports/cm_mobilenet_v2.png) |

---

## 🔬 Analisis
**Mengapa 100%?** Angka ini terlalu optimistis dan tidak menggambarkan performa pada foto baru.
- Data uji kecil: 335 gambar itu hanya variasi dari 67 foto asli.
- Ikan yang sama yang difoto dari sudut berbeda mungkin ada di data latih dan uji.
- Semua foto berasal dari satu sumber dengan kondisi pemotretan yang mirip.
- Model bisa saja memanfaatkan petunjuk dari latar belakang.

**Perbandingan model.** Akurasi tidak membedakan keduanya, sehingga perbandingan dilihat dari efisiensi. MobileNetV2 sekitar 10 kali lebih kecil dan sekitar 2,8 kali lebih cepat pada pengukuran ini. Untuk aplikasi web dengan sumber daya terbatas, **MobileNetV2 lebih sesuai**.

| Model | Kelebihan | Kekurangan |
|---|---|---|
| ResNet50 | Kapasitas representasi lebih besar | Berat dan lebih lambat |
| MobileNetV2 | Ringan dan cepat | Kapasitas lebih kecil, mungkin kurang kuat pada data yang lebih beragam |

### Keterbatasan
- Model hanya mengenal 9 kelas dan tidak bisa menolak gambar lain.
- Belum ada data uji independen dari sumber berbeda.
- Grad-CAM menunjukkan area berpengaruh, bukan bukti bahwa model memahami bentuk ikan.

---

## ✨ Fitur Aplikasi
- Unggah gambar JPG, PNG, atau WebP
- ResNet50 dan MobileNetV2 dibandingkan berdampingan pada gambar yang sama
- Tiga prediksi teratas beserta probabilitasnya
- Heatmap Grad-CAM per kelas dengan ketebalan yang bisa diatur
- Waktu inferensi tiap model
- Tab evaluasi berisi tabel metrik, confusion matrix, dan riwayat training

---

## ⚙️ Instalasi
**Prasyarat:** Python 3.10+ (disarankan 3.12) dan Git.

```bash
git clone https://github.com/Yapil-471/UAP_Klasifikasi-Spesies-Ikan.git
cd UAP_Klasifikasi-Spesies-Ikan
python -m venv .venv
```

Aktifkan venv, lalu pasang dependensi:
```powershell
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
python -m pip install -r requirements.txt
```
Di Linux/macOS, aktifkan dengan `source .venv/bin/activate`.

File model sudah tersedia di folder `models/`.

---

## 🚀 Cara Menggunakan
```bash
python -m streamlit run streamlit_app.py
```
Buka http://localhost:8501, lalu:

1. Unggah gambar ikan
2. Lihat hasil kedua model
3. Pilih nama kelas untuk melihat Grad-CAM kelas tersebut
4. Atur ketebalan heatmap dengan slider

Versi Flask masih bisa dijalankan secara lokal dengan `python run.py`.

### Training Ulang
Buka `notebooks/training_colab.ipynb` di Google Colab (GPU T4), lalu jalankan semua sel.

---

## 🌐 Live Demo
🔗 https://uapklasifikasi-spesies-ikan.streamlit.app/

Di-deploy dengan Streamlit Community Cloud dari branch `main`, dengan file utama `streamlit_app.py`.

---

## 📁 Struktur Proyek
```text
klasifikasi-ikan/
├── app/                  # inferensi, preprocessing, Grad-CAM, dan versi Flask
├── models/               # model ONNX, bobot Grad-CAM, daftar kelas
├── notebooks/            # notebook training Colab
├── reports/              # metrik, confusion matrix, kurva training
├── training/             # persiapan data dan training
├── streamlit_app.py      # aplikasi Streamlit (live demo)
├── pyproject.toml
├── requirements.txt
├── render.yaml
├── run.py
└── README.md
```

---

## 🔮 Pengembangan Selanjutnya
1. Menguji dengan foto dari sumber lain
2. Menambah foto asli dan jenis ikan
3. Menambah penolakan untuk gambar di luar 9 kelas
4. Memisahkan data berdasarkan individu ikan, bukan hanya berdasarkan foto

---

## 📚 Referensi
1. O. Ulucan, D. Karakaya, M. Turkan, "A Large-Scale Dataset for Fish Segmentation and Classification," ASYU, 2020.
2. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR, 2016.
3. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks," CVPR, 2018.
4. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," ICCV, 2017.

---

## 👤 Penyusun
| Nama | NIM | GitHub |
|---|---|---|
| Muh. Yapil Islami | 202310370311471 | [@Yapil-471](https://github.com/Yapil-471) |
