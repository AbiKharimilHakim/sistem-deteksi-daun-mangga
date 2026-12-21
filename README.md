# Sistem Deteksi Kerusakan Daun Mangga

Sistem deteksi kerusakan/penyakit pada daun mangga berbasis pengolahan citra digital (ruang warna HSV, validasi bentuk daun, dan *black-hat morphology*) menggunakan Python dan OpenCV. Mendukung deteksi **real-time dari kamera** maupun **evaluasi otomatis pada folder dataset gambar**.

## Fitur Utama

- **Segmentasi & Validasi Daun Mangga (`deteksi.py`)**: Memisahkan objek daun dari latar belakang berdasarkan rentang warna hijau HSV, lalu memvalidasi bentuk daun (rasio hijau, soliditas, proporsi panjang/lebar, dan kepenuhan kotak) untuk menolak objek bukan daun mangga.
- **Deteksi Area Kerusakan**: Mendeteksi bercak cokelat, area gelap/hitam, serta bintik gelap relatif (*black-hat morphology*) sambil mengabaikan bayangan tulang daun.
- **Deteksi Real-Time (`main.py`)**: Menampilkan overlay area kerusakan, persentase kerusakan, status daun (`DAUN SEHAT` / `DAUN SAKIT`), masker daun, dan masker area rusak secara langsung dari webcam laptop, kamera USB, atau kamera HP (IP Webcam).
- **Evaluasi Dataset (`deteksi_dataset.py`)**: Memproses seluruh subfolder dataset, mencari ambang batas optimal otomatis (atau manual), menghitung metrik evaluasi (*Accuracy, Precision, Recall, F1-score, Confusion Matrix*, serta *IoU/Dice* jika tersedia masker ground-truth), dan menghasilkan grafik distribusi.

## Struktur Proyek

```text
Sistem_Deteksi_Daun_Mangga/
├── main.py               # Program deteksi real-time dari kamera
├── deteksi.py            # Modul inti segmentasi daun & deteksi kerusakan (HSV + black-hat)
├── deteksi_dataset.py    # Program evaluasi batch pada folder dataset gambar
├── requirements.txt      # Daftar pustaka Python yang dibutuhkan
├── dataset/              # Dataset gambar daun mangga per kelas
└── hasil_dataset/        # Ringkasan evaluasi (hasil.csv, ringkasan.txt, distribusi.png)
```

## Instalasi

1. Clone repository ini:
   ```bash
   git clone https://github.com/AbiKharimilHakim/sistem-deteksi-daun-mangga.git
   cd sistem-deteksi-daun-mangga
   ```
2. Buat dan aktifkan *virtual environment*:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```

## Cara Menjalankan

### 1. Deteksi Real-Time dari Kamera
```bash
# Menggunakan webcam bawaan (kamera 0)
python main.py

# Menggunakan kamera USB tambahan
python main.py --kamera 1

# Menggunakan kamera HP (misalnya lewat aplikasi IP Webcam)
python main.py --kamera http://192.168.1.5:8080/video
```
Tekan **Q** atau tutup jendela utama untuk keluar.

### 2. Evaluasi Folder Dataset
```bash
# Evaluasi standar pada folder dataset/
python deteksi_dataset.py --dataset dataset

# Menentukan ambang batas kerusakan secara manual (contoh: 5%)
python deteksi_dataset.py --dataset dataset --ambang 5

# Evaluasi lebih cepat tanpa menyimpan gambar output
python deteksi_dataset.py --dataset dataset --tanpa-gambar

# Menggunakan folder gambar dan output kustom
python deteksi_dataset.py --dataset foto_saya --output hasil_foto_saya
```

## Ringkasan Hasil Evaluasi

Evaluasi pada **2.000 gambar** (4 kelas: `Healthy`, `Bacterial_Blight`, `Red_Rust`, `Sooty_Mould`) dengan ambang otomatis `0.5%` pada data uji (**590 gambar**):

| Metrik | Nilai |
| --- | --- |
| Akurasi | 96,27% |
| Presisi | 99,29% |
| Recall | 95,68% |
| F1-score | 97,45% |

![Distribusi Persentase Kerusakan per Kelas](hasil_dataset/distribusi.png)
