"""
Deteksi kerusakan daun mangga secara real-time dari kamera.
Untuk memproses folder dataset gambar, gunakan deteksi_dataset.py.
"""

import argparse

import cv2

from deteksi import deteksi_kerusakan, gambar_hasil
from deteksi_dataset import ubah_ukuran

# ==========================================
# 1. MENGAKTIFKAN KAMERA
# ==========================================

parser = argparse.ArgumentParser(description="Deteksi daun mangga dari kamera.")
parser.add_argument("--kamera", default="0",
                    help="Nomor kamera (0, 1, 2, ...) atau alamat video dari HP, "
                         "mis. http://192.168.1.5:8080/video (default: 0)")
args = parser.parse_args()

# Angka -> kamera yang terpasang di komputer; selain itu -> alamat jaringan
SUMBER = int(args.kamera) if args.kamera.isdigit() else args.kamera

PESAN_KAMERA_SIBUK = (
    "Gagal membaca kamera.\n"
    "Kemungkinan kamera sedang dipakai program lain (misalnya main.py\n"
    "sebelumnya yang belum tertutup, Zoom, Google Meet, atau aplikasi Camera).\n"
    "Tutup program tersebut lalu jalankan ulang."
)


def buka_kamera():
    """Mencoba backend default, lalu DirectShow (sering lebih stabil di Windows)."""
    # DirectShow hanya untuk kamera bernomor, bukan alamat jaringan
    daftar_backend = (cv2.CAP_ANY, cv2.CAP_DSHOW) if isinstance(SUMBER, int) else (cv2.CAP_ANY,)
    for backend in daftar_backend:
        kamera = cv2.VideoCapture(SUMBER, backend)
        if kamera.isOpened():
            # Beberapa frame pertama kadang gagal saat kamera baru menyala
            for _ in range(20):
                berhasil, _ = kamera.read()
                if berhasil:
                    return kamera
        kamera.release()
    return None


kamera = buka_kamera()

if kamera is None:
    print(PESAN_KAMERA_SIBUK)
    exit()

JENDELA_UTAMA = "Deteksi Kerusakan Daun Mangga"

print("Sistem deteksi kerusakan daun mangga aktif.")
print("Tekan Q (atau tutup jendela) untuk keluar.")

gagal_berturut = 0

while True:

    berhasil, frame = kamera.read()

    if not berhasil:
        gagal_berturut += 1
        if gagal_berturut >= 30:
            print(PESAN_KAMERA_SIBUK)
            break
        continue
    gagal_berturut = 0

    # Samakan ukuran dengan evaluasi dataset (video HP biasanya jauh lebih besar)
    frame = ubah_ukuran(frame, 640)

    # Efek cermin hanya untuk webcam bawaan laptop
    if SUMBER == 0:
        frame = cv2.flip(frame, 1)

    # ======================================
    # 2. DETEKSI (lihat deteksi.py)
    # ======================================

    hasil = deteksi_kerusakan(frame)

    # ======================================
    # 3. MENAMPILKAN HASIL
    # ======================================

    cv2.imshow(JENDELA_UTAMA, gambar_hasil(frame, hasil))
    cv2.imshow("Masker Seluruh Daun", hasil["mask_daun"])
    cv2.imshow("Masker Area Kerusakan", hasil["mask_rusak"])

    tombol = cv2.waitKey(1) & 0xFF
    if tombol in (ord("q"), ord("Q")):
        break

    # Jika jendela utama ditutup dengan tombol X, program ikut berhenti
    # (sebelumnya program tetap berjalan di belakang dan mengunci kamera)
    if cv2.getWindowProperty(JENDELA_UTAMA, cv2.WND_PROP_VISIBLE) < 1:
        break

# ==========================================
# 4. MENUTUP KAMERA
# ==========================================

kamera.release()
cv2.destroyAllWindows()

print("Sistem deteksi selesai.")
