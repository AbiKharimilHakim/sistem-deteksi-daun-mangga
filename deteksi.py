"""
Modul inti deteksi kerusakan daun mangga (berbasis warna HSV).

Dipakai bersama oleh:
- main.py            -> deteksi real-time dari kamera
- deteksi_dataset.py -> deteksi & evaluasi dari folder dataset gambar
"""

import cv2
import numpy as np

# ==========================================
# PARAMETER WARNA (HSV)
# Ubah di sini agar berlaku untuk kamera dan dataset sekaligus.
# ==========================================

# Permukaan daun: hijau, kuning, dan cokelat
DAUN_BAWAH = np.array([5, 35, 25])
DAUN_ATAS = np.array([100, 255, 255])

# Bercak cokelat
COKELAT_BAWAH = np.array([5, 55, 25])
COKELAT_ATAS = np.array([25, 255, 200])

# Bagian sangat gelap / hitam
HITAM_BAWAH = np.array([0, 0, 0])
HITAM_ATAS = np.array([180, 130, 65])

# Daun sehat yang hijau tua / terkena bayangan juga gelap (V ~40–65).
# Pixel berwarna HIJAU hanya dianggap "hitam" jika kecerahannya <= nilai ini,
# agar daun hijau tua tidak terbaca sebagai bercak.
BATAS_V_HITAM_HIJAU = 45

# Inti daun: hanya warna HIJAU (kuning-hijau s/d hijau tua).
# Kulit, kayu, dan benda cokelat tidak masuk rentang ini.
HIJAU_BAWAH = np.array([25, 25, 30])
HIJAU_ATAS = np.array([95, 255, 255])

# Bercak cokelat di tepi daun tetap dihitung jika jaraknya <= nilai ini (pixel)
# dari bagian hijau daun.
JARAK_BERCAK_TEPI = 20

# Luas minimum (pixel) agar sebuah objek dianggap daun
LUAS_MIN_DAUN = 3000

# ==========================================
# VALIDASI BENTUK DAUN MANGGA
# Objek yang tidak memenuhi syarat ini ditolak ("BUKAN DAUN MANGGA").
# Nilai dikalibrasi dari 2000 foto daun mangga di folder dataset.
# ==========================================
MIN_RASIO_HIJAU = 0.40     # minimal porsi pixel hijau di dalam daun
MIN_SOLIDITAS = 0.65       # luas / luas convex hull (tepi rata & utuh)
MIN_RASIO_PANJANG = 1.5    # panjang / lebar (daun mangga memanjang)
MAKS_RASIO_PANJANG = 7.0   # (proporsi hanya diperiksa jika daun utuh di dalam
                           #  gambar, tidak terpotong tepi / bukan close-up)
MAKS_KEPENUHAN_KOTAK = 0.85  # daun berujung runcing; benda persegi ~1.0
                             # (juga hanya diperiksa jika daun utuh)

# Deteksi bintik/bercak GELAP RELATIF (black-hat morphology).
# Sebuah pixel dianggap bercak jika lebih gelap dari daun di sekitarnya
# sebesar >= AMBANG_BLACKHAT (skala kecerahan 0–255).
# - UKURAN_BLACKHAT : ukuran bercak terbesar yang bisa ditangkap (pixel)
# - AMBANG_BLACKHAT : makin kecil makin sensitif (tapi tekstur daun ikut terdeteksi)
# Daun dianggap SAKIT jika persentase kerusakan >= nilai ini (%).
# 0.5% adalah ambang terbaik hasil evaluasi dataset 2000 foto.
AMBANG_SAKIT = 0.5

# Nilai di bawah dipilih dari uji coba pada dataset (100 foto per kelas).
UKURAN_BLACKHAT = 11
AMBANG_BLACKHAT = 40

# Bintik berbentuk garis panjang (>= PANJANG_MIN_GARIS px, panjang/lebar >=
# RASIO_GARIS) dianggap bayangan tulang daun dan diabaikan.
PANJANG_MIN_GARIS = 12
RASIO_GARIS = 4.0


def deteksi_bintik_gelap(kecerahan, mask_daun):
    """
    Black-hat = closing(gambar) - gambar.
    Closing "menutup" bintik gelap yang lebih kecil dari kernel, sehingga
    selisihnya hanya tinggi di bintik/bercak kecil yang lebih gelap dari
    sekitarnya. Cocok untuk bintik karat & jamur jelaga yang berukuran kecil.
    """
    # Pixel di luar daun diisi kecerahan rata-rata daun agar tepi daun
    # (yang berbatasan dengan latar terang) tidak terbaca sebagai bercak.
    rata2 = int(cv2.mean(kecerahan, mask=mask_daun)[0])
    v = kecerahan.copy()
    v[mask_daun == 0] = rata2

    v = cv2.GaussianBlur(v, (3, 3), 0)  # meredam noise sensor/JPEG
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (UKURAN_BLACKHAT, UKURAN_BLACKHAT)
    )
    blackhat = cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, kernel)

    _, mask = cv2.threshold(blackhat, AMBANG_BLACKHAT, 255, cv2.THRESH_BINARY)

    # Abaikan pita tipis di tepi daun (sering berupa bayangan)
    tepi = cv2.erode(mask_daun, np.ones((5, 5), np.uint8))
    mask = cv2.bitwise_and(mask, tepi)

    # Abaikan garis panjang tipis: bayangan tulang daun, bukan bintik penyakit
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, n):
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        panjang = max(w, h)
        if panjang < PANJANG_MIN_GARIS:
            continue
        komponen = (label == i).astype(np.uint8)
        kontur, _ = cv2.findContours(komponen, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (_, _), (rw, rh), _ = cv2.minAreaRect(kontur[0])
        pendek, panjang = sorted((rw, rh))
        if panjang / max(pendek, 1) >= RASIO_GARIS:
            mask[label == i] = 0
    return mask


def _kontur_terbesar(mask):
    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kontur:
        return None
    return max(kontur, key=cv2.contourArea)


def _isi_kontur(kontur, bentuk):
    mask = np.zeros(bentuk, dtype=np.uint8)
    cv2.drawContours(mask, [kontur], -1, 255, thickness=cv2.FILLED)
    return mask


def segmentasi_daun(hsv):
    """
    Mencari daun dimulai dari bagian HIJAU (bukan semua warna hijau–cokelat),
    sehingga kulit, kayu, atau benda cokelat lain tidak dianggap daun.
    Bercak cokelat/gelap tetap ikut dihitung jika menempel atau berada
    di dalam daun hijau tersebut.

    Mengembalikan (kontur_daun, mask_daun, mask_hijau) atau (None, None, None).
    """
    bentuk = hsv.shape[:2]
    kernel = np.ones((7, 7), np.uint8)

    # a. Inti daun: pixel hijau
    mask_hijau = cv2.inRange(hsv, HIJAU_BAWAH, HIJAU_ATAS)
    hijau_bersih = cv2.morphologyEx(mask_hijau, cv2.MORPH_CLOSE, kernel)
    hijau_bersih = cv2.morphologyEx(hijau_bersih, cv2.MORPH_OPEN, kernel)

    inti = _kontur_terbesar(hijau_bersih)
    if inti is None or cv2.contourArea(inti) <= LUAS_MIN_DAUN:
        return None, None, None
    mask_inti = _isi_kontur(inti, bentuk)  # lubang (bercak di dalam) ikut terisi

    # b. Tambahkan bercak cokelat/gelap di tepi daun, maksimal JARAK_BERCAK_TEPI px
    ukuran = 2 * JARAK_BERCAK_TEPI + 1
    sekitar = cv2.dilate(
        mask_inti, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ukuran, ukuran))
    )
    mask_lebar = cv2.inRange(hsv, DAUN_BAWAH, DAUN_ATAS)
    tambahan = cv2.bitwise_and(sekitar, mask_lebar)
    tambahan = cv2.bitwise_and(tambahan, cv2.bitwise_not(mask_inti))
    # Buang bagian tipis memanjang (tangkai daun, jari tangan yang memegang)
    tambahan = cv2.morphologyEx(
        tambahan, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    )
    mask = cv2.bitwise_or(mask_inti, tambahan)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    daun = _kontur_terbesar(mask)
    if daun is None:
        return None, None, None
    return daun, _isi_kontur(daun, bentuk), mask_hijau


def ciri_daun(kontur, mask_daun, mask_hijau):
    """Menghitung ciri bentuk & warna untuk memastikan objek adalah daun mangga."""
    luas = cv2.contourArea(kontur)
    luas_hull = cv2.contourArea(cv2.convexHull(kontur))
    (_, _), (w, h), _ = cv2.minAreaRect(kontur)
    pendek, panjang = sorted((w, h))

    luas_mask = max(cv2.countNonZero(mask_daun), 1)

    # Apakah daun terpotong tepi gambar (foto close-up)?
    tinggi, lebar = mask_daun.shape[:2]
    x, y, bw, bh = cv2.boundingRect(kontur)
    terpotong = x <= 2 or y <= 2 or x + bw >= lebar - 2 or y + bh >= tinggi - 2

    return {
        "terpotong": terpotong,
        # panjang / lebar: daun mangga memanjang (lanset)
        "rasio_panjang": panjang / pendek if pendek > 0 else 0.0,
        # luas / luas convex hull: daun utuh bertepi rata -> mendekati 1
        "soliditas": luas / luas_hull if luas_hull > 0 else 0.0,
        # luas / luas kotak pembatas (miring): daun berujung runcing ~0.6–0.8,
        # benda persegi (buku, kotak, kertas) mendekati 1
        "kepenuhan_kotak": luas / (w * h) if w * h > 0 else 0.0,
        # porsi pixel hijau di dalam daun
        "rasio_hijau": cv2.countNonZero(cv2.bitwise_and(mask_hijau, mask_daun)) / luas_mask,
    }


def periksa_daun_mangga(ciri):
    """Mengembalikan alasan penolakan (str), atau None jika lolos."""
    if ciri["rasio_hijau"] < MIN_RASIO_HIJAU:
        return "BUKAN DAUN MANGGA (warna)"
    if ciri["soliditas"] < MIN_SOLIDITAS:
        return "BUKAN DAUN MANGGA (bentuk tidak rapi)"
    if not ciri["terpotong"] and not (
        MIN_RASIO_PANJANG <= ciri["rasio_panjang"] <= MAKS_RASIO_PANJANG
    ):
        return "BUKAN DAUN MANGGA (proporsi)"
    if not ciri["terpotong"] and ciri["kepenuhan_kotak"] > MAKS_KEPENUHAN_KOTAK:
        return "BUKAN DAUN MANGGA (bentuk persegi)"
    return None


def deteksi_kerusakan(frame):
    """
    Mendeteksi daun dan area kerusakannya pada satu gambar BGR.

    Mengembalikan dict:
        terdeteksi  : bool, apakah daun ditemukan
        kontur      : kontur daun terbesar (atau None)
        mask_daun   : masker seluruh permukaan daun
        mask_rusak  : masker area rusak (di dalam daun)
        luas_daun   : jumlah pixel daun   (integral diskrit area daun)
        luas_rusak  : jumlah pixel rusak  (integral diskrit area rusak)
        persentase  : luas_rusak / luas_daun * 100
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kosong = np.zeros(frame.shape[:2], dtype=np.uint8)

    hasil = {
        "terdeteksi": False,
        "alasan": "DAUN BELUM TERDETEKSI",
        "ciri": None,
        "kontur": None,
        "mask_daun": kosong,
        "mask_rusak": kosong.copy(),
        "luas_daun": 0,
        "luas_rusak": 0,
        "persentase": 0.0,
    }

    # 1. Segmentasi daun (bagian hijau + bercak yang menempel)
    daun, mask_daun, mask_hijau = segmentasi_daun(hsv)
    if daun is None:
        return hasil

    # 2. Validasi: apakah objek ini daun mangga?
    ciri = ciri_daun(daun, mask_daun, mask_hijau)
    hasil["ciri"] = ciri
    alasan = periksa_daun_mangga(ciri)
    if alasan:
        hasil["alasan"] = alasan
        hasil["kontur"] = daun  # tetap disimpan untuk ditampilkan (garis abu-abu)
        return hasil

    luas_daun = cv2.countNonZero(mask_daun)

    # 4. Mendeteksi warna kerusakan (batas warna tetap)
    mask_cokelat = cv2.inRange(hsv, COKELAT_BAWAH, COKELAT_ATAS)
    mask_hitam = cv2.inRange(hsv, HITAM_BAWAH, HITAM_ATAS)
    # Buang pixel hijau tua (bukan bercak): hue hijau DAN tidak terlalu gelap
    hijau_tua = cv2.inRange(
        hsv,
        np.array([HIJAU_BAWAH[0], 0, BATAS_V_HITAM_HIJAU + 1]),
        np.array([HIJAU_ATAS[0], 255, 255]),
    )
    mask_hitam = cv2.bitwise_and(mask_hitam, cv2.bitwise_not(hijau_tua))
    mask_warna = cv2.bitwise_or(mask_cokelat, mask_hitam)

    # Bercak cokelat/hitam besar: buang noise kecil
    mask_warna = cv2.bitwise_and(mask_warna, mask_daun)
    mask_warna = cv2.morphologyEx(
        mask_warna, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )

    # 5. Mendeteksi bintik kecil yang lebih gelap dari daun di sekitarnya
    mask_bintik = deteksi_bintik_gelap(hsv[:, :, 2], mask_daun)

    mask_rusak = cv2.bitwise_or(mask_warna, mask_bintik)
    mask_rusak = cv2.bitwise_and(mask_rusak, mask_daun)

    luas_rusak = cv2.countNonZero(mask_rusak)
    persentase = (luas_rusak / luas_daun) * 100 if luas_daun > 0 else 0.0

    hasil.update(
        terdeteksi=True,
        kontur=daun,
        mask_daun=mask_daun,
        mask_rusak=mask_rusak,
        luas_daun=luas_daun,
        luas_rusak=luas_rusak,
        persentase=persentase,
    )
    return hasil


def gambar_hasil(frame, hasil, teks_tambahan=None):
    """Menggambar batas daun, area rusak (merah), dan informasi teks."""
    gambar = frame.copy()

    if not hasil["terdeteksi"]:
        if hasil.get("kontur") is not None:
            cv2.drawContours(gambar, [hasil["kontur"]], -1, (160, 160, 160), 2)
        cv2.putText(gambar, hasil.get("alasan", "DAUN BELUM TERDETEKSI"), (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        cv2.putText(gambar, "TIDAK TERDETEKSI", (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return gambar

    cv2.drawContours(gambar, [hasil["kontur"]], -1, (0, 255, 0), 2)

    overlay = np.zeros_like(frame)
    overlay[:] = (0, 0, 255)
    area_merah = cv2.bitwise_and(overlay, overlay, mask=hasil["mask_rusak"])
    gambar = cv2.addWeighted(gambar, 1, area_merah, 0.6, 0)

    if hasil["luas_rusak"] > 0:
        status_rusak = "KERUSAKAN TERDETEKSI"
    else:
        status_rusak = "BELUM ADA BERCAK TERDETEKSI"

    if hasil["persentase"] >= AMBANG_SAKIT:
        status = ("STATUS: DAUN SAKIT", 0.75, (0, 0, 255))
    else:
        status = ("STATUS: DAUN SEHAT", 0.75, (0, 255, 0))

    baris = [
        status,
        ("DAUN TERDETEKSI", 0.65, (0, 255, 0)),
        (status_rusak, 0.55, (0, 0, 255)),
        (f"Luas daun: {hasil['luas_daun']} pixel", 0.55, (255, 255, 0)),
        (f"Luas rusak: {hasil['luas_rusak']} pixel", 0.55, (0, 0, 255)),
        (f"Kerusakan: {hasil['persentase']:.2f}%", 0.65, (0, 255, 255)),
    ]
    for teks in teks_tambahan or []:
        baris.append((teks, 0.55, (255, 255, 255)))

    for i, (teks, skala, warna) in enumerate(baris):
        cv2.putText(gambar, teks, (15, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, skala, warna, 2)

    return gambar
