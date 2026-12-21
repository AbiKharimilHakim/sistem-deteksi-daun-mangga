"""
Deteksi & evaluasi kerusakan daun mangga menggunakan DATASET gambar.

Struktur folder dataset yang diharapkan (nama subfolder = label kelas):

    dataset/
        Healthy/            <- daun sehat (nama folder mengandung "healthy" atau "sehat")
            001.jpg
            ...
        Anthracnose/        <- folder lain dianggap daun SAKIT
            ...
        Powdery Mildew/
            ...

Struktur ini sama dengan dataset publik "MangoLeafBD" (Kaggle).

Opsional, masker ground-truth untuk evaluasi per-pixel:

    mask_gt/
        001.png             <- nama file sama dengan gambar, putih = area rusak

Cara pakai:
    python deteksi_dataset.py --dataset dataset
    python deteksi_dataset.py --dataset dataset --ambang 5
    python deteksi_dataset.py --dataset dataset --mask-gt mask_gt

Hasil disimpan di folder "hasil_dataset/":
    hasil.csv            -> hasil per gambar
    ringkasan.txt        -> akurasi, confusion matrix, statistik per kelas
    distribusi.png       -> grafik persentase kerusakan per kelas
    gambar/...           -> gambar hasil deteksi (asli | overlay | masker)
"""

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

from deteksi import AMBANG_SAKIT, deteksi_kerusakan, gambar_hasil

EKSTENSI_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
KATA_SEHAT = ("healthy", "sehat", "normal")


# ==========================================
# UTILITAS
# ==========================================

def baca_gambar(path):
    """Membaca gambar (aman untuk path Windows yang mengandung spasi/unicode)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def simpan_gambar(path, gambar):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(path.suffix or ".jpg", gambar)
    if ok:
        buffer.tofile(str(path))


def ubah_ukuran(gambar, sisi_maks):
    """Menyamakan skala gambar agar LUAS_MIN_DAUN & kernel tetap relevan."""
    tinggi, lebar = gambar.shape[:2]
    skala = sisi_maks / max(tinggi, lebar)
    if skala >= 1:
        return gambar
    return cv2.resize(gambar, (int(lebar * skala), int(tinggi * skala)),
                      interpolation=cv2.INTER_AREA)


def label_biner(nama_kelas):
    """Mengubah nama folder menjadi label 'Sehat' / 'Sakit' (None jika tidak ada)."""
    if nama_kelas is None:
        return None
    if any(kata in nama_kelas.lower() for kata in KATA_SEHAT):
        return "Sehat"
    return "Sakit"


def cari_gambar(folder):
    return sorted(
        p for p in Path(folder).rglob("*")
        if p.is_file() and p.suffix.lower() in EKSTENSI_GAMBAR
    )


# ==========================================
# EVALUASI
# ==========================================

def hitung_metrik(data, ambang):
    """Klasifikasi: persentase >= ambang -> Sakit. Positif = Sakit."""
    tp = fp = tn = fn = 0
    for baris in data:
        prediksi_sakit = baris["persentase"] >= ambang
        aktual_sakit = baris["label"] == "Sakit"
        if prediksi_sakit and aktual_sakit:
            tp += 1
        elif prediksi_sakit and not aktual_sakit:
            fp += 1
        elif not prediksi_sakit and aktual_sakit:
            fn += 1
        else:
            tn += 1

    total = tp + fp + tn + fn
    akurasi = (tp + tn) / total if total else 0
    presisi = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * presisi * recall / (presisi + recall) if (presisi + recall) else 0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "akurasi": akurasi,
            "presisi": presisi, "recall": recall, "f1": f1}


def cari_ambang_terbaik(data):
    """Mencoba ambang 0–100% (langkah 0.5) dan memilih F1 tertinggi."""
    terbaik_ambang, terbaik_f1 = 5.0, -1
    for ambang in np.arange(0, 100.5, 0.5):
        f1 = hitung_metrik(data, ambang)["f1"]
        if f1 > terbaik_f1:
            terbaik_ambang, terbaik_f1 = float(ambang), f1
    return terbaik_ambang


def bagi_latih_uji(data, rasio_uji, seed=42):
    """Membagi data per label (stratified) menjadi data latih & uji."""
    latih, uji = [], []
    acak = random.Random(seed)
    for label in ("Sehat", "Sakit"):
        kelompok = [d for d in data if d["label"] == label]
        acak.shuffle(kelompok)
        n_uji = int(round(len(kelompok) * rasio_uji))
        uji += kelompok[:n_uji]
        latih += kelompok[n_uji:]
    return latih, uji


def iou_dice(mask_pred, mask_gt):
    pred = mask_pred > 0
    gt = mask_gt > 0
    irisan = np.logical_and(pred, gt).sum()
    gabungan = np.logical_or(pred, gt).sum()
    total = pred.sum() + gt.sum()
    iou = irisan / gabungan if gabungan else 1.0
    dice = 2 * irisan / total if total else 1.0
    return float(iou), float(dice)


def teks_metrik(judul, m):
    return [
        judul,
        f"  Akurasi : {m['akurasi'] * 100:.2f}%",
        f"  Presisi : {m['presisi'] * 100:.2f}%",
        f"  Recall  : {m['recall'] * 100:.2f}%",
        f"  F1-score: {m['f1'] * 100:.2f}%",
        "  Confusion matrix (baris = aktual, kolom = prediksi):",
        "                 Pred Sehat  Pred Sakit",
        f"    Aktual Sehat {m['tn']:>10}  {m['fp']:>10}",
        f"    Aktual Sakit {m['fn']:>10}  {m['tp']:>10}",
    ]


def buat_grafik(data, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    kelas = sorted({d["kelas"] for d in data})
    nilai = [[d["persentase"] for d in data if d["kelas"] == k] for k in kelas]

    fig, ax = plt.subplots(figsize=(max(6, len(kelas) * 1.3), 5))
    ax.boxplot(nilai, showfliers=True)
    ax.set_xticks(range(1, len(kelas) + 1), kelas, rotation=30, ha="right")
    ax.set_ylabel("Persentase kerusakan (%)")
    ax.set_title("Distribusi persentase kerusakan per kelas")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


# ==========================================
# PROGRAM UTAMA
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Deteksi kerusakan daun mangga dari folder dataset."
    )
    parser.add_argument("--dataset", default="dataset",
                        help="Folder dataset gambar (default: dataset)")
    parser.add_argument("--output", default="hasil_dataset",
                        help="Folder hasil (default: hasil_dataset)")
    parser.add_argument("--ambang", type=float, default=None,
                        help="Ambang %% kerusakan untuk dianggap SAKIT. "
                             "Jika tidak diisi, dicari otomatis dari data latih.")
    parser.add_argument("--rasio-uji", type=float, default=0.3,
                        help="Porsi data uji saat mencari ambang otomatis (default: 0.3)")
    parser.add_argument("--mask-gt", default=None,
                        help="Folder masker ground-truth area rusak (opsional)")
    parser.add_argument("--ukuran", type=int, default=640,
                        help="Sisi terpanjang gambar setelah diperkecil (default: 640)")
    parser.add_argument("--tanpa-gambar", action="store_true",
                        help="Tidak menyimpan gambar hasil (lebih cepat)")
    args = parser.parse_args()

    folder_dataset = Path(args.dataset)
    folder_output = Path(args.output)

    if not folder_dataset.is_dir():
        print(f"Folder dataset '{folder_dataset}' tidak ditemukan.")
        print("Buat folder tersebut dan isi dengan subfolder per kelas, misalnya:")
        print("  dataset/Healthy/*.jpg  dan  dataset/Anthracnose/*.jpg")
        return

    daftar_gambar = cari_gambar(folder_dataset)
    if not daftar_gambar:
        print(f"Tidak ada gambar di '{folder_dataset}'.")
        return

    # Masker ground-truth (dicocokkan berdasarkan nama file tanpa ekstensi)
    mask_gt = {}
    if args.mask_gt:
        mask_gt = {p.stem: p for p in cari_gambar(args.mask_gt)}
        print(f"Masker ground-truth ditemukan: {len(mask_gt)}")

    folder_output.mkdir(parents=True, exist_ok=True)
    print(f"Memproses {len(daftar_gambar)} gambar dari '{folder_dataset}' ...")

    data = []
    for i, path in enumerate(daftar_gambar, 1):
        relatif = path.relative_to(folder_dataset)
        kelas = relatif.parts[0] if len(relatif.parts) > 1 else None

        gambar = baca_gambar(path)
        if gambar is None:
            print(f"  [lewati] gagal membaca {relatif}")
            continue

        gambar = ubah_ukuran(gambar, args.ukuran)
        hasil = deteksi_kerusakan(gambar)

        baris = {
            "file": str(relatif),
            "kelas": kelas or "-",
            "label": label_biner(kelas),
            "terdeteksi": hasil["terdeteksi"],
            "luas_daun": hasil["luas_daun"],
            "luas_rusak": hasil["luas_rusak"],
            "persentase": round(hasil["persentase"], 4),
            "iou": None,
            "dice": None,
        }

        if path.stem in mask_gt:
            gt = cv2.imdecode(np.fromfile(str(mask_gt[path.stem]), np.uint8),
                              cv2.IMREAD_GRAYSCALE)
            if gt is not None:
                gt = cv2.resize(gt, (gambar.shape[1], gambar.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
                baris["iou"], baris["dice"] = iou_dice(hasil["mask_rusak"], gt)

        data.append(baris)

        if not args.tanpa_gambar:
            overlay = gambar_hasil(gambar, hasil, teks_tambahan=[f"Kelas: {kelas or '-'}"])
            mask_bgr = cv2.cvtColor(hasil["mask_rusak"], cv2.COLOR_GRAY2BGR)
            gabungan = np.hstack([gambar, overlay, mask_bgr])
            simpan_gambar(folder_output / "gambar" / relatif.with_suffix(".jpg"), gabungan)

        if i % 50 == 0 or i == len(daftar_gambar):
            print(f"  {i}/{len(daftar_gambar)} selesai")

    if not data:
        print("Tidak ada gambar yang berhasil diproses.")
        return

    # ======================================
    # EVALUASI KLASIFIKASI SEHAT vs SAKIT
    # ======================================

    ringkasan = ["HASIL DETEKSI KERUSAKAN DAUN MANGGA (DATASET)", "=" * 48, ""]
    tidak_terdeteksi = [d for d in data if not d["terdeteksi"]]
    terdeteksi = [d for d in data if d["terdeteksi"]]

    ringkasan += [
        f"Total gambar diproses : {len(data)}",
        f"Daun terdeteksi       : {len(terdeteksi)}",
        f"Daun TIDAK terdeteksi : {len(tidak_terdeteksi)}"
        " (tidak dihitung dalam evaluasi)",
        "",
        "Statistik persentase kerusakan per kelas:",
        f"  {'Kelas':<22}{'Jumlah':>7}{'Rata2 %':>10}{'Min %':>9}{'Maks %':>9}",
    ]
    for kelas in sorted({d["kelas"] for d in terdeteksi}):
        nilai = [d["persentase"] for d in terdeteksi if d["kelas"] == kelas]
        ringkasan.append(
            f"  {kelas[:21]:<22}{len(nilai):>7}{np.mean(nilai):>10.2f}"
            f"{np.min(nilai):>9.2f}{np.max(nilai):>9.2f}"
        )
    ringkasan.append("")

    berlabel = [d for d in terdeteksi if d["label"] is not None]
    ada_dua_label = {d["label"] for d in berlabel} == {"Sehat", "Sakit"}

    ambang = args.ambang
    if berlabel and ada_dua_label:
        if ambang is None:
            latih, uji = bagi_latih_uji(berlabel, args.rasio_uji)
            if not uji or not latih:
                latih = uji = berlabel
            ambang = cari_ambang_terbaik(latih)
            ringkasan.append(
                f"Ambang dicari otomatis dari data latih ({len(latih)} gambar): "
                f"{ambang:.1f}%"
            )
            ringkasan.append(f"(kerusakan >= {ambang:.1f}% -> diprediksi SAKIT)")
            ringkasan.append("")
            ringkasan += teks_metrik(f"Evaluasi DATA UJI ({len(uji)} gambar):",
                                     hitung_metrik(uji, ambang))
        else:
            ringkasan.append(f"Ambang ditentukan manual: {ambang:.1f}%")
            ringkasan.append("")
            ringkasan += teks_metrik(f"Evaluasi SELURUH DATA ({len(berlabel)} gambar):",
                                     hitung_metrik(berlabel, ambang))
        ringkasan.append("")
    else:
        if ambang is None:
            ambang = AMBANG_SAKIT
        ringkasan.append(
            "Evaluasi akurasi dilewati: butuh subfolder daun SEHAT "
            "(mis. 'Healthy') DAN daun SAKIT."
        )
        ringkasan.append(f"Ambang yang dipakai untuk kolom prediksi: {ambang:.1f}%")
        ringkasan.append("")

    # Evaluasi per-pixel (jika ada masker ground-truth)
    dengan_gt = [d for d in data if d["iou"] is not None]
    if dengan_gt:
        ringkasan += [
            f"Evaluasi segmentasi area rusak ({len(dengan_gt)} gambar ber-masker):",
            f"  Rata-rata IoU : {np.mean([d['iou'] for d in dengan_gt]) * 100:.2f}%",
            f"  Rata-rata Dice: {np.mean([d['dice'] for d in dengan_gt]) * 100:.2f}%",
            "",
        ]

    # ======================================
    # MENYIMPAN HASIL
    # ======================================

    for d in data:
        if not d["terdeteksi"]:
            d["prediksi"] = "Tidak terdeteksi"
        else:
            d["prediksi"] = "Sakit" if d["persentase"] >= ambang else "Sehat"
        d["benar"] = (d["prediksi"] == d["label"]) if d["label"] and d["terdeteksi"] else ""

    kolom = ["file", "kelas", "label", "terdeteksi", "luas_daun", "luas_rusak",
             "persentase", "prediksi", "benar", "iou", "dice"]
    with open(folder_output / "hasil.csv", "w", newline="", encoding="utf-8-sig") as f:
        penulis = csv.DictWriter(f, fieldnames=kolom, extrasaction="ignore")
        penulis.writeheader()
        penulis.writerows(data)

    if terdeteksi and buat_grafik(terdeteksi, folder_output / "distribusi.png"):
        ringkasan.append(f"Grafik distribusi : {folder_output / 'distribusi.png'}")
    ringkasan.append(f"Hasil per gambar  : {folder_output / 'hasil.csv'}")
    if not args.tanpa_gambar:
        ringkasan.append(f"Gambar hasil      : {folder_output / 'gambar'}")

    teks = "\n".join(ringkasan)
    (folder_output / "ringkasan.txt").write_text(teks, encoding="utf-8")
    print()
    print(teks)


if __name__ == "__main__":
    main()
