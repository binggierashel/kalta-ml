# -*- coding: utf-8 -*-
"""
Validasi kualitas tangkapan kamera & kevalidan deteksi tanaman melon hidroponik.
Memastikan kamera tidak asal menebak objek non-tanaman (wajah/meja/dinding) atau foto buram/gelap.
"""
import cv2
import numpy as np
from PIL import Image


def cek_kualitas_gambar(img: Image.Image) -> dict:
    """
    Evaluasi ketajaman (Laplacian variance), kecerahan, dan kontras gambar kamera.
    Return dict status kualitas agar pengguna tahu jika foto terlalu buram / gelap / silau.
    """
    arr = np.array(img.convert("RGB"))
    # Resize standar agar metrik Laplacian konsisten antar resolusi kamera HP & laptop
    h, w = arr.shape[:2]
    if max(h, w) > 640:
        scale = 640.0 / max(h, w)
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)))

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    ketajaman = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    kecerahan = float(gray.mean())
    kontras = float(gray.std())

    # Estimasi proporsi warna organik (hijau/kuning-emas melon) di ruang HSV sebagai info tambahan
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    mask_hijau = cv2.inRange(hsv, np.array([22, 25, 25]), np.array([95, 255, 255]))
    persen_hijau = float((mask_hijau > 0).mean() * 100.0)

    masalah = []
    if ketajaman < 35.0:
        masalah.append("Foto terlalu buram/goyang (fokuskan kamera lalu tahan 1 detik)")
    if kecerahan < 40.0:
        masalah.append("Pencahayaan terlalu gelap (nyalakan lampu / pindah ke tempat terang)")
    elif kecerahan > 230.0:
        masalah.append("Cahaya terlalu terang/silau (hindari cahaya matahari langsung ke lensa)")
    if kontras < 15.0:
        masalah.append("Gambar terlalu polos/datar (arahkan langsung ke tanaman)")

    return {
        "kualitas_ok": len(masalah) == 0,
        "ketajaman": round(ketajaman, 1),
        "kecerahan": round(kecerahan, 1),
        "persen_hijau": round(persen_hijau, 1),
        "masalah": masalah,
    }


def evaluasi_validitas(kualitas: dict, gate: dict, top_prob: float, ambang_fase: float = 0.55) -> dict:
    """
    Gabungkan hasil cek kualitas kamera + cek objek (CLIP multi-buah & tanaman) + keyakinan fase
    menjadi keputusan validasi yang tegas:
      - 'VALID'        : objek tanaman/buah melon jelas, kualitas foto baik, keyakinan fase >= ambang
      - 'PERINGATAN'   : tanaman melon terdeteksi, tetapi foto kurang tajam/gelap atau keyakinan fase rendah
      - 'BUAH_LAIN'    : terdeteksi buah selain melon (mis. durian, semangka, apel, pisang, mangga)
      - 'TANAMAN_LAIN' : terdeteksi tanaman hias/non-melon
      - 'TIDAK_VALID'  : objek BUKAN tanaman maupun buah (mis. wajah, meja, dinding)
    """
    kategori = gate.get("kategori")
    is_tanaman = gate.get("is_tanaman", True)
    skor_tanaman = gate.get("skor_tanaman", 1.0)
    nama_obj = gate.get("nama_objek", "Objek")
    skor_objek = gate.get("skor_objek", skor_tanaman)

    if kategori == "buah_lain":
        return {
            "status": "BUAH_LAIN",
            "badge": f"🍎 TERDETEKSI BUAH LAIN: {nama_obj.upper()} ({skor_objek * 100:.0f}%)",
            "warna": "info",
            "ringkasan": (
                f"Kamera mengenali objek sebagai **{nama_obj}** (keyakinan {skor_objek * 100:.0f}%), "
                "bukan tanaman/buah melon. Proyek inti berfokus pada **melon hidroponik**, "
                "sehingga analisis fase pertumbuhan & nutrisi EC/PPM/pH melon tidak diterapkan."
            ),
            "alasan": list(kualitas["masalah"]),
        }

    if kategori == "tanaman_lain":
        return {
            "status": "TANAMAN_LAIN",
            "badge": "🪴 TERDETEKSI TANAMAN NON-MELON",
            "warna": "warning",
            "ringkasan": (
                f"Kamera mendeteksi tanaman non-melon (kesesuaian melon hanya {skor_tanaman * 100:.0f}%). "
                "Arahkan kamera ke tanaman/bibit/buah melon untuk memantau fase hidroponik, atau ke buah lain untuk identifikasi jenis buah."
            ),
            "alasan": ["Objek terdeteksi sebagai tanaman hias/non-melon."] + kualitas["masalah"],
        }

    if not is_tanaman or kategori == "bukan_tanaman":
        return {
            "status": "TIDAK_VALID",
            "badge": "❌ OBJEK BELUM VALID — BUKAN TANAMAN / BUAH",
            "warna": "error",
            "ringkasan": (
                f"Kamera tidak mendeteksi buah maupun tanaman melon secara valid "
                f"(skor kesesuaian melon hanya {skor_tanaman * 100:.0f}%). "
                "Arahkan kamera langsung ke buah apa saja atau bibit/daun/bunga/buah melon hidroponik."
            ),
            "alasan": ["Objek pada kamera terdeteksi bukan tanaman maupun buah."] + kualitas["masalah"],
        }

    alasan = list(kualitas["masalah"])
    if top_prob < ambang_fase:
        alasan.append(
            f"Keyakinan tahap perkembangan ({top_prob * 100:.0f}%) masih di bawah ambang ({ambang_fase * 100:.0f}%)."
        )

    if len(alasan) == 0:
        return {
            "status": "VALID",
            "badge": f"✅ TERDETEKSI VALID OLEH KAMERA — {nama_obj.upper()}",
            "warna": "success",
            "ringkasan": (
                f"Tanaman/buah melon terdeteksi valid oleh kamera (kesesuaian melon {skor_tanaman * 100:.0f}%, "
                f"keyakinan tahap {top_prob * 100:.0f}%, kualitas gambar baik)."
            ),
            "alasan": [],
        }

    return {
        "status": "PERINGATAN",
        "badge": "⚠️ TERDETEKSI MELON, PERLU KONFIRMASI ULANG",
        "warna": "warning",
        "ringkasan": (
            f"Tanaman melon terdeteksi ({skor_tanaman * 100:.0f}%), namun ada catatan kualitas atau keyakinan. "
            "Coba foto ulang lebih dekat & terang agar hasil valid penuh."
        ),
        "alasan": alasan,
    }
