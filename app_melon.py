# -*- coding: utf-8 -*-
"""
Aplikasi Cek Melon Hidroponik (Streamlit)
Jalankan:  streamlit run app_melon.py --server.port 8502
"""
import io
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from config import BASE_DIR, DATASET_DIR, IMG_EXT, MODEL_DIR, load_image, model_path
from info_melon import BUAH, CLASSES, FASE, JENIS_BUAH, LEVEL_WARNA, PENYAKIT, TASKS, nama_kelas, nama_objek
from validasi_kamera import cek_kualitas_gambar, evaluasi_validitas

DATA_DIR = BASE_DIR / "data"
RIWAYAT_CSV = DATA_DIR / "riwayat.csv"
PERKEMBANGAN_CSV = DATA_DIR / "perkembangan.csv"
FOTO_DIR = DATA_DIR / "foto_riwayat"

st.set_page_config(page_title="Cek Melon Hidroponik", page_icon="🍈", layout="wide")
st.markdown("""
<style>
    .stMetric {background-color:#F4FAF0; padding:12px; border-radius:10px; border:1px solid #DDEFD3;}
    .kartu {background:#FFFFFF; border:1px solid #E5E7EB; padding:16px; border-radius:12px; margin-bottom:10px;}
    .kartu-hijau {background:linear-gradient(135deg,#F1F8E9 0%,#DCEDC8 100%); padding:14px;
                  border-radius:12px; border-left:6px solid #689F38; margin-bottom:12px;}
    .step-box {padding:10px 8px; border-radius:10px; text-align:center; font-size:13px; border:1px solid #E0E0E0;}
    .step-active {background:#DCEDC8; border:2px solid #558B2F; font-weight:700; color:#1B5E20;}
    .step-done {background:#F1F8E9; border:1px solid #AED581; color:#33691E;}
    .step-wait {background:#F8F9FA; color:#757575;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# UTILITAS MODEL (Model Kebun Sendiri + AI Siap Pakai CLIP Zero-Shot)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model kebun...")
def _load_custom_predictor(path_str: str, mtime: float):
    from melon_model import MelonPredictor
    return MelonPredictor(path_str)


@st.cache_resource(show_spinner="Menyiapkan AI Siap Pakai (CLIP)...")
def _load_zeroshot_predictor():
    from zeroshot_model import ZeroShotMelonPredictor
    return ZeroShotMelonPredictor()


def cek_objek_tanaman(img: Image.Image, ambang_objek: float = 0.40) -> dict:
    """Identifikasi objek kamera: tanaman/buah melon, buah lain (durian, apel, dll.), atau bukan tanaman."""
    try:
        zs = _load_zeroshot_predictor()
        return zs.validasi_tanaman(img, ambang_objek=ambang_objek)
    except Exception:
        return {
            "is_tanaman": True,
            "is_melon": True,
            "kategori": "melon",
            "objek_terdeteksi": "melon",
            "nama_objek": "🍈 Melon",
            "skor_objek": 1.0,
            "skor_tanaman": 1.0,
            "skor_melon": 1.0,
            "skor_buah_lain": 0.0,
            "skor_tanaman_lain": 0.0,
            "skor_bukan": 0.0,
            "top_buah": [("melon", 1.0)],
            "top_prediksi": [("melon", 1.0)],
        }


def predict_kondisi_buah_umum(img: Image.Image, fruit_key: str, mode_ai: str):
    """Prediksi kondisi bagus/busuk untuk buah melon maupun buah lain."""
    if fruit_key in ("melon", "tanaman_melon"):
        return predict_task("buah", img, mode_ai)
    try:
        zs = _load_zeroshot_predictor()
        return zs.predict_kondisi_buah(img, fruit_key), "⚡ AI Siap Pakai (CLIP Zero-Shot)"
    except Exception as e:
        return None, f"Gagal menganalisis kondisi buah: {e}"


def predict_task(task: str, img: Image.Image, mode_ai: str):
    """
    Kembalikan (preds, sumber_label) atau (None, pesan_error).
    mode_ai: 'auto' | 'zeroshot' | 'custom'
    """
    p = model_path(task)
    if mode_ai in ("auto", "custom") and p.exists():
        try:
            pred = _load_custom_predictor(str(p), p.stat().st_mtime)
            return pred.predict(img), "✅ Model Kebun Sendiri"
        except Exception as e:
            return None, f"Gagal memuat model kebun '{task}': {e}"

    if mode_ai == "custom":
        return None, (f"Model kebun untuk '{TASKS[task]}' belum dilatih. "
                      f"Jalankan `python train.py --task {task}` atau ubah Mode AI ke **Otomatis**.")

    try:
        zs = _load_zeroshot_predictor()
        return zs.predict(task, img), "⚡ AI Siap Pakai (CLIP Zero-Shot)"
    except Exception as e:
        return None, (f"Gagal memuat AI Siap Pakai (CLIP): {e}. "
                      "Pastikan internet aktif untuk unduhan pertama, atau latih model kebun sendiri.")


def load_riwayat() -> pd.DataFrame:
    cols = ["Waktu", "ID_Tanaman", "HST", "Jenis_Cek", "Hasil", "Keyakinan_%",
            "Status", "Model", "Catatan", "Foto"]
    if RIWAYAT_CSV.exists():
        df = pd.read_csv(RIWAYAT_CSV)
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        return df[cols]
    return pd.DataFrame(columns=cols)


def simpan_riwayat(rows):
    if not DATA_DIR.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.concat([load_riwayat(), pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(RIWAYAT_CSV, index=False)


def load_perkembangan() -> pd.DataFrame:
    cols = ["Waktu", "ID_Tanaman", "HST", "Tahap_Ke", "Fase_Key", "Fase_Nama",
            "Progres_%", "Validasi", "Skor_Objek_%", "Keyakinan_%", "EC_Anjuran", "pH_Anjuran", "Catatan", "Foto"]
    if PERKEMBANGAN_CSV.exists():
        df = pd.read_csv(PERKEMBANGAN_CSV)
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        return df[cols]
    return pd.DataFrame(columns=cols)


def simpan_perkembangan(row: dict):
    if not DATA_DIR.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.concat([load_perkembangan(), pd.DataFrame([row])], ignore_index=True)
    df.to_csv(PERKEMBANGAN_CSV, index=False)


def simpan_foto(img, folder: Path, prefix: str) -> Path:
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
    img = img.copy()
    img.thumbnail((1024, 1024))
    path = folder / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    img.save(path, "JPEG", quality=90)
    return path


def hitung_dataset():
    rows = []
    for task, kelas in CLASSES.items():
        for key in kelas:
            d = DATASET_DIR / task / key
            n = sum(1 for f in d.rglob("*") if f.suffix.lower() in IMG_EXT) if d.exists() else 0
            rows.append({"Model": TASKS[task], "Folder": f"dataset/{task}/{key}",
                         "Kelas": nama_kelas(task, key), "Jumlah Foto": n})
    return pd.DataFrame(rows)


def ambil_gambar(key: str, multi_upload: bool = False):
    """Input gambar dari kamera atau upload. Return list of (nama, PIL.Image)."""
    tab_cam, tab_up = st.tabs(["📷 Kamera", "📁 Upload Foto"])
    images = []
    with tab_cam:
        st.caption("Izinkan akses kamera di browser. Di HP, jika kamera tidak muncul, gunakan tab **Upload Foto** "
                   "lalu pilih *Kamera*.")
        cam = st.camera_input("Ambil foto tanaman/buah", key=f"cam_{key}")
        if cam is not None:
            images.append(("kamera", load_image(cam)))
    with tab_up:
        ups = st.file_uploader("Pilih foto (JPG/PNG)", type=["jpg", "jpeg", "png", "webp", "bmp"],
                               accept_multiple_files=multi_upload, key=f"up_{key}")
        if ups:
            for u in (ups if isinstance(ups, list) else [ups]):
                try:
                    images.append((u.name, load_image(io.BytesIO(u.getvalue()))))
                except Exception:
                    st.warning(f"File '{u.name}' bukan gambar yang valid.")
    return images


def tampil_probabilitas(task, preds, top=3):
    for key, p in preds[:top]:
        st.progress(float(p), text=f"{nama_kelas(task, key)} — {p * 100:.1f}%")


def tampil_identifikasi_buah(gate: dict, top: int = 5):
    """Tampilkan daftar probabilitas jenis buah yang dikenali kamera."""
    top_buah = gate.get("top_buah", [])
    if not top_buah:
        return
    for key, p in top_buah[:top]:
        st.progress(float(min(max(p, 0.0), 1.0)), text=f"{nama_objek(key)} — {p * 100:.1f}%")


def tampil_timeline_fase(aktif_key: str):
    """Tampilkan visualisasi 5 tahap perkembangan melon dari pembibitan hingga siap panen."""
    urutan_aktif = FASE.get(aktif_key, {}).get("urutan", 1)
    persen = FASE.get(aktif_key, {}).get("persen", 0)
    st.progress(persen / 100.0, text=f"Progres Siklus Pertumbuhan: Tahap {urutan_aktif} dari 5 ({persen}%)")
    cols = st.columns(5)
    for col, (k, info) in zip(cols, FASE.items()):
        u = info["urutan"]
        cls = "step-active" if u == urutan_aktif else ("step-done" if u < urutan_aktif else "step-wait")
        tanda = "📍 " if u == urutan_aktif else ("✔ " if u < urutan_aktif else "")
        col.markdown(
            f"<div class='step-box {cls}'>"
            f"<div style='font-size:22px'>{info['emoji']}</div>"
            f"<div>{tanda}Tahap {u}</div>"
            f"<div style='font-size:11px'>{info['nama'].split('(')[0].strip()}</div>"
            f"<div style='font-size:10px;opacity:0.8'>{info['hst'][0]}–{info['hst'][1]} HST</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


def kartu_buah(key):
    info = BUAH.get(key)
    if info is None:
        st.info(f"Kelas '{key}' belum ada di info_melon.py")
        return
    pesan = f"### {info['emoji']} {info['nama']}"
    getattr(st, LEVEL_WARNA.get(info["level"], "info"))(pesan)
    if key != "buah_bagus":
        st.markdown(f"**Kemungkinan penyebab:** {info['penyebab']}")
    st.markdown(f"**Ciri visual:** {info['gejala']}")
    st.markdown("**Tindakan / penanganan:**\n" + "\n".join(f"- {t}" for t in info["penanganan"]))


def kartu_fase(key, hst=None):
    info = FASE.get(key)
    if info is None:
        st.info(f"Kelas '{key}' belum ada di info_melon.py")
        return
    st.markdown(f"#### {info['emoji']} Tahap {info.get('urutan', '-')}: {info['nama']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Perkiraan Umur", f"{info['hst'][0]}–{info['hst'][1]} HST")
    c2.metric("EC Nutrisi", info["ec"])
    c3.metric("PPM AB Mix", info.get("ppm", "-"))
    c4.metric("pH Nutrisi", info["ph"])
    st.markdown(f"**Ciri visual fase ini:** {info['ciri']}")
    if info.get("indikator_lanjut"):
        st.info(f"➡️ **Tanda siap menuju {info.get('tahap_berikutnya', 'tahap berikutnya')}:** {info['indikator_lanjut']}")
    st.markdown("**Checklist perawatan pada fase ini:**\n" + "\n".join(f"- {t}" for t in info["tindakan"]))
    if hst is not None and hst > 0:
        lo, hi = info["hst"]
        if hst < lo - 7 or hst > hi + 7:
            st.warning(f"Umur HST yang diisi ({hst} hari) berada di luar kisaran umum fase ini ({lo}–{hi} HST). "
                       "Periksa apakah pertumbuhan tanaman melambat/terlalu cepat, atau ambil foto ulang.")


def kartu_penyakit(key):
    info = PENYAKIT.get(key)
    if info is None:
        st.info(f"Kelas '{key}' belum ada di info_melon.py")
        return
    pesan = f"### {info['emoji']} {info['nama']}"
    getattr(st, LEVEL_WARNA.get(info["level"], "info"))(pesan)
    if key != "sehat":
        st.markdown(f"**Penyebab:** {info['penyebab']}")
    st.markdown(f"**Gejala khas:** {info['gejala']}")
    st.markdown("**Penanganan:**\n" + "\n".join(f"- {t}" for t in info["penanganan"]))


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div style='text-align:center;font-size:64px;line-height:1'>🍈</div>"
                "<h3 style='text-align:center;margin:0;color:#33691E'>Cek Melon Hidroponik</h3>",
                unsafe_allow_html=True)
    st.markdown("---")
    menu = st.radio(
        "Menu",
        [
            "🌱 Kamera Perkembangan Melon",
            "📷 Cek Buah & Penyakit",
            "📒 Riwayat Pemeriksaan",
            "🗂️ Kumpulkan Data Foto",
            "📈 Performa Model",
            "📚 Panduan Fase & Penyakit",
        ],
    )
    st.markdown("---")
    mode_map = {
        "Otomatis (Kebun → AI Siap Pakai)": "auto",
        "AI Siap Pakai (CLIP Zero-Shot)": "zeroshot",
        "Hanya Model Kebun Sendiri": "custom",
    }
    mode_label = st.selectbox(
        "Mode AI",
        list(mode_map.keys()),
        help="Otomatis: memakai Model Kebun jika sudah dilatih; jika belum, memakai AI Siap Pakai (CLIP).",
    )
    mode_ai = mode_map[mode_label]
    ambang = st.slider("Ambang keyakinan valid (%)", 35, 95, 50, 5,
                       help="Batas minimum agar deteksi dinyatakan VALID oleh kamera.")
    st.markdown("**Status model:**")
    for t, label in TASKS.items():
        if model_path(t).exists():
            st.write(f"✅ {label} *(Model Kebun)*")
        elif mode_ai != "custom":
            st.write(f"⚡ {label} *(AI Siap Pakai)*")
        else:
            st.write(f"❌ {label} *(Belum dilatih)*")

st.caption("⚠️ Hasil model adalah alat bantu pemantauan kebun hidroponik. Validasi kamera mengecek keberadaan tanaman, "
           "ketajaman, pencahayaan, dan keyakinan tahap perkembangan.")

# ---------------------------------------------------------------------------
# MENU 1 (UTAMA): KAMERA PERKEMBANGAN MELON (PEMBIBITAN -> PANEN + MULTI-BUAH)
# ---------------------------------------------------------------------------
if menu == "🌱 Kamera Perkembangan Melon":
    st.title("🌱 Kamera Perkembangan Hidroponik Melon (Mulai Pembibitan)")
    st.markdown(
        "<div class='kartu-hijau'>"
        "Arahkan kamera ke tanaman melon hidroponik Anda — mulai dari <b>Tahap 1 Pembibitan/Semai</b> hingga "
        "<b>Tahap 5 Siap Panen</b>. Kamera juga mampu mengenali <b>berbagai jenis buah lain</b> (durian, semangka, "
        "mangga, apel, pisang, dll.): jika yang tertangkap bukan melon, sistem akan menampilkan identitas buah tersebut "
        "tanpa salah melabelinya sebagai melon."
        "</div>",
        unsafe_allow_html=True,
    )

    c_id, c_hst, c_cat = st.columns([1.2, 0.8, 1.5])
    id_tanaman = c_id.text_input("ID Tanaman / Netpot / Bedengan", value="GH1-A01",
                                 help="Gunakan ID yang sama dari pembibitan sampai panen agar grafiknya tersambung.")
    hst_input = c_hst.number_input("Umur Tanaman (HST, opsional)", 0, 120, 0,
                                   help="Isi 0 jika belum tahu umur hari setelah tanam.")
    catatan_p = c_cat.text_input("Catatan Kebun (opsional)", placeholder="mis. tray rockwool, EC aktual 1.1")

    def _proses_dan_tampilkan_perkembangan(img: Image.Image, sumber_foto: str, simpan_auto: bool = True):
        kualitas = cek_kualitas_gambar(img)
        gate = cek_objek_tanaman(img, ambang_objek=0.40)

        is_melon_obj = gate.get("kategori") == "melon"
        preds = None
        sumber_ai = "⚡ AI Siap Pakai (CLIP Zero-Shot)"
        top_key, top_p = None, gate.get("skor_objek", 0.0)

        if is_melon_obj:
            preds, sumber_ai = predict_task("fase", img, mode_ai)
            if preds is None:
                st.error(sumber_ai)
                return
            top_key, top_p = preds[0]

        val = evaluasi_validitas(kualitas, gate, top_p, ambang_fase=ambang / 100.0)

        st.markdown("---")
        # Banner status validasi tegas
        getattr(st, val["warna"])(f"### {val['badge']}\n{val['ringkasan']}")

        # Metrik validasi kamera
        m1, m2, m3, m4 = st.columns(4)
        if val["status"] == "BUAH_LAIN":
            m1.metric("Objek Terdeteksi", gate.get("nama_objek", "Buah Lain"))
            m2.metric("Keyakinan Buah", f"{gate.get('skor_objek', 0.0) * 100:.0f}%")
            m3.metric("Kesesuaian Melon", f"{gate.get('skor_melon', 0.0) * 100:.0f}%")
        elif val["status"] in ("VALID", "PERINGATAN"):
            m1.metric("Status Kamera", val["status"])
            m2.metric("Kesesuaian Melon", f"{gate['skor_tanaman'] * 100:.0f}%")
            m3.metric("Keyakinan Tahap", f"{top_p * 100:.0f}%")
        else:
            m1.metric("Status Kamera", val["status"])
            m2.metric("Kesesuaian Melon", f"{gate['skor_tanaman'] * 100:.0f}%")
            m3.metric("Kesesuaian Buah Lain", f"{gate.get('skor_buah_lain', 0.0) * 100:.0f}%")
        m4.metric("Ketajaman / Cahaya", f"{kualitas['ketajaman']:.0f} / {kualitas['kecerahan']:.0f}",
                  "Baik" if kualitas["kualitas_ok"] else "Perlu perbaikan")

        col_img, col_det = st.columns([0.85, 1.45])
        with col_img:
            st.image(img, caption=f"Tangkapan kamera ({sumber_foto})", width="stretch")
            if val["alasan"]:
                st.markdown("**Catatan validasi kamera:**")
                for a in val["alasan"]:
                    st.write(f"- {a}")

        with col_det:
            if val["status"] == "BUAH_LAIN":
                st.caption(f"Mesin AI: **{sumber_ai}**")
                st.subheader(f"🔍 Identifikasi Jenis Buah: {gate.get('nama_objek', '')}")
                tampil_identifikasi_buah(gate, top=5)

                buah_preds, _ = predict_kondisi_buah_umum(img, gate.get("objek_terdeteksi", "buah"), mode_ai)
                if buah_preds:
                    b_key, b_p = buah_preds[0]
                    st.markdown("---")
                    st.subheader("🧪 Kondisi Buah Terdeteksi")
                    tampil_probabilitas("buah", buah_preds, top=2)
                    kartu_buah(b_key)

                st.info(
                    "ℹ️ **Catatan Proyek Inti:** Aplikasi ini berfokus pada pemantauan **Tanaman Melon Hidroponik** "
                    "(Tahap 1 Pembibitan – Tahap 5 Siap Panen). Karena objek terdeteksi sebagai "
                    f"**{gate.get('nama_objek', 'buah lain')}**, panduan fase tumbuh & nutrisi EC/PPM/pH melon tidak diterapkan."
                )
                return

            if val["status"] in ("TIDAK_VALID", "TANAMAN_LAIN"):
                if gate.get("top_prediksi"):
                    st.markdown("#### 🔍 Prediksi Objek Terdekat:")
                    for ok, op in gate["top_prediksi"][:3]:
                        st.progress(float(min(max(op, 0.0), 1.0)), text=f"{nama_objek(ok)} — {op * 100:.1f}%")
                st.markdown("#### 📌 Cara agar terdeteksi valid oleh kamera:")
                st.markdown(
                    "- Arahkan kamera **langsung ke bibit/tanaman/buah melon** atau **buah lain** yang ingin dikenali (bukan wajah, meja, atau tembok).\n"
                    "- Untuk **Tahap 1 Pembibitan Melon**, dekatkan kamera 15–30 cm ke tray semai/rockwool agar kotiledon & daun kecil terlihat jelas.\n"
                    "- Untuk **Tahap 2–5 Melon**, ambil bagian batang/daun/bunga/buah dari jarak 40–120 cm dengan cahaya terang merata."
                )
                return

            # Jika VALID atau PERINGATAN (Melon) -> tampilkan timeline + keterangan perkembangan lengkap
            st.caption(f"Mesin AI: **{sumber_ai}** | Objek: **{gate.get('nama_objek', '🍈 Melon')}**")
            tampil_timeline_fase(top_key)
            st.markdown("<br>", unsafe_allow_html=True)
            kartu_fase(top_key, hst_input)

            with st.expander("📊 Lihat detail probabilitas seluruh tahap perkembangan"):
                tampil_probabilitas("fase", preds, top=5)

            # Simpan ke riwayat perkembangan (otomatis jika VALID, tombol konfirmasi jika PERINGATAN)
            info_f = FASE[top_key]
            foto_rel = str(simpan_foto(img, FOTO_DIR, "perkembangan").relative_to(BASE_DIR))
            rec = {
                "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "ID_Tanaman": id_tanaman or "Tanpa-ID",
                "HST": hst_input or "",
                "Tahap_Ke": info_f["urutan"],
                "Fase_Key": top_key,
                "Fase_Nama": f"{info_f['emoji']} {info_f['nama']}",
                "Progres_%": info_f["persen"],
                "Validasi": val["status"],
                "Skor_Objek_%": round(gate["skor_tanaman"] * 100, 1),
                "Keyakinan_%": round(top_p * 100, 1),
                "EC_Anjuran": info_f["ec"],
                "pH_Anjuran": info_f["ph"],
                "Catatan": catatan_p,
                "Foto": foto_rel,
            }
            sig = hash((sumber_foto, img.size, img.tobytes()[:2048], top_key, id_tanaman))
            if val["status"] == "VALID" and simpan_auto and st.session_state.get("last_perk_sig") != sig:
                simpan_perkembangan(rec)
                st.session_state.last_perk_sig = sig
                st.toast(f"Perkembangan VALID tersimpan untuk {rec['ID_Tanaman']} ✅")
            elif val["status"] == "PERINGATAN":
                if st.button("💾 Tetap Simpan ke Log Perkembangan (Konfirmasi Manual)", key=f"save_warn_{sig}"):
                    simpan_perkembangan(rec)
                    st.success(f"Tersimpan ke log perkembangan {rec['ID_Tanaman']}.")

    tab_cam, tab_up, tab_live = st.tabs([
        "📷 Kamera Browser (Laptop / HP)",
        "📁 Upload Foto Tanaman / Buah",
        "🎥 Scan Webcam Langsung (Lokal)",
    ])

    with tab_live:
        st.info("ℹ️ Fitur scan webcam langsung menggunakan OpenCV (`cv2.VideoCapture`) sehingga hanya berfungsi saat aplikasi dijalankan di komputer lokal. Untuk akses web publik (HP/laptop), gunakan tab **📷 Kamera Browser** atau **📁 Upload Foto**.")
        st.caption(
            "Arahkan bibit/tanaman melon (atau buah apa saja) ke webcam laptop. Sistem memindai tiap ±0,8 detik dan **otomatis mengunci hasil** "
            "begitu tanaman melon terdeteksi **VALID** (2× berturut-turut), atau menampilkan identitas buah lain jika bukan melon."
        )
        lc1, lc2 = st.columns(2)
        durasi_scan = lc1.slider("Batas waktu pemindaian webcam (detik)", 6, 30, 15, 1)
        cam_idx = lc2.number_input("Indeks kamera (0 = webcam utama)", 0, 3, 0)

        if st.button("▶️ Mulai Scan Kamera Langsung", type="primary"):
            cap = cv2.VideoCapture(int(cam_idx), cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(int(cam_idx))
            if not cap.isOpened():
                st.error("Webcam tidak ditemukan atau sedang dipakai aplikasi lain (mis. tab aplikasi jantung / Zoom). "
                         "Gunakan tab **📷 Kamera Browser** atau **📁 Upload Foto**.")
            else:
                ph_cam = st.empty()
                ph_status = st.empty()
                ph_prog = st.progress(0.0, text="Membuka kamera & memindai objek...")
                t0 = time.perf_counter()
                last_eval = -1.0
                valid_streak = 0
                locked_img = None
                last_frame_img = None

                try:
                    while True:
                        elapsed = time.perf_counter() - t0
                        if elapsed >= durasi_scan:
                            break
                        ret, frame = cap.read()
                        if not ret:
                            break
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(frame_rgb)
                        last_frame_img = pil_img

                        # Evaluasi AI tiap 0.8 detik agar live preview tetap mulus
                        if elapsed - last_eval >= 0.8:
                            last_eval = elapsed
                            kual = cek_kualitas_gambar(pil_img)
                            gate = cek_objek_tanaman(pil_img, ambang_objek=0.40)

                            if gate.get("kategori") == "buah_lain":
                                valid_streak = 0
                                banner_col = (2, 119, 189)
                                obj_lbl = gate.get("objek_terdeteksi", "buah").replace("_", " ").upper()
                                banner_txt = f"BUAH LAIN: {obj_lbl} ({gate.get('skor_objek', 0)*100:.0f}%)"
                                ph_status.info(
                                    f"🍎 Terdeteksi buah lain: **{gate.get('nama_objek')}** "
                                    f"({gate.get('skor_objek', 0)*100:.0f}%), bukan tanaman melon."
                                )
                            elif gate.get("kategori") == "melon":
                                preds, _ = predict_task("fase", pil_img, mode_ai)
                                if preds:
                                    tk, tp = preds[0]
                                    val = evaluasi_validitas(kual, gate, tp, ambang_fase=ambang / 100.0)
                                    if val["status"] == "VALID":
                                        valid_streak += 1
                                        banner_col = (46, 125, 50)
                                        banner_txt = f"VALID MELON ({valid_streak}/2): {FASE[tk]['nama']} ({tp*100:.0f}%)"
                                        ph_status.success(f"✅ Terdeteksi VALID ({valid_streak}/2): **{nama_kelas('fase', tk)}** ({tp*100:.0f}%)")
                                    else:
                                        valid_streak = 0
                                        banner_col = (245, 124, 0)
                                        banner_txt = f"MELON KURANG YAKIN: {FASE[tk]['nama']} ({tp*100:.0f}%)"
                                        ph_status.warning(f"⚠️ Tanaman melon terlihat, tapi foto kurang tajam/yakin ({tp*100:.0f}%). Dekatkan & tahan kamera.")
                                else:
                                    banner_col = (198, 40, 40)
                                    banner_txt = "GAGAL PREDIKSI"
                            else:
                                valid_streak = 0
                                banner_col = (198, 40, 40)
                                banner_txt = f"BUKAN MELON / BUAH ({gate['skor_tanaman']*100:.0f}%)"
                                ph_status.error("❌ Belum mendeteksi tanaman melon atau buah. Arahkan kamera ke objek.")

                            cv2.rectangle(frame_rgb, (0, 0), (frame_rgb.shape[1], 44), banner_col, -1)
                            cv2.putText(frame_rgb, banner_txt, (12, 30),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                        ph_cam.image(frame_rgb, caption=f"Pemindaian langsung... {elapsed:.1f}s / {durasi_scan}s", width=520)
                        ph_prog.progress(min(elapsed / durasi_scan, 1.0),
                                         text=f"Memindai objek kamera... {elapsed:.1f}s / {durasi_scan}s")

                        if valid_streak >= 2:
                            locked_img = pil_img
                            ph_prog.progress(1.0, text="✅ Tanaman melon terdeteksi VALID! Mengunci hasil...")
                            break
                finally:
                    cap.release()

                final_img = locked_img if locked_img is not None else last_frame_img
                if final_img is not None:
                    st.session_state["last_live_img"] = final_img
                    st.session_state["last_live_locked"] = locked_img is not None

        if "last_live_img" in st.session_state:
            label_src = "Webcam Auto-Validasi" if st.session_state.get("last_live_locked") else "Webcam (frame terakhir)"
            _proses_dan_tampilkan_perkembangan(st.session_state["last_live_img"], label_src)

    with tab_cam:
        st.caption("Klik tombol kamera untuk memotret tanaman melon atau buah apa saja. Sistem otomatis mengenali objek.")
        cam_p = st.camera_input("Potret tanaman melon / buah", key="cam_perkembangan")
        if cam_p is not None:
            _proses_dan_tampilkan_perkembangan(load_image(cam_p), "Kamera Browser")

    with tab_up:
        up_p = st.file_uploader("Upload foto tanaman melon atau buah apa saja (JPG/PNG)",
                                type=["jpg", "jpeg", "png", "webp", "bmp"], key="up_perkembangan")
        if up_p is not None:
            _proses_dan_tampilkan_perkembangan(load_image(io.BytesIO(up_p.getvalue())), up_p.name)

    # --- LOG & GRAFIK PERKEMBANGAN DARI PEMBIBITAN -> PANEN ---
    st.markdown("---")
    st.subheader("📈 Log & Grafik Perkembangan Tanaman (Pembibitan → Panen)")
    df_perk = load_perkembangan()
    if df_perk.empty:
        st.info("Belum ada catatan perkembangan yang tersimpan. Potret bibit/tanaman melon hingga status **✅ VALID** untuk mulai mencatat.")
    else:
        daftar_id = ["Semua Tanaman"] + sorted(df_perk["ID_Tanaman"].dropna().astype(str).unique().tolist())
        pilih_id = st.selectbox("Filter per ID Tanaman:", daftar_id)
        view_p = df_perk if pilih_id == "Semua Tanaman" else df_perk[df_perk["ID_Tanaman"].astype(str) == pilih_id]

        if len(view_p) >= 1:
            g1, g2 = st.columns([1.2, 1.0])
            with g1:
                st.write("**Grafik Progres Pertumbuhan (% menuju panen):**")
                chart_df = view_p[["Waktu", "Progres_%"]].copy()
                chart_df = chart_df.set_index("Waktu")
                st.line_chart(chart_df, color="#558B2F")
            with g2:
                terbaru = view_p.iloc[-1]
                st.metric("Tahap Terakhir Terdeteksi", str(terbaru["Fase_Nama"]))
                st.metric("Progres Menuju Panen", f"{terbaru['Progres_%']}%")
                st.metric("Total Catatan Valid", int((view_p["Validasi"] == "VALID").sum()))

        st.dataframe(view_p.iloc[::-1], hide_index=True, width="stretch")
        st.download_button(
            "📥 Download Log Perkembangan (CSV)",
            view_p.to_csv(index=False).encode("utf-8"),
            f"perkembangan_melon_{datetime.now():%Y%m%d}.csv",
            "text/csv",
        )

# ---------------------------------------------------------------------------
# MENU 2: CEK BUAH (SEMUA BUAH) & PENYAKIT DAUN MELON
# ---------------------------------------------------------------------------
elif menu == "📷 Cek Buah & Penyakit":
    st.title("📷 Cek Kondisi Buah (Semua Buah) & Penyakit Daun Melon")

    pilihan = {
        "buah": "🍈 Kondisi Buah (Bagus / Busuk — Semua Buah)",
        "penyakit": "🩺 Penyakit Daun Melon (foto close-up daun)",
        "fase": "🌱 Fase Pertumbuhan Melon (foto seluruh tanaman)",
    }
    opsi = list(pilihan.values()) + ["🔍 Cek Semua (Buah + Daun + Fase)"]
    jenis = st.radio("Apa yang ingin dicek?", opsi, horizontal=True)
    tasks = (["buah", "penyakit", "fase"] if jenis.startswith("🔍")
             else [t for t, v in pilihan.items() if v == jenis])

    with st.expander("📝 Data tanaman (opsional)", expanded=False):
        c1, c2, c3 = st.columns(3)
        id_tanaman = c1.text_input("ID tanaman / bedengan", placeholder="mis. GH1-B3-12")
        hst = c2.number_input("Umur (HST, hari setelah tanam)", 0, 150, 0,
                              help="Dipakai untuk mengecek kecocokan fase. Isi 0 bila tidak tahu.")
        catatan = c3.text_input("Catatan", placeholder="mis. EC 2.1, pH 6.0")
        simpan_foto_cek = st.checkbox("Simpan foto ke riwayat", value=True)
        aktifkan_validasi = st.checkbox("Aktifkan identifikasi jenis buah & filter objek", value=True)

    images = ambil_gambar("cek", multi_upload=True)

    if images:
        rows = []
        for nama_file, img in images:
            st.markdown("---")
            kualitas = cek_kualitas_gambar(img)
            gate = (
                cek_objek_tanaman(img, ambang_objek=0.40)
                if aktifkan_validasi
                else {
                    "is_tanaman": True,
                    "kategori": "melon",
                    "objek_terdeteksi": "melon",
                    "nama_objek": "🍈 Melon",
                    "skor_objek": 1.0,
                    "skor_tanaman": 1.0,
                    "top_buah": [("melon", 1.0)],
                }
            )

            col_img, col_res = st.columns([0.9, 1.4])
            with col_img:
                st.image(img, caption=nama_file)
            foto_path = ""
            if simpan_foto_cek:
                foto_path = str(simpan_foto(img, FOTO_DIR, "cek").relative_to(BASE_DIR))
            with col_res:
                kategori = gate.get("kategori", "melon")

                if kategori == "buah_lain":
                    nama_buah = gate.get("nama_objek", "Buah Lain")
                    skor_buah = gate.get("skor_objek", 0.0)
                    st.info(
                        f"### 🍎 Terdeteksi: {nama_buah} ({skor_buah * 100:.0f}%)\n"
                        f"Objek dikenali sebagai **{nama_buah}** (bukan melon). "
                        "Pemeriksaan kondisi buah tetap dijalankan untuk buah ini."
                    )
                    with st.expander("📊 Lihat detail identifikasi jenis buah"):
                        tampil_identifikasi_buah(gate, top=5)

                    if "buah" in tasks:
                        preds, sumber = predict_kondisi_buah_umum(img, gate.get("objek_terdeteksi", "buah"), mode_ai)
                        if preds is None:
                            st.error(sumber)
                        else:
                            top_key, top_p = preds[0]
                            st.subheader(f"Hasil Kondisi {nama_buah}")
                            tampil_probabilitas("buah", preds)
                            kartu_buah(top_key)
                            status = BUAH.get(top_key, {}).get("level", "-")
                            rows.append({
                                "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "ID_Tanaman": id_tanaman,
                                "HST": hst or "",
                                "Jenis_Cek": TASKS["buah"],
                                "Hasil": f"{nama_buah} — {nama_kelas('buah', top_key)}",
                                "Keyakinan_%": round(top_p * 100, 1),
                                "Status": status if kualitas["kualitas_ok"] else f"{status} (peringatan)",
                                "Model": sumber,
                                "Catatan": catatan,
                                "Foto": foto_path,
                            })

                    if any(t in tasks for t in ("penyakit", "fase")):
                        st.warning(
                            "ℹ️ Analisis **Penyakit Daun** dan **Fase Pertumbuhan** dikhususkan untuk "
                            "**Tanaman Melon Hidroponik**, sehingga dilewati karena objek yang terdeteksi bukan melon."
                        )
                    continue

                if not gate["is_tanaman"] or kategori in ("bukan_tanaman", "tanaman_lain"):
                    st.error(
                        f"### ❌ OBJEK BELUM VALID — BUKAN TANAMAN MELON / BUAH\n"
                        f"Deteksi terdekat: **{gate.get('nama_objek', 'Tidak dikenal')}** "
                        f"(kesesuaian melon hanya **{gate['skor_tanaman'] * 100:.0f}%**). "
                        "Arahkan kamera langsung ke buah apa saja atau tanaman/daun melon."
                    )
                    continue

                st.caption(f"Objek terdeteksi: **{gate.get('nama_objek', '🍈 Melon')}** ({gate.get('skor_objek', gate['skor_tanaman'])*100:.0f}%)")
                for task in tasks:
                    preds, sumber = predict_task(task, img, mode_ai)
                    if preds is None:
                        st.error(sumber)
                        continue
                    top_key, top_p = preds[0]
                    st.subheader(f"Hasil {TASKS[task]}")
                    val = evaluasi_validitas(kualitas, gate, top_p, ambang_fase=ambang / 100.0)
                    if val["status"] == "VALID":
                        st.success(f"✅ **Terdeteksi Valid** — kesesuaian melon {gate['skor_tanaman']*100:.0f}% | mesin: {sumber}")
                    else:
                        st.warning(f"⚠️ **{val['badge']}** ({top_p * 100:.0f}%). " + " ".join(val["alasan"]))
                    tampil_probabilitas(task, preds)
                    if task == "buah":
                        kartu_buah(top_key)
                        status = BUAH.get(top_key, {}).get("level", "-")
                    elif task == "penyakit":
                        kartu_penyakit(top_key)
                        status = PENYAKIT.get(top_key, {}).get("level", "-")
                    else:
                        kartu_fase(top_key, hst)
                        status = "-"
                    rows.append({
                        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "ID_Tanaman": id_tanaman,
                        "HST": hst or "", "Jenis_Cek": TASKS[task], "Hasil": nama_kelas(task, top_key),
                        "Keyakinan_%": round(top_p * 100, 1),
                        "Status": status if val["status"] == "VALID" else f"{status} ({val['status'].lower()})",
                        "Model": sumber, "Catatan": catatan, "Foto": foto_path,
                    })
        sig = hash(tuple((n, img.size, img.tobytes()[:2048]) for n, img in images) + (tuple(tasks), mode_ai))
        if rows and st.session_state.get("last_sig") != sig:
            simpan_riwayat(rows)
            st.session_state.last_sig = sig
            st.toast("Hasil tersimpan ke Riwayat Pemeriksaan ✅")

# ---------------------------------------------------------------------------
# MENU 3: RIWAYAT
# ---------------------------------------------------------------------------
elif menu == "📒 Riwayat Pemeriksaan":
    st.title("📒 Riwayat Pemeriksaan")
    df = load_riwayat()
    if df.empty:
        st.info("Belum ada riwayat. Lakukan pengecekan di menu 📷 Cek Buah & Penyakit.")
        st.stop()

    df_b = df[df["Jenis_Cek"] == TASKS["buah"]]
    df_p = df[df["Jenis_Cek"] == TASKS["penyakit"]]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total pemeriksaan", len(df))
    k2.metric("Buah busuk / rusak", int(df_b["Hasil"].astype(str).str.contains("Busuk").sum()))
    k3.metric("Daun terindikasi sakit", int((~df_p["Hasil"].astype(str).str.contains("Sehat")).sum()))
    k4.metric("Tanaman unik", df["ID_Tanaman"].replace("", pd.NA).dropna().nunique())

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Kondisi buah")
        if not df_b.empty:
            st.bar_chart(df_b["Hasil"].value_counts(), color="#E53935")
    with c2:
        st.subheader("Penyakit daun")
        if not df_p.empty:
            st.bar_chart(df_p["Hasil"].value_counts(), color="#689F38")
    with c3:
        st.subheader("Fase pertumbuhan")
        df_f = df[df["Jenis_Cek"] == TASKS["fase"]]
        if not df_f.empty:
            st.bar_chart(df_f["Hasil"].value_counts(), color="#F9A825")

    st.subheader("Tabel riwayat")
    f1, f2 = st.columns(2)
    jenis_f = f1.multiselect("Jenis cek", df["Jenis_Cek"].unique().tolist(), default=df["Jenis_Cek"].unique().tolist())
    cari = f2.text_input("🔍 Cari ID tanaman / hasil")
    view = df[df["Jenis_Cek"].isin(jenis_f)]
    if cari:
        view = view[view["ID_Tanaman"].astype(str).str.contains(cari, case=False)
                    | view["Hasil"].astype(str).str.contains(cari, case=False)]
    st.dataframe(view.iloc[::-1], hide_index=True)
    st.download_button("📥 Download riwayat (CSV)", view.to_csv(index=False).encode("utf-8"),
                       f"riwayat_melon_{datetime.now():%Y%m%d}.csv", "text/csv")
    with st.expander("🗑️ Hapus semua riwayat"):
        if st.button("Ya, hapus semua riwayat", type="primary"):
            RIWAYAT_CSV.unlink(missing_ok=True)
            st.rerun()

# ---------------------------------------------------------------------------
# MENU 4: KUMPULKAN DATA
# ---------------------------------------------------------------------------
elif menu == "🗂️ Kumpulkan Data Foto":
    st.title("🗂️ Kumpulkan Data Foto untuk Training")
    st.markdown("<div class='kartu-hijau'>Menu ini untuk <b>menabung foto kebun Anda</b> agar nanti bisa melatih "
                "Model Kebun Sendiri yang jauh lebih akurat. "
                "Target: <b>minimal 100 foto per kelas</b> dengan variasi sudut, jarak, dan waktu (pagi/siang/sore)."
                "</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    task = c1.selectbox("Jenis data", list(TASKS), format_func=lambda t: TASKS[t])
    kelas = c2.selectbox("Label / kelas", list(CLASSES[task]), format_func=lambda k: nama_kelas(task, k))
    st.caption("Tips: pembibitan → foto bibit di tray/rockwool. Penyakit → close-up 1 daun. Buah → foto 1 buah jelas.")

    images = ambil_gambar(f"kumpul_{task}_{kelas}", multi_upload=True)
    if images:
        st.image([img for _, img in images], width=160)
        if st.button(f"💾 Simpan {len(images)} foto ke dataset/{task}/{kelas}", type="primary"):
            for _, img in images:
                simpan_foto(img, DATASET_DIR / task / kelas, kelas)
            st.success(f"{len(images)} foto tersimpan.")

    st.subheader("Jumlah foto dataset saat ini")
    dfc = hitung_dataset()
    st.dataframe(dfc, hide_index=True)
    st.markdown("Setelah foto cukup, latih model dengan klik 2× `latih_model.bat` atau lewat terminal:")
    st.code(f"python train.py --task {task}", language="bash")

# ---------------------------------------------------------------------------
# MENU 5: PERFORMA MODEL
# ---------------------------------------------------------------------------
elif menu == "📈 Performa Model":
    st.title("📈 Performa Model Kebun Sendiri")
    st.caption("Menampilkan evaluasi model CNN yang dilatih dari folder dataset Anda (bukan mode AI Siap Pakai).")
    for task, label in TASKS.items():
        st.markdown(f"## {label}")
        lap = MODEL_DIR / f"laporan_{task}.json"
        if not lap.exists():
            st.info(f"Model kebun belum dilatih (saat ini memakai AI Siap Pakai). "
                    f"Untuk melatih model kebun sendiri, jalankan: `python train.py --task {task}`")
            continue
        m = json.loads(lap.read_text(encoding="utf-8"))
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Akurasi uji", f"{m['test_accuracy'] * 100:.1f}%")
        k2.metric("F1 macro uji", f"{m['test_f1_macro']:.3f}")
        k3.metric("Jumlah foto", sum(m["jumlah_per_kelas"].values()))
        k4.metric("Arsitektur", m["arch"])
        st.caption(f"Dilatih: {m['tanggal_training']} | split latih/val/uji: {m['split']} | "
                   f"epoch terbaik: {m['best_epoch']} | pretrained ImageNet: {m['pretrained']}")
        c1, c2 = st.columns([1, 1])
        with c1:
            rep = m["classification_report"]
            tbl = pd.DataFrame([{"Kelas": nama_kelas(task, c), "Precision": rep[c]["precision"],
                                 "Recall": rep[c]["recall"], "F1": rep[c]["f1-score"],
                                 "Jumlah uji": int(rep[c]["support"])} for c in m["classes"]])
            st.dataframe(tbl.round(3), hide_index=True)
            hist = pd.DataFrame(m["history"]).set_index("epoch")
            st.line_chart(hist[["train_acc", "val_acc"]])
        with c2:
            cm_png = MODEL_DIR / f"confusion_matrix_{task}.png"
            if cm_png.exists():
                st.image(str(cm_png))
        if m["split"]["uji"] < 30:
            st.warning("Data uji masih sedikit; angka di atas belum bisa dijadikan pegangan. Tambah foto.")

# ---------------------------------------------------------------------------
# MENU 6: PANDUAN
# ---------------------------------------------------------------------------
elif menu == "📚 Panduan Fase & Penyakit":
    st.title("📚 Panduan Melon Hidroponik")
    tab_f, tab_b, tab_p, tab_foto = st.tabs(["🌱 Fase Pertumbuhan", "🍈 Kualitas Buah", "🩺 Penyakit Daun", "📸 Cara Memotret"])
    with tab_f:
        st.dataframe(pd.DataFrame([{"Tahap": v["urutan"], "Fase": f"{v['emoji']} {v['nama']}",
                                    "HST": f"{v['hst'][0]}–{v['hst'][1]}", "EC": v["ec"], "PPM": v.get("ppm", "-"),
                                    "pH": v["ph"], "Ciri": v["ciri"]}
                                   for v in FASE.values()]), hide_index=True)
        st.caption("Nilai EC/PPM/pH adalah acuan umum; ikuti rekomendasi varietas benih Anda.")
        for k in FASE:
            with st.expander(f"{FASE[k]['emoji']} Tahap {FASE[k]['urutan']}: {FASE[k]['nama']}"):
                kartu_fase(k)
    with tab_b:
        for k in BUAH:
            with st.expander(f"{BUAH[k]['emoji']} {BUAH[k]['nama']}", expanded=True):
                kartu_buah(k)
    with tab_p:
        for k in PENYAKIT:
            with st.expander(f"{PENYAKIT[k]['emoji']} {PENYAKIT[k]['nama']}"):
                kartu_penyakit(k)
    with tab_foto:
        st.markdown("""
- **Tahap 1 Pembibitan / Semai:** dekatkan kamera 15–30 cm ke bibit di tray/rockwool agar kotiledon & daun sejati terlihat tajam.
- **Tahap 2–5 Pertumbuhan:** ambil seluruh tanaman atau bagian aktif (pucuk, bunga kuning, buah menggantung) dari jarak 40–120 cm.
- **Kondisi Buah (Bagus/Busuk):** foto 1 buah dari dekat dengan area yang mencurigakan (bercak, retak, pangkal tangkai) terlihat jelas.
- **Penyakit Daun:** 1 daun memenuhi ± 70% frame, jarak 15–30 cm, fokus tajam.
- Cahaya terang merata, hindari kamera goyang agar lolos validasi ketajaman.
""")
