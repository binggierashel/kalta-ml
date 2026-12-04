# -*- coding: utf-8 -*-
"""
FastAPI Backend Ringan untuk Integrasi ML Kalta Farm (Flutter <-> Python ML).
Fokus 2 tugas:
  1. 'fase'     -> Fase Pertumbuhan Tanaman Melon (5 tahap) + rekomendasi PPM/EC/pH
  2. 'penyakit' -> Penyakit Daun Tanaman Melon (6 kelas) + penanganan

Arsitektur Super Ringan (< 200 MB RAM — muat di Render.com Free Tier 512 MB):
  - AI Siap Pakai       : Google Gemini Vision API (google-genai, default 'gemini-4-hydrogen')
  - Model Kebun Sendiri : OpenCV + scikit-learn (light_model.py, latih 1–5 detik di CPU)
  - Cloud Backup        : Opsional sync dataset/ & models/ ke Hugging Face Dataset Repo

Jalankan lokal:
    set GEMINI_API_KEY=AIza...
    uvicorn api_server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import io
import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from PIL import Image

from config import DATASET_DIR, IMG_EXT, MODEL_DIR, load_image, model_path
from gemini_vision import DEFAULT_GEMINI_MODEL, GeminiMelonPredictor, is_gemini_configured
from hf_sync import (
    get_hf_sync_config,
    is_hf_sync_enabled,
    restore_from_hf_hub,
    upload_files_async,
)
from info_melon import CLASSES, FASE, PENYAKIT, TASKS, nama_kelas
from light_model import LightMelonPredictor, light_model_path, train_light_task
from validasi_kamera import cek_kualitas_gambar, evaluasi_validitas

ALLOWED_TASKS = ("fase", "penyakit")

FASE_PPM_NUMERIC: dict[str, dict[str, int]] = {
    "1_semai": {"ppm_min": 400, "ppm_max": 600, "ppm_target": 500},
    "2_vegetatif": {"ppm_min": 750, "ppm_max": 1000, "ppm_target": 900},
    "3_pembungaan": {"ppm_min": 1000, "ppm_max": 1250, "ppm_target": 1150},
    "4_pembentukan_buah": {"ppm_min": 1250, "ppm_max": 1500, "ppm_target": 1400},
    "5_siap_panen": {"ppm_min": 1500, "ppm_max": 1750, "ppm_target": 1600},
}

_hf_restore_info: dict[str, Any] = {"enabled": False, "restored": False}


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global _hf_restore_info
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _hf_restore_info = restore_from_hf_hub()
    if _hf_restore_info.get("message"):
        print(f"[startup] {_hf_restore_info['message']}", flush=True)
    yield


app = FastAPI(
    title="Kalta Farm Melon ML API (Ringan — Gemini Vision)",
    version="2.0.0",
    description="API ringan prediksi fase pertumbuhan & penyakit daun melon (Gemini Vision + Model Kebun scikit-learn).",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# MODEL CACHE & TRAINING STATE
# ---------------------------------------------------------------------------
_model_lock = threading.Lock()
_gemini_predictor: GeminiMelonPredictor | None = None
_custom_cache: dict[str, tuple[str, float, Any]] = {}

_train_lock = threading.Lock()
_train_state: dict[str, Any] = {
    "status": "idle",  # idle | running | done | error
    "task": None,
    "arch": "opencv_hsv_lab_logreg",
    "epoch": 0,
    "total_epochs": 0,
    "progress": 0.0,
    "message": "Belum ada proses training aktif.",
    "metrics": None,
    "updated_at": None,
}


def _get_gemini() -> GeminiMelonPredictor:
    global _gemini_predictor
    with _model_lock:
        if _gemini_predictor is None:
            _gemini_predictor = GeminiMelonPredictor()
        return _gemini_predictor


def _has_custom_model(task: str) -> bool:
    return light_model_path(task).exists() or model_path(task).exists()


def _get_custom_predictor(task: str):
    lp = light_model_path(task)
    if lp.exists():
        mtime = lp.stat().st_mtime
        with _model_lock:
            cached = _custom_cache.get(task)
            if cached is not None and cached[0] == "light" and cached[1] == mtime:
                return cached[2], "Model Kebun Sendiri (Ringan)"
            pred = LightMelonPredictor(lp)
            _custom_cache[task] = ("light", mtime, pred)
            return pred, "Model Kebun Sendiri (Ringan)"

    pt = model_path(task)
    if pt.exists():
        mtime = pt.stat().st_mtime
        with _model_lock:
            cached = _custom_cache.get(task)
            if cached is not None and cached[0] == "torch" and cached[1] == mtime:
                return cached[2], "Model Kebun Sendiri (CNN)"
            from melon_model import MelonPredictor

            pred = MelonPredictor(str(pt))
            _custom_cache[task] = ("torch", mtime, pred)
            return pred, "Model Kebun Sendiri (CNN)"

    return None, ""


def _count_dataset_task(task: str) -> list[dict[str, Any]]:
    items = []
    for key, info in CLASSES[task].items():
        folder = DATASET_DIR / task / key
        count = (
            sum(1 for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXT)
            if folder.exists()
            else 0
        )
        items.append(
            {
                "key": key,
                "name": info["nama"],
                "emoji": info["emoji"],
                "count": count,
            }
        )
    return items


def _read_model_report(task: str) -> dict[str, Any] | None:
    lap = MODEL_DIR / f"laporan_{task}.json"
    if not lap.exists():
        return None
    try:
        return json.loads(lap.read_text(encoding="utf-8"))
    except Exception:
        return None


def _build_dataset_summary() -> dict[str, Any]:
    tasks_summary = {}
    total_all = 0
    for task in ALLOWED_TASKS:
        classes = _count_dataset_task(task)
        total = sum(c["count"] for c in classes)
        filled_classes = sum(1 for c in classes if c["count"] > 0)
        total_all += total
        report = _read_model_report(task)
        has_custom = _has_custom_model(task)
        tasks_summary[task] = {
            "task": task,
            "label": TASKS[task],
            "total_images": total,
            "filled_classes": filled_classes,
            "total_classes": len(classes),
            "ready_to_train": filled_classes >= 2 and total >= 6,
            "custom_model_ready": has_custom,
            "custom_model_accuracy": report.get("test_accuracy") if report else None,
            "custom_model_trained_at": report.get("tanggal_training") if report else None,
            "classes": classes,
        }
    return {
        "total_images": total_all,
        "tasks": tasks_summary,
        "training": dict(_train_state),
    }


def _enrich_info(task: str, key: str) -> dict[str, Any]:
    if task == "fase":
        raw = dict(FASE.get(key, {}))
        raw.update(FASE_PPM_NUMERIC.get(key, {"ppm_min": 800, "ppm_max": 1200, "ppm_target": 1000}))
        if "hst" in raw and isinstance(raw["hst"], tuple):
            raw["hst"] = list(raw["hst"])
        return raw
    if task == "penyakit":
        return dict(PENYAKIT.get(key, {}))
    return {}


def _save_dataset_image(img: Image.Image, task: str, label: str, idx: int) -> Path:
    folder = DATASET_DIR / task / label
    folder.mkdir(parents=True, exist_ok=True)
    copy_img = img.copy()
    copy_img.thumbnail((1024, 1024))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = folder / f"kebun_{label}_{stamp}_{idx}.jpg"
    copy_img.save(out_path, "JPEG", quality=90)
    return out_path


# ---------------------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    gemini_ready = is_gemini_configured()
    gemini_label = (
        f"Aktif ({DEFAULT_GEMINI_MODEL})"
        if gemini_ready
        else "Belum diatur — set GEMINI_API_KEY"
    )
    fase_mode = "Model Kebun Sendiri (Ringan)" if _has_custom_model("fase") else f"Gemini Vision ({DEFAULT_GEMINI_MODEL})"
    penyakit_mode = "Model Kebun Sendiri (Ringan)" if _has_custom_model("penyakit") else f"Gemini Vision ({DEFAULT_GEMINI_MODEL})"
    repo_id, _ = get_hf_sync_config()
    sync_label = f"Aktif ({repo_id})" if is_hf_sync_enabled() else "Lokal (HF_DATASET_REPO opsional)"
    return f"""<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Kalta Farm Melon ML API</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background:#f6f8fa; color:#1b2b28; margin:0; padding:32px 16px; }}
    .card {{ max-width:640px; margin:0 auto; background:#fff; border:1px solid #e8eef0; border-radius:18px; padding:28px; box-shadow:0 6px 24px rgba(21,42,38,.06); }}
    .pill {{ display:inline-block; background:#eaf5f0; color:#164f43; font-weight:700; font-size:12px; padding:6px 12px; border-radius:99px; }}
    h1 {{ margin:14px 0 6px; font-size:24px; color:#164f43; }}
    p {{ color:#526560; line-height:1.6; }}
    .grid {{ display:grid; gap:10px; margin:18px 0; }}
    .row {{ background:#f6f8fa; border:1px solid #e8eef0; border-radius:12px; padding:12px 14px; display:flex; justify-content:space-between; gap:12px; font-size:14px; }}
    a.btn {{ display:inline-block; background:#164f43; color:#fff; text-decoration:none; padding:10px 16px; border-radius:10px; font-weight:600; font-size:14px; margin-right:8px; }}
    a.btn.sec {{ background:#eaf5f0; color:#164f43; }}
  </style>
</head>
<body>
  <div class="card">
    <span class="pill">● ONLINE — KALTA FARM ML API (RINGAN)</span>
    <h1>🍈 Kalta Farm Melon ML API</h1>
    <p>Backend ringan <b>Gemini Vision API</b> + <b>Model Kebun Sendiri (OpenCV + scikit-learn)</b> untuk aplikasi Flutter <b>Kalta Dose</b>.</p>
    <div class="grid">
      <div class="row"><span>Gemini Vision API</span><b>{gemini_label}</b></div>
      <div class="row"><span>Mesin Fase Pertumbuhan</span><b>{fase_mode}</b></div>
      <div class="row"><span>Mesin Penyakit Daun</span><b>{penyakit_mode}</b></div>
      <div class="row"><span>Backup Dataset Cloud</span><b>{sync_label}</b></div>
    </div>
    <p style="font-size:13px;">Salin URL halaman ini lalu masukkan di aplikasi <b>Kalta Dose → Menu → AI Melon → Pengaturan Server (⚙️)</b>.</p>
    <a class="btn" href="/docs">Buka API Docs (Swagger)</a>
    <a class="btn sec" href="/health">Cek JSON /health</a>
  </div>
</body>
</html>"""


@app.get("/health")
def health():
    repo_id, _ = get_hf_sync_config()
    return {
        "ok": True,
        "service": "kalta-farm-melon-ml-light",
        "version": "2.0.0",
        "engine": "gemini-vision + light-sklearn",
        "gemini_configured": is_gemini_configured(),
        "gemini_model": DEFAULT_GEMINI_MODEL,
        "tasks": list(ALLOWED_TASKS),
        "hf_sync": {
            "enabled": is_hf_sync_enabled(),
            "repo_id": repo_id if is_hf_sync_enabled() else None,
            "restored": bool(_hf_restore_info.get("restored", False)),
        },
        "models": {
            task: {
                "custom_ready": _has_custom_model(task),
                "active_mode": "custom" if _has_custom_model(task) else "gemini",
            }
            for task in ALLOWED_TASKS
        },
        "training": dict(_train_state),
    }


@app.get("/classes")
def get_classes():
    return {
        "fase": {k: _enrich_info("fase", k) for k in FASE},
        "penyakit": {k: _enrich_info("penyakit", k) for k in PENYAKIT},
    }


@app.get("/dataset/summary")
def dataset_summary():
    return _build_dataset_summary()


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    tasks: str = Form("fase,penyakit"),
    mode: str = Form("auto"),
    validate_object: bool = Form(True),
    confidence_threshold: float = Form(0.45),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    try:
        img = load_image(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"File bukan gambar yang valid: {exc}")

    requested_tasks = [t.strip().lower() for t in tasks.split(",") if t.strip()]
    selected_tasks = [t for t in requested_tasks if t in ALLOWED_TASKS]
    if not selected_tasks:
        raise HTTPException(
            status_code=400,
            detail="Pilih minimal satu task valid: 'fase' atau 'penyakit'.",
        )

    mode = mode.strip().lower()
    if mode not in ("auto", "zeroshot", "custom"):
        mode = "auto"

    kualitas = cek_kualitas_gambar(img)

    # Tentukan task mana yang pakai custom model vs Gemini Vision
    custom_map: dict[str, tuple[Any, str]] = {}
    gemini_tasks: list[str] = []
    for task in selected_tasks:
        if mode in ("auto", "custom"):
            pred_obj, src_label = _get_custom_predictor(task)
            if pred_obj is not None:
                custom_map[task] = (pred_obj, src_label)
                continue
            if mode == "custom":
                raise HTTPException(
                    status_code=400,
                    detail=f"Model Kebun Sendiri untuk '{TASKS[task]}' belum dilatih. "
                           "Tambahkan minimal 6 foto (min. 2 kelas) di tab Dataset Kebun lalu latih model.",
                )
        gemini_tasks.append(task)

    # Panggil Gemini Vision sekali jika dibutuhkan (untuk prediksi atau validasi objek)
    need_gemini = bool(gemini_tasks) or (validate_object and is_gemini_configured())
    gemini_res: dict[str, Any] | None = None
    if need_gemini:
        try:
            gem = _get_gemini()
            gemini_res = gem.analyze(
                img=img,
                tasks=gemini_tasks,
                validate_object=validate_object,
            )
        except Exception as exc:
            if gemini_tasks:
                raise HTTPException(
                    status_code=503,
                    detail=f"Gemini Vision API gagal diproses: {exc}",
                )
            gemini_res = None

    if gemini_res is not None:
        gate = gemini_res["gate"]
    else:
        gate = {
            "is_tanaman": True,
            "is_melon": True,
            "kategori": "melon",
            "objek_terdeteksi": "tanaman_melon",
            "nama_objek": "🌱 Tanaman Melon",
            "skor_objek": 1.0,
            "skor_tanaman": 1.0,
        }

    object_check = {
        "is_melon": bool(gate.get("is_tanaman", True)),
        "category": str(gate.get("kategori", "melon")),
        "detected_key": str(gate.get("objek_terdeteksi", "tanaman_melon")),
        "detected_name": str(gate.get("nama_objek", "🌱 Tanaman Melon")),
        "melon_score": round(float(gate.get("skor_tanaman", 1.0)), 4),
        "object_score": round(float(gate.get("skor_objek", 1.0)), 4),
    }

    results: dict[str, Any] = {}
    if object_check["is_melon"]:
        for task in selected_tasks:
            if task in custom_map:
                pred_obj, src_label = custom_map[task]
                preds = pred_obj.predict(img)
                source = "custom"
                source_label = src_label
            else:
                assert gemini_res is not None
                preds = gemini_res["predictions"][task]
                source = "zeroshot"
                source_label = f"Gemini Vision ({gemini_res['model']})"

            top_key, top_prob = preds[0]
            val = evaluasi_validitas(
                kualitas,
                gate,
                float(top_prob),
                ambang_fase=float(confidence_threshold),
            )

            info = _enrich_info(task, top_key)
            if gemini_res and gemini_res.get("visual_note") and source != "custom":
                info["catatan_visual"] = gemini_res["visual_note"]

            results[task] = {
                "task": task,
                "task_label": TASKS[task],
                "source": source,
                "source_label": source_label,
                "top_class": top_key,
                "top_label": nama_kelas(task, top_key),
                "confidence": round(float(top_prob), 4),
                "validity": {
                    "status": val["status"],
                    "badge": val["badge"],
                    "summary": val["ringkasan"],
                    "reasons": val["alasan"],
                },
                "probabilities": [
                    {
                        "key": k,
                        "label": nama_kelas(task, k),
                        "probability": round(float(p), 4),
                    }
                    for k, p in preds
                ],
                "info": info,
            }

    return {
        "ok": True,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "quality": {
            "ok": bool(kualitas["kualitas_ok"]),
            "sharpness": kualitas["ketajaman"],
            "brightness": kualitas["kecerahan"],
            "green_percent": kualitas["persen_hijau"],
            "issues": kualitas["masalah"],
        },
        "object_check": object_check,
        "results": results,
    }


@app.post("/dataset/upload")
async def upload_dataset(
    task: str = Form(...),
    label: str = Form(...),
    files: list[UploadFile] = File(...),
):
    task = task.strip().lower()
    label = label.strip()
    if task not in ALLOWED_TASKS:
        raise HTTPException(status_code=400, detail=f"Task harus salah satu dari {ALLOWED_TASKS}.")
    if label not in CLASSES[task]:
        raise HTTPException(
            status_code=400,
            detail=f"Label '{label}' tidak valid untuk task '{task}'. Pilihan: {list(CLASSES[task])}",
        )
    if not files:
        raise HTTPException(status_code=400, detail="Minimal 1 file gambar harus diunggah.")

    saved_files = []
    saved_paths: list[Path] = []
    skipped = 0
    for idx, up in enumerate(files):
        raw = await up.read()
        if not raw:
            skipped += 1
            continue
        try:
            img = load_image(io.BytesIO(raw))
            out = _save_dataset_image(img, task, label, idx)
            saved_files.append(out.name)
            saved_paths.append(out)
        except Exception:
            skipped += 1

    if not saved_files:
        raise HTTPException(status_code=400, detail="Tidak ada gambar valid yang berhasil disimpan.")

    upload_files_async(
        saved_paths,
        commit_message=f"Tambah {len(saved_paths)} foto dataset {task}/{label}",
    )

    return {
        "ok": True,
        "task": task,
        "label": label,
        "label_name": nama_kelas(task, label),
        "saved_count": len(saved_files),
        "skipped_count": skipped,
        "saved_files": saved_files,
        "summary": _build_dataset_summary(),
    }


def _run_training_bg(task: str):
    def _cb(step: int, total: int, msg: str, frac: float):
        with _train_lock:
            _train_state.update(
                {
                    "status": "running",
                    "epoch": step,
                    "total_epochs": total,
                    "progress": round(float(frac), 3),
                    "message": msg,
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                }
            )

    try:
        report = train_light_task(task=task, on_progress=_cb)
        with _model_lock:
            _custom_cache.pop(task, None)
        upload_files_async(
            [light_model_path(task), MODEL_DIR / f"laporan_{task}.json"],
            commit_message=f"Update model kebun ringan {task} (acc {report['test_accuracy'] * 100:.1f}%)",
        )
        with _train_lock:
            _train_state.update(
                {
                    "status": "done",
                    "epoch": 3,
                    "total_epochs": 3,
                    "progress": 1.0,
                    "message": (
                        f"Model kebun ringan '{TASKS[task]}' selesai dilatih! "
                        f"Akurasi uji: {report['test_accuracy'] * 100:.1f}%."
                    ),
                    "metrics": {
                        "test_accuracy": report["test_accuracy"],
                        "test_f1_macro": report["test_f1_macro"],
                        "trained_at": report["tanggal_training"],
                        "arch": report["arch"],
                    },
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
    except Exception as exc:
        with _train_lock:
            _train_state.update(
                {
                    "status": "error",
                    "progress": 0.0,
                    "message": f"Training gagal: {exc}",
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                }
            )


@app.post("/train")
def start_training(
    task: str = Form(...),
    arch: str = Form("opencv_hsv_lab_logreg"),
    epochs: int = Form(10),
):
    task = task.strip().lower()
    if task not in ALLOWED_TASKS:
        raise HTTPException(status_code=400, detail=f"Task harus salah satu dari {ALLOWED_TASKS}.")

    with _train_lock:
        if _train_state["status"] == "running":
            raise HTTPException(
                status_code=409,
                detail=f"Proses training untuk '{_train_state['task']}' sedang berjalan.",
            )
        _train_state.update(
            {
                "status": "running",
                "task": task,
                "arch": "opencv_hsv_lab_logreg",
                "epoch": 0,
                "total_epochs": 3,
                "progress": 0.05,
                "message": f"Memulai training Model Kebun Ringan '{TASKS[task]}'...",
                "metrics": None,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
        )

    t = threading.Thread(target=_run_training_bg, args=(task,), daemon=True)
    t.start()
    return {"ok": True, "training": dict(_train_state)}


@app.get("/train/status")
def train_status():
    with _train_lock:
        return dict(_train_state)
