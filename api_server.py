# -*- coding: utf-8 -*-
"""
FastAPI Backend ML Mandiri (MobileNetV3-Small ONNX + scikit-learn + Gate Melon vs Bukan Melon).
Fokus 2 tugas:
  1. 'fase'     -> Fase Pertumbuhan Tanaman Melon (5 tahap) + rekomendasi PPM/EC/pH
  2. 'penyakit' -> Penyakit Daun Tanaman Melon (6 kelas) + penanganan
Ditambah:
  - Gate Model 'objek' ('melon' vs 'bukan_melon') agar semangka, mentimun, labu, buah lain,
    dan benda non-tanaman ditolak otomatis sebelum masuk ke prediksi fase/penyakit.
  - Tanpa PyTorch & tanpa API AI eksternal (RAM ~220–280 MB, muat di Render Free 512 MB).
  - Auto-backup opsional ke Hugging Face Dataset Repo (HF_DATASET_REPO + HF_TOKEN).
"""
from __future__ import annotations

import io
import json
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
from hf_sync import (
    get_hf_sync_config,
    is_hf_sync_enabled,
    restore_from_hf_hub,
    upload_files_async,
)
from info_melon import CLASSES, FASE, PENYAKIT, TASKS, nama_kelas
from light_model import (
    LightMelonPredictor,
    cek_objek_tanaman_opencv,
    extract_features,
    is_onnx_backbone_ready,
    light_model_path,
    train_light_task,
    train_object_gate,
)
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


def _expected_feature_dim() -> int:
    dummy = Image.new("RGB", (64, 64), (40, 150, 50))
    return int(extract_features(dummy).shape[0])


def _auto_train_missing_models() -> None:
    """Jika dataset sudah terisi namun model belum ada / tidak kompatibel, latih otomatis."""
    exp_dim = _expected_feature_dim()

    for task in ALLOWED_TASKS:
        need_train = True
        if _has_custom_model(task):
            try:
                pred_obj, _ = _get_custom_predictor(task)
                if pred_obj is not None and (
                    getattr(pred_obj, "feature_dim", None) in (None, exp_dim)
                ):
                    need_train = False
            except Exception as exc:
                print(f"[startup] Model '{task}' tidak kompatibel ({exc}), melatih ulang...", flush=True)

        if need_train:
            light_model_path(task).unlink(missing_ok=True)
            classes = _count_dataset_task(task)
            total = sum(c["count"] for c in classes)
            filled = sum(1 for c in classes if c["count"] > 0)
            if filled >= 2 and total >= 6:
                try:
                    rep = train_light_task(task)
                    print(
                        f"[startup] Auto-train '{task}' selesai "
                        f"(acc={rep['test_accuracy'] * 100:.1f}%, arch={rep['arch']}).",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[startup] Auto-train '{task}' dilewati: {exc}", flush=True)

    # Gate model 'objek' (melon vs bukan_melon)
    need_gate = True
    if light_model_path("objek").exists():
        try:
            gate_obj, _ = _get_custom_predictor("objek")
            if gate_obj is not None and (
                getattr(gate_obj, "feature_dim", None) in (None, exp_dim)
            ):
                need_gate = False
        except Exception as exc:
            print(f"[startup] Gate 'objek' tidak kompatibel ({exc}), melatih ulang...", flush=True)

    if need_gate:
        light_model_path("objek").unlink(missing_ok=True)
        try:
            rep = train_object_gate()
            print(
                f"[startup] Auto-train gate 'objek' selesai "
                f"(acc={rep['test_accuracy'] * 100:.1f}%, arch={rep['arch']}).",
                flush=True,
            )
        except Exception as exc:
            print(f"[startup] Auto-train gate 'objek' dilewati: {exc}", flush=True)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global _hf_restore_info
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _hf_restore_info = restore_from_hf_hub()
    if _hf_restore_info.get("message"):
        print(f"[startup] {_hf_restore_info['message']}", flush=True)
    _auto_train_missing_models()
    yield


app = FastAPI(
    title="Kalta Farm Melon ML API (MobileNetV3 ONNX)",
    version="4.0.0",
    description="API ML mandiri MobileNetV3-Small ONNX + scikit-learn + Gate Melon vs Bukan Melon.",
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
_custom_cache: dict[str, tuple[str, float, Any]] = {}

_train_lock = threading.Lock()
_train_state: dict[str, Any] = {
    "status": "idle",
    "task": None,
    "arch": "mobilenetv3_onnx_svm_rbf",
    "epoch": 0,
    "total_epochs": 0,
    "progress": 0.0,
    "message": "Belum ada proses training aktif.",
    "metrics": None,
    "updated_at": None,
}


def _has_custom_model(task: str) -> bool:
    return light_model_path(task).exists() or model_path(task).exists()


def _get_custom_predictor(task: str):
    lp = light_model_path(task)
    if lp.exists():
        mtime = lp.stat().st_mtime
        with _model_lock:
            cached = _custom_cache.get(task)
            if cached is not None and cached[0] == "light" and cached[1] == mtime:
                return cached[2], "Model Kebun (MobileNetV3 ONNX + SVM)"
            pred = LightMelonPredictor(lp)
            _custom_cache[task] = ("light", mtime, pred)
            return pred, "Model Kebun (MobileNetV3 ONNX + SVM)"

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
    summary = _build_dataset_summary()
    fase_sum = summary["tasks"]["fase"]
    penyakit_sum = summary["tasks"]["penyakit"]
    gate_rep = _read_model_report("objek")
    gate_ready = light_model_path("objek").exists()

    def _fmt_model(ts: dict[str, Any]) -> str:
        if ts["custom_model_ready"]:
            acc = ts.get("custom_model_accuracy")
            acc_txt = f" — Akurasi {acc * 100:.1f}%" if isinstance(acc, (int, float)) else ""
            return f"Aktif ({ts['total_images']} foto{acc_txt})"
        return f"Belum dilatih ({ts['total_images']} foto di dataset)"

    if gate_ready:
        g_acc = gate_rep.get("test_accuracy") if gate_rep else None
        gate_label = (
            f"Aktif — Akurasi {g_acc * 100:.1f}%"
            if isinstance(g_acc, (int, float))
            else "Aktif"
        )
    else:
        gate_label = "Fallback OpenCV (belum dilatih)"

    backbone_label = "MobileNetV3-Small ONNX (1088 fitur)" if is_onnx_backbone_ready() else "OpenCV HSV/LAB"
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
    .card {{ max-width:660px; margin:0 auto; background:#fff; border:1px solid #e8eef0; border-radius:18px; padding:28px; box-shadow:0 6px 24px rgba(21,42,38,.06); }}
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
    <span class="pill">● ONLINE — KALTA FARM ML (MOBILENETV3 ONNX)</span>
    <h1>🍈 Kalta Farm Melon ML API</h1>
    <p>Server Machine Learning mandiri (<b>MobileNetV3-Small ONNX + SVM</b> + <b>Gate Melon vs Bukan Melon</b>) untuk aplikasi Flutter <b>Kalta Dose</b>.</p>
    <div class="grid">
      <div class="row"><span>Ekstraktor Fitur</span><b>{backbone_label}</b></div>
      <div class="row"><span>Gate Melon vs Bukan Melon</span><b>{gate_label}</b></div>
      <div class="row"><span>Model Fase Pertumbuhan</span><b>{_fmt_model(fase_sum)}</b></div>
      <div class="row"><span>Model Penyakit Daun</span><b>{_fmt_model(penyakit_sum)}</b></div>
      <div class="row"><span>Backup Dataset Cloud</span><b>{sync_label}</b></div>
    </div>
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
        "service": "kalta-farm-melon-ml-onnx",
        "version": "4.0.0",
        "backbone": "mobilenetv3_small_onnx" if is_onnx_backbone_ready() else "opencv",
        "object_gate_ready": light_model_path("objek").exists(),
        "tasks": list(ALLOWED_TASKS),
        "hf_sync": {
            "enabled": is_hf_sync_enabled(),
            "repo_id": repo_id if is_hf_sync_enabled() else None,
            "restored": bool(_hf_restore_info.get("restored", False)),
        },
        "models": {
            task: {
                "custom_ready": _has_custom_model(task),
                "active_mode": "custom" if _has_custom_model(task) else "untrained",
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

    missing = [TASKS[t] for t in selected_tasks if not _has_custom_model(t)]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model untuk {', '.join(missing)} belum dilatih. "
                "Tambahkan foto dataset di tab Dataset Kebun lalu tekan 'Latih Model Kebun'."
            ),
        )

    kualitas = cek_kualitas_gambar(img)

    if validate_object:
        gate_pred, _ = _get_custom_predictor("objek")
        if gate_pred is not None and isinstance(gate_pred, LightMelonPredictor):
            gate = gate_pred.predict_object_gate(img, threshold=0.52)
        else:
            gate = cek_objek_tanaman_opencv(img)
    else:
        gate = {
            "is_tanaman": True,
            "is_melon": True,
            "kategori": "melon",
            "objek_terdeteksi": "tanaman_melon",
            "nama_objek": "🍈 Tanaman / Daun Melon",
            "skor_objek": 1.0,
            "skor_tanaman": 1.0,
        }

    object_check = {
        "is_melon": bool(gate.get("is_tanaman", True)),
        "category": str(gate.get("kategori", "melon")),
        "detected_key": str(gate.get("objek_terdeteksi", "tanaman_melon")),
        "detected_name": str(gate.get("nama_objek", "🍈 Tanaman / Daun Melon")),
        "melon_score": round(float(gate.get("skor_tanaman", 1.0)), 4),
        "object_score": round(float(gate.get("skor_objek", 1.0)), 4),
    }

    results: dict[str, Any] = {}
    if object_check["is_melon"]:
        for task in selected_tasks:
            pred_obj, src_label = _get_custom_predictor(task)
            if pred_obj is None:
                continue
            preds = pred_obj.predict(img)
            top_key, top_prob = preds[0]
            val = evaluasi_validitas(
                kualitas,
                gate,
                float(top_prob),
                ambang_fase=float(confidence_threshold),
            )

            results[task] = {
                "task": task,
                "task_label": TASKS[task],
                "source": "custom",
                "source_label": src_label,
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
                "info": _enrich_info(task, top_key),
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

        files_to_sync = [light_model_path(task), MODEL_DIR / f"laporan_{task}.json"]

        # Ikut perbarui Gate Model 'objek' agar foto kebun baru memperkuat deteksi melon
        try:
            train_object_gate()
            with _model_lock:
                _custom_cache.pop("objek", None)
            files_to_sync.extend([light_model_path("objek"), MODEL_DIR / "laporan_objek.json"])
        except Exception:
            pass

        upload_files_async(
            files_to_sync,
            commit_message=f"Update model kebun {task} (acc {report['test_accuracy'] * 100:.1f}%)",
        )
        with _train_lock:
            _train_state.update(
                {
                    "status": "done",
                    "epoch": 3,
                    "total_epochs": 3,
                    "progress": 1.0,
                    "message": (
                        f"Model '{TASKS[task]}' selesai dilatih! "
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
    arch: str = Form("mobilenetv3_onnx_svm_rbf"),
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
                "arch": "mobilenetv3_onnx_svm_rbf",
                "epoch": 0,
                "total_epochs": 3,
                "progress": 0.05,
                "message": f"Memulai training Model '{TASKS[task]}'...",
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
