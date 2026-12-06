# -*- coding: utf-8 -*-
"""
Model ML Ringan Berbasis MobileNetV3-Small ONNX (tanpa PyTorch, tanpa API AI eksternal)
+ Classifier scikit-learn (Calibrated RBF-SVM / LogisticRegression).

Fitur utama:
  1. Ekstraktor fitur hibrida (1088 dimensi):
     - 1024-dim deep semantic embedding dari `models/mobilenetv3_small_feat.onnx` (2,9 MB)
       via `onnxruntime` (~14 ms/gambar di CPU) untuk mengenali bentuk, jaring kulit melon
       vs loreng semangka, bunga, bibit, dan pola bercak daun.
     - 64-dim fitur warna agronomi OpenCV (HSV + rasio hijau/kuning/putih/cokelat/keemasan).
  2. Gate Model `Melon vs Bukan Melon` (`model_light_objek.joblib`) agar buah mirip melon
     seperti semangka, mentimun, labu, apel hijau, maupun benda ruangan ditolak otomatis.
  3. Model Fase Pertumbuhan (`model_light_fase.joblib`) & Penyakit Daun (`model_light_penyakit.joblib`).
"""
from __future__ import annotations

import json
import random
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import DATASET_DIR, IMG_EXT, MODEL_DIR, load_image
from info_melon import CLASSES, TASKS

ONNX_BACKBONE_PATH = MODEL_DIR / "mobilenetv3_small_feat.onnx"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

_ort_lock = threading.Lock()
_ort_session = None
_ort_input_name: str | None = None
_ort_checked = False


def light_model_path(task: str) -> Path:
    return MODEL_DIR / f"model_light_{task}.joblib"


def _get_onnx_session():
    global _ort_session, _ort_input_name, _ort_checked
    if _ort_checked:
        return _ort_session, _ort_input_name
    with _ort_lock:
        if _ort_checked:
            return _ort_session, _ort_input_name
        _ort_checked = True
        if not ONNX_BACKBONE_PATH.exists():
            return None, None
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(ONNX_BACKBONE_PATH),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _ort_session = sess
            _ort_input_name = sess.get_inputs()[0].name
        except Exception as exc:
            print(f"[light_model] ONNX backbone tidak tersedia ({exc}), fallback ke OpenCV.", flush=True)
            _ort_session = None
            _ort_input_name = None
        return _ort_session, _ort_input_name


def is_onnx_backbone_ready() -> bool:
    sess, _ = _get_onnx_session()
    return sess is not None


def _preprocess_mobilenet(img: Image.Image) -> np.ndarray:
    """Resize short side 256 -> CenterCrop 224 -> NCHW ImageNet normalized float32."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w < h:
        new_w = 256
        new_h = max(256, int(round(h * 256.0 / max(1, w))))
    else:
        new_h = 256
        new_w = max(256, int(round(w * 256.0 / max(1, h))))
    rgb = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    rgb = rgb.crop((left, top, left + 224, top + 224))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, 224, 224)
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def _extract_color_features_compact(img: Image.Image) -> np.ndarray:
    """Ekstrak 64 fitur warna agronomi (HSV + rasio warna daun/penyakit/buah)."""
    rgb = np.array(img.convert("RGB"))
    rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    feats: list[np.ndarray] = []
    for ch, bins, rng in ((0, 24, [0, 180]), (1, 16, [0, 256]), (2, 16, [0, 256])):
        hist = cv2.calcHist([hsv], [ch], None, [bins], rng).flatten()
        hist = hist / (hist.sum() + 1e-6)
        feats.append(hist)

    total_px = float(hsv.shape[0] * hsv.shape[1])
    m_green = cv2.inRange(hsv, np.array([32, 35, 35]), np.array([92, 255, 255]))
    m_yellow = cv2.inRange(hsv, np.array([15, 45, 70]), np.array([34, 255, 255]))
    m_white = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 48, 255]))
    m_brown = cv2.inRange(hsv, np.array([5, 40, 25]), np.array([22, 220, 145]))
    m_red1 = cv2.inRange(hsv, np.array([0, 90, 70]), np.array([10, 255, 255]))
    m_red2 = cv2.inRange(hsv, np.array([168, 90, 70]), np.array([180, 255, 255]))
    m_red = cv2.bitwise_or(m_red1, m_red2)  # bantu deteksi semangka belah / tomat / apel merah
    m_dark_green = cv2.inRange(hsv, np.array([38, 60, 20]), np.array([85, 255, 110]))
    m_gold = cv2.inRange(hsv, np.array([10, 80, 110]), np.array([28, 255, 255]))
    m_dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 45]))

    ratios = np.array(
        [
            (m_green > 0).sum() / total_px,
            (m_yellow > 0).sum() / total_px,
            (m_white > 0).sum() / total_px,
            (m_brown > 0).sum() / total_px,
            (m_red > 0).sum() / total_px,
            (m_dark_green > 0).sum() / total_px,
            (m_gold > 0).sum() / total_px,
            (m_dark > 0).sum() / total_px,
        ],
        dtype=np.float32,
    )
    feats.append(ratios)
    return np.concatenate(feats).astype(np.float32)  # 24+16+16+8 = 64 fitur


def _extract_opencv_only(img: Image.Image) -> np.ndarray:
    """Fallback 191 fitur OpenCV jika file ONNX tidak ditemukan."""
    rgb = np.array(img.convert("RGB"))
    rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    feats: list[np.ndarray] = []
    for ch, bins, rng in ((0, 32, [0, 180]), (1, 16, [0, 256]), (2, 16, [0, 256])):
        hist = cv2.calcHist([hsv], [ch], None, [bins], rng).flatten()
        feats.append(hist / (hist.sum() + 1e-6))
    for ch in range(3):
        hist = cv2.calcHist([lab], [ch], None, [16], [0, 256]).flatten()
        feats.append(hist / (hist.sum() + 1e-6))

    step = 256 // 3
    grid_vals: list[float] = []
    for r in range(3):
        for c in range(3):
            patch = hsv[r * step : (r + 1) * step, c * step : (c + 1) * step]
            grid_vals.extend((patch.mean(axis=(0, 1)) / 255.0).tolist())
            grid_vals.extend((patch.std(axis=(0, 1)) / 255.0).tolist())
    feats.append(np.array(grid_vals, dtype=np.float32))

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    edge_hist, _ = np.histogram(np.clip(mag / (mag.max() + 1e-6), 0.0, 1.0), bins=16, range=(0.0, 1.0))
    feats.append(edge_hist.astype(np.float32) / (edge_hist.sum() + 1e-6))
    feats.append(
        np.array(
            [
                min(float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 1000.0, 10.0),
                float(gray.mean()) / 255.0,
                float(gray.std()) / 255.0,
            ],
            dtype=np.float32,
        )
    )
    return np.concatenate(feats).astype(np.float32)


def extract_features(img: Image.Image) -> np.ndarray:
    """
    Ekstrak fitur visual hibrida:
      - Jika MobileNetV3-Small ONNX tersedia -> 1024-dim deep embedding (L2-norm) + 64-dim warna = 1088 fitur.
      - Jika tidak tersedia -> fallback OpenCV.
    """
    sess, inp_name = _get_onnx_session()
    if sess is not None and inp_name is not None:
        x = _preprocess_mobilenet(img)
        emb = sess.run(None, {inp_name: x})[0].reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(emb)) + 1e-6
        emb = emb / norm
        color = _extract_color_features_compact(img)
        return np.concatenate([emb, color]).astype(np.float32)
    return _extract_opencv_only(img)


def cek_objek_tanaman_opencv(img: Image.Image) -> dict:
    """Validasi warna organik dasar OpenCV (fallback jika Gate Model belum dilatih)."""
    rgb = np.array(img.convert("RGB"))
    rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    total = float(hsv.shape[0] * hsv.shape[1])

    mask_hijau = cv2.inRange(hsv, np.array([25, 25, 25]), np.array([98, 255, 255]))
    mask_kuning_buah = cv2.inRange(hsv, np.array([12, 35, 60]), np.array([34, 255, 255]))
    mask_organik = cv2.bitwise_or(mask_hijau, mask_kuning_buah)

    rasio_organik = float((mask_organik > 0).sum() / total)
    is_plant = rasio_organik >= 0.05
    skor = min(0.99, max(0.05, rasio_organik * 2.2)) if is_plant else rasio_organik

    return {
        "is_tanaman": is_plant,
        "is_melon": is_plant,
        "kategori": "melon" if is_plant else "bukan_tanaman",
        "objek_terdeteksi": "tanaman_melon" if is_plant else "bukan_tanaman",
        "nama_objek": "🌱 Tanaman / Daun Melon" if is_plant else "❌ Bukan Tanaman / Bukan Melon",
        "skor_objek": round(skor, 4),
        "skor_tanaman": round(skor, 4),
    }


def _collect_samples(task: str) -> tuple[list[str], list[tuple[Path, int]], dict[str, int]]:
    if task not in CLASSES:
        raise ValueError(f"Task '{task}' tidak dikenal.")
    counts: dict[str, int] = {}
    present_classes: list[str] = []
    raw_by_class: dict[str, list[Path]] = {}
    for cls in CLASSES[task]:
        folder = DATASET_DIR / task / cls
        files = (
            sorted(
                f for f in folder.rglob("*")
                if f.is_file() and f.suffix.lower() in IMG_EXT
            )
            if folder.exists()
            else []
        )
        counts[cls] = len(files)
        if files:
            present_classes.append(cls)
            raw_by_class[cls] = files

    class_to_idx = {c: i for i, c in enumerate(present_classes)}
    samples: list[tuple[Path, int]] = []
    for cls in present_classes:
        idx = class_to_idx[cls]
        for f in raw_by_class[cls]:
            samples.append((f, idx))
    return present_classes, samples, counts


def _collect_object_gate_samples() -> tuple[list[str], list[tuple[Path, int]], dict[str, int]]:
    """
    Kumpulkan dataset Gate 'melon' vs 'bukan_melon':
      - 'melon'       : semua foto dari dataset/fase/*, dataset/penyakit/*, dan dataset/objek/melon/*
      - 'bukan_melon' : semua foto dari dataset/objek/bukan_melon/* (semangka, timun, labu, buah lain, ruangan)
    """
    melon_files: list[Path] = []
    for sub in (DATASET_DIR / "fase", DATASET_DIR / "penyakit", DATASET_DIR / "objek" / "melon"):
        if sub.exists():
            melon_files.extend(
                sorted(f for f in sub.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXT)
            )

    neg_dir = DATASET_DIR / "objek" / "bukan_melon"
    neg_files = (
        sorted(f for f in neg_dir.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXT)
        if neg_dir.exists()
        else []
    )

    counts = {"melon": len(melon_files), "bukan_melon": len(neg_files)}
    classes = ["melon", "bukan_melon"]
    samples: list[tuple[Path, int]] = [(f, 0) for f in melon_files] + [(f, 1) for f in neg_files]
    return classes, samples, counts


def _stratified_split(
    samples: list[tuple[Path, int]],
    seed: int = 42,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    rng = random.Random(seed)
    by_cls: dict[int, list[tuple[Path, int]]] = {}
    for s in samples:
        by_cls.setdefault(s[1], []).append(s)

    train_s, test_s = [], []
    for items in by_cls.values():
        items = list(items)
        rng.shuffle(items)
        n = len(items)
        if n == 1:
            train_s.extend(items)
            test_s.extend(items)
        else:
            n_test = max(1, int(round(n * 0.20)))
            if n_test >= n:
                n_test = 1
            test_s.extend(items[:n_test])
            train_s.extend(items[n_test:])
    return train_s, test_s


def _fit_and_save(
    task: str,
    classes: list[str],
    samples: list[tuple[Path, int]],
    counts: dict[str, int],
    on_progress: Optional[Callable[[int, int, str, float], None]] = None,
) -> dict:
    train_s, test_s = _stratified_split(samples)
    backbone_tag = "mobilenetv3_onnx" if is_onnx_backbone_ready() else "opencv_hsv_lab"

    if on_progress:
        on_progress(1, 3, f"Mengekstrak fitur {backbone_tag} dari {len(samples)} foto...", 0.20)

    X_train, y_train = [], []
    for idx, (path, label) in enumerate(train_s):
        img = load_image(path)
        X_train.append(extract_features(img))
        y_train.append(label)
        X_train.append(extract_features(img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
        y_train.append(label)
        if on_progress and (idx + 1) % max(1, len(train_s) // 4) == 0:
            frac = 0.20 + 0.45 * ((idx + 1) / len(train_s))
            on_progress(1, 3, f"Memproses foto latih ({idx + 1}/{len(train_s)})...", frac)

    X_test, y_test = [], []
    for path, label in test_s:
        X_test.append(extract_features(load_image(path)))
        y_test.append(label)

    min_per_class = min(y_train.count(c) for c in set(y_train))
    if min_per_class >= 10:
        arch_name = f"{backbone_tag}_svm_rbf"
        estimator = CalibratedClassifierCV(
            SVC(
                kernel="rbf",
                C=3.0,
                gamma="scale",
                class_weight="balanced",
                random_state=42,
            ),
            cv=3,
            ensemble=False,
        )
    else:
        arch_name = f"{backbone_tag}_logreg"
        estimator = LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=42,
        )

    if on_progress:
        on_progress(2, 3, f"Melatih model ({arch_name})...", 0.75)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ]
    )
    clf.fit(np.array(X_train), np.array(y_train))

    if on_progress:
        on_progress(3, 3, "Mengevaluasi akurasi pada data uji...", 0.90)

    y_pred = clf.predict(np.array(X_test)).tolist()
    test_acc = sum(int(a == b) for a, b in zip(y_test, y_pred)) / max(1, len(y_test))

    cls_report = {}
    f1_list = []
    for idx, cls_name in enumerate(classes):
        tp = sum(1 for t, p in zip(y_test, y_pred) if t == idx and p == idx)
        fp = sum(1 for t, p in zip(y_test, y_pred) if t != idx and p == idx)
        fn = sum(1 for t, p in zip(y_test, y_pred) if t == idx and p != idx)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_list.append(f1)
        cls_report[cls_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1-score": round(f1, 4),
            "support": support,
        }
    f1_macro = sum(f1_list) / max(1, len(f1_list))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "task": task,
        "arch": arch_name,
        "feature_dim": int(len(X_train[0])),
        "classes": classes,
        "tanggal_training": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_accuracy": round(test_acc, 4),
        "test_f1_macro": round(f1_macro, 4),
        "jumlah_per_kelas": counts,
        "split": {"latih": len(train_s), "uji": len(test_s)},
        "classification_report": cls_report,
    }

    payload = {
        "task": task,
        "arch": arch_name,
        "feature_dim": int(len(X_train[0])),
        "classes": classes,
        "pipeline": clf,
        "metrics": report,
    }
    joblib.dump(payload, light_model_path(task))
    (MODEL_DIR / f"laporan_{task}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if on_progress:
        on_progress(
            3,
            3,
            f"Selesai! Akurasi uji {test_acc * 100:.1f}% (Model '{task}' aktif).",
            1.0,
        )
    return report


def train_light_task(
    task: str,
    on_progress: Optional[Callable[[int, int, str, float], None]] = None,
) -> dict:
    """Latih Model Fase atau Penyakit dari dataset/<task>/<kelas>/."""
    classes, samples, counts = _collect_samples(task)
    if len(classes) < 2:
        raise ValueError(
            f"Minimal 2 kelas harus memiliki foto di dataset/{task}/. "
            f"Saat ini hanya {len(classes)} kelas yang terisi."
        )
    if len(samples) < 6:
        raise ValueError(
            f"Total foto untuk '{TASKS[task]}' baru {len(samples)}. "
            "Tambahkan minimal 6 foto (disarankan minimal 20–50 foto per kelas)."
        )
    return _fit_and_save(task, classes, samples, counts, on_progress=on_progress)


def train_object_gate(
    on_progress: Optional[Callable[[int, int, str, float], None]] = None,
) -> dict:
    """Latih Gate Model 'melon' vs 'bukan_melon' untuk menolak buah mirip seperti semangka."""
    classes, samples, counts = _collect_object_gate_samples()
    if counts["melon"] < 6 or counts["bukan_melon"] < 6:
        raise ValueError(
            f"Dataset gate belum cukup (melon={counts['melon']}, bukan_melon={counts['bukan_melon']}). "
            "Butuh minimal 6 foto per kelas."
        )
    return _fit_and_save("objek", classes, samples, counts, on_progress=on_progress)


class LightMelonPredictor:
    """Memuat model (.joblib) dan memprediksi satu gambar dengan fitur MobileNetV3 ONNX + warna."""

    def __init__(self, path: Path | str):
        data = joblib.load(path)
        self.task: str = data["task"]
        self.arch: str = data.get("arch", "mobilenetv3_onnx_svm_rbf")
        self.feature_dim: int | None = data.get("feature_dim")
        self.classes: list[str] = data["classes"]
        self.pipeline: Pipeline = data["pipeline"]
        self.metrics: dict = data.get("metrics", {})

    def predict(self, img: Image.Image, tta: bool = True) -> list[tuple[str, float]]:
        f1 = extract_features(img)
        if self.feature_dim is not None and f1.shape[0] != self.feature_dim:
            raise ValueError(
                f"Dimensi fitur berubah ({f1.shape[0]} != {self.feature_dim}); model perlu dilatih ulang."
            )
        if tta:
            f2 = extract_features(img.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
            probs = self.pipeline.predict_proba(np.stack([f1, f2])).mean(axis=0)
        else:
            probs = self.pipeline.predict_proba(f1.reshape(1, -1))[0]
        return sorted(
            ((cls, float(p)) for cls, p in zip(self.classes, probs)),
            key=lambda t: t[1],
            reverse=True,
        )

    def predict_object_gate(self, img: Image.Image, threshold: float = 0.52) -> dict:
        preds = dict(self.predict(img, tta=True))
        melon_prob = float(preds.get("melon", 0.0))
        not_melon_prob = float(preds.get("bukan_melon", 1.0 - melon_prob))
        is_melon = melon_prob >= threshold
        return {
            "is_tanaman": is_melon,
            "is_melon": is_melon,
            "kategori": "melon" if is_melon else "buah_lain",
            "objek_terdeteksi": "tanaman_melon" if is_melon else "bukan_melon",
            "nama_objek": (
                "🍈 Tanaman / Buah Melon"
                if is_melon
                else "❌ Bukan Melon (Buah / Objek Lain)"
            ),
            "skor_objek": round(melon_prob if is_melon else not_melon_prob, 4),
            "skor_tanaman": round(melon_prob, 4),
        }
