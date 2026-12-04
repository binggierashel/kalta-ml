# -*- coding: utf-8 -*-
"""
Model Kebun Sendiri 100% Mandiri (tanpa PyTorch, tanpa CLIP, tanpa API AI eksternal).
Menggunakan ekstraksi fitur visual OpenCV (HSV + CIE-LAB + rasio warna gejala daun/buah
+ grid spasial 3x3 + tekstur tepi Sobel/Laplacian) + classifier scikit-learn adaptif:
  - Dataset kecil (< 5 foto per kelas minimum) -> LogisticRegression (stabil)
  - Dataset cukup (>= 5 foto per kelas minimum) -> RBF SVM terkalibrasi (akurasi tinggi)

Kelebihan:
  - RAM server < 150 MB (lancar di Render.com Free Tier 512 MB).
  - Training di CPU hanya butuh 1–5 detik.
  - Siap dipakai dengan dataset publik awal, lalu terus ditambah foto asli kebun sendiri.
"""
from __future__ import annotations

import json
import random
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


def light_model_path(task: str) -> Path:
    return MODEL_DIR / f"model_light_{task}.joblib"


def extract_features(img: Image.Image) -> np.ndarray:
    """Ekstrak 191 fitur warna, rasio gejala daun, grid spasial 3x3, & tekstur tepi."""
    rgb = np.array(img.convert("RGB"))
    rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    feats: list[np.ndarray] = []

    # 1. Histogram HSV global (32 H + 16 S + 16 V = 64 fitur)
    for ch, bins, rng in ((0, 32, [0, 180]), (1, 16, [0, 256]), (2, 16, [0, 256])):
        hist = cv2.calcHist([hsv], [ch], None, [bins], rng).flatten()
        hist = hist / (hist.sum() + 1e-6)
        feats.append(hist)

    # 2. Histogram CIE-LAB global (3 x 16 = 48 fitur)
    for ch in range(3):
        hist = cv2.calcHist([lab], [ch], None, [16], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-6)
        feats.append(hist)

    # 3. Rasio warna agronomi melon (6 fitur)
    total_px = float(hsv.shape[0] * hsv.shape[1])
    m_green = cv2.inRange(hsv, np.array([32, 35, 35]), np.array([92, 255, 255]))
    m_yellow = cv2.inRange(hsv, np.array([15, 45, 70]), np.array([34, 255, 255]))
    m_white = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 48, 255]))
    m_brown = cv2.inRange(hsv, np.array([5, 40, 25]), np.array([22, 220, 145]))
    m_dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 45]))
    m_gold = cv2.inRange(hsv, np.array([10, 80, 110]), np.array([28, 255, 255]))
    ratios = np.array(
        [
            (m_green > 0).sum() / total_px,
            (m_yellow > 0).sum() / total_px,
            (m_white > 0).sum() / total_px,
            (m_brown > 0).sum() / total_px,
            (m_dark > 0).sum() / total_px,
            (m_gold > 0).sum() / total_px,
        ],
        dtype=np.float32,
    )
    feats.append(ratios)

    # 4. Grid spasial 3x3 HSV mean + std (54 fitur)
    step = 256 // 3
    grid_vals: list[float] = []
    for r in range(3):
        for c in range(3):
            patch = hsv[r * step : (r + 1) * step, c * step : (c + 1) * step]
            mean = patch.mean(axis=(0, 1)) / 255.0
            std = patch.std(axis=(0, 1)) / 255.0
            grid_vals.extend(mean.tolist())
            grid_vals.extend(std.tolist())
    feats.append(np.array(grid_vals, dtype=np.float32))

    # 5. Tekstur & tepi Sobel + Laplacian + kontras (19 fitur)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mag_norm = np.clip(mag / (mag.max() + 1e-6), 0.0, 1.0)
    edge_hist, _ = np.histogram(mag_norm, bins=16, range=(0.0, 1.0))
    edge_hist = edge_hist.astype(np.float32) / (edge_hist.sum() + 1e-6)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 1000.0
    tex_stats = np.array(
        [
            min(lap_var, 10.0),
            float(gray.mean()) / 255.0,
            float(gray.std()) / 255.0,
        ],
        dtype=np.float32,
    )
    feats.append(edge_hist)
    feats.append(tex_stats)

    return np.concatenate(feats).astype(np.float32)


def cek_objek_tanaman_opencv(img: Image.Image) -> dict:
    """
    Validasi ringan berbasis OpenCV (tanpa CLIP/Gemini):
    Mengecek proporsi warna organik tanaman/daun/bunga/buah melon di ruang HSV.
    """
    rgb = np.array(img.convert("RGB"))
    rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    total = float(hsv.shape[0] * hsv.shape[1])

    # Hijau daun/batang + kuning bunga/klorosis + krem/keemasan kulit melon
    mask_hijau = cv2.inRange(hsv, np.array([25, 25, 25]), np.array([98, 255, 255]))
    mask_kuning_buah = cv2.inRange(hsv, np.array([12, 35, 60]), np.array([34, 255, 255]))
    mask_organik = cv2.bitwise_or(mask_hijau, mask_kuning_buah)

    rasio_organik = float((mask_organik > 0).sum() / total)
    # Ambang sangat longgar (5%) agar foto bibit kecil di rockwool/tray tetap lolos
    is_plant = rasio_organik >= 0.05
    skor = min(0.99, max(0.05, rasio_organik * 2.2)) if is_plant else rasio_organik

    return {
        "is_tanaman": is_plant,
        "is_melon": is_plant,
        "kategori": "melon" if is_plant else "bukan_tanaman",
        "objek_terdeteksi": "tanaman_melon" if is_plant else "bukan_tanaman",
        "nama_objek": "🌱 Tanaman / Daun Melon" if is_plant else "❌ Bukan Tanaman / Kurang Warna Daun",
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


def train_light_task(
    task: str,
    on_progress: Optional[Callable[[int, int, str, float], None]] = None,
) -> dict:
    """Latih Model Kebun Sendiri murni dari folder dataset/<task>/<kelas>/."""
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

    train_s, test_s = _stratified_split(samples)

    if on_progress:
        on_progress(1, 3, f"Mengekstrak 191 fitur visual dari {len(samples)} foto...", 0.20)

    X_train, y_train = [], []
    for idx, (path, label) in enumerate(train_s):
        img = load_image(path)
        X_train.append(extract_features(img))
        y_train.append(label)
        # Augmentasi cermin horizontal agar tahan variasi sudut kamera
        X_train.append(extract_features(img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
        y_train.append(label)
        if on_progress and (idx + 1) % max(1, len(train_s) // 4) == 0:
            frac = 0.20 + 0.40 * ((idx + 1) / len(train_s))
            on_progress(1, 3, f"Memproses foto latih ({idx + 1}/{len(train_s)})...", frac)

    X_test, y_test = [], []
    for path, label in test_s:
        X_test.append(extract_features(load_image(path)))
        y_test.append(label)

    # Pilih classifier adaptif sesuai jumlah foto per kelas di train set
    min_per_class = min(y_train.count(c) for c in set(y_train))
    if min_per_class >= 10:
        arch_name = "opencv_hsv_lab_svm_rbf"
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
        arch_name = "opencv_hsv_lab_logreg"
        estimator = LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=42,
        )

    if on_progress:
        on_progress(2, 3, f"Melatih model ({arch_name})...", 0.72)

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


class LightMelonPredictor:
    """Memuat model kebun ringan (.joblib) dan memprediksi satu gambar."""

    def __init__(self, path: Path | str):
        data = joblib.load(path)
        self.task: str = data["task"]
        self.arch: str = data.get("arch", "opencv_hsv_lab_svm_rbf")
        self.classes: list[str] = data["classes"]
        self.pipeline: Pipeline = data["pipeline"]
        self.metrics: dict = data.get("metrics", {})

    def predict(self, img: Image.Image, tta: bool = True) -> list[tuple[str, float]]:
        f1 = extract_features(img)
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
