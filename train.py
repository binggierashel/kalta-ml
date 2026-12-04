# -*- coding: utf-8 -*-
"""
Script training Model Kebun Sendiri (MobileNetV3 / EfficientNet-B0) untuk
tugas 'fase' (Fase Pertumbuhan Melon) dan 'penyakit' (Penyakit Daun Melon).

Jalankan manual:
    python train.py --task fase --epochs 12 --arch mobilenet_v3_small
    python train.py --task penyakit --epochs 12 --arch mobilenet_v3_small
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from config import DATASET_DIR, IMG_EXT, MODEL_DIR, load_image, model_path
from info_melon import CLASSES, TASKS
from melon_model import ARCHS, build_model, eval_transform, head_parameters, train_transform


class _ListImageDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = load_image(path)
        return self.transform(img), label


def collect_samples(task: str) -> tuple[list[str], list[tuple[Path, int]], dict[str, int]]:
    if task not in CLASSES:
        raise ValueError(f"Task '{task}' tidak dikenal. Pilihan: {list(CLASSES)}")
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
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    rng = random.Random(seed)
    by_cls: dict[int, list[tuple[Path, int]]] = {}
    for s in samples:
        by_cls.setdefault(s[1], []).append(s)

    train_s, val_s, test_s = [], [], []
    for items in by_cls.values():
        items = list(items)
        rng.shuffle(items)
        n = len(items)
        if n == 1:
            train_s.extend(items)
            val_s.extend(items)
            test_s.extend(items)
        elif n == 2:
            train_s.append(items[0])
            val_s.append(items[1])
            test_s.append(items[1])
        else:
            n_val = max(1, int(round(n * 0.15)))
            n_test = max(1, int(round(n * 0.15)))
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1
            test_s.extend(items[:n_test])
            val_s.extend(items[n_test : n_test + n_val])
            train_s.extend(items[n_test + n_val :])
    return train_s, val_s, test_s


def train_task(
    task: str,
    arch: str = "mobilenet_v3_small",
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 1e-3,
    img_size: int = 224,
    pretrained: bool = True,
    on_progress: Optional[Callable[[int, int, str, float], None]] = None,
) -> dict:
    classes, samples, counts = collect_samples(task)
    if len(classes) < 2:
        raise ValueError(
            f"Minimal 2 kelas harus memiliki foto di dataset/{task}/. "
            f"Saat ini hanya {len(classes)} kelas yang terisi."
        )
    if len(samples) < 6:
        raise ValueError(
            f"Total foto untuk '{TASKS[task]}' baru {len(samples)}. "
            "Tambahkan minimal 6 foto (disarankan minimal 20 foto per kelas)."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_s, val_s, test_s = _stratified_split(samples)

    train_ds = _ListImageDataset(train_s, train_transform(img_size, task))
    val_ds = _ListImageDataset(val_s, eval_transform(img_size))
    test_ds = _ListImageDataset(test_s, eval_transform(img_size))

    bs = max(2, min(batch_size, len(train_ds)))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=max(1, min(bs, len(val_ds))), shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=max(1, min(bs, len(test_ds))), shuffle=False, num_workers=0)

    if on_progress:
        on_progress(0, epochs, f"Memuat arsitektur {arch}...", 0.05)

    used_pretrained = pretrained
    try:
        model = build_model(arch, len(classes), pretrained=pretrained).to(device)
    except Exception:
        used_pretrained = False
        model = build_model(arch, len(classes), pretrained=False).to(device)

    criterion = nn.CrossEntropyLoss()

    # Freeze backbone untuk separuh awal epoch jika memakai pretrained ImageNet
    freeze_epochs = max(1, epochs // 3) if used_pretrained else 0
    if freeze_epochs > 0:
        for p in model.parameters():
            p.requires_grad = False
        for p in head_parameters(model):
            p.requires_grad = True
        optimizer = torch.optim.AdamW(head_parameters(model), lr=lr)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_val_acc = -1.0
    best_epoch = 1
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            for p in model.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr * 0.25)

        model.train()
        tr_correct = 0
        tr_total = 0
        tr_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * y.size(0)
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += int(y.size(0))

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_correct += int((logits.argmax(dim=1) == y).sum().item())
                val_total += int(y.size(0))

        train_acc = tr_correct / max(1, tr_total)
        val_acc = val_correct / max(1, val_total)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss / max(1, tr_total), 4),
                "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if on_progress:
            frac = 0.1 + 0.85 * (epoch / epochs)
            on_progress(
                epoch,
                epochs,
                f"Epoch {epoch}/{epochs} — latih {train_acc * 100:.1f}%, val {val_acc * 100:.1f}%",
                frac,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            preds = model(x).argmax(dim=1).cpu().tolist()
            y_true.extend(y.tolist())
            y_pred.extend(preds)

    test_acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))

    # Hitung metrik per kelas tanpa ketergantungan wajib
    cls_report = {}
    f1_list = []
    for idx, cls_name in enumerate(classes):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == idx and p == idx)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != idx and p == idx)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == idx and p != idx)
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
        "arch": arch,
        "classes": classes,
        "img_size": img_size,
        "pretrained": used_pretrained,
        "tanggal_training": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_f1_macro": round(f1_macro, 4),
        "jumlah_per_kelas": counts,
        "split": {"latih": len(train_s), "val": len(val_s), "uji": len(test_s)},
        "classification_report": cls_report,
        "history": history,
    }

    ckpt = {
        "task": task,
        "arch": arch,
        "classes": classes,
        "img_size": img_size,
        "state_dict": best_state if best_state is not None else model.state_dict(),
        "metrics": report,
    }
    torch.save(ckpt, model_path(task))
    (MODEL_DIR / f"laporan_{task}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if on_progress:
        on_progress(
            epochs,
            epochs,
            f"Selesai! Akurasi uji {test_acc * 100:.1f}% (Model Kebun '{task}' aktif).",
            1.0,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description="Latih Model Kebun Sendiri Melon Hidroponik")
    parser.add_argument("--task", required=True, choices=["fase", "penyakit", "buah"])
    parser.add_argument("--arch", default="mobilenet_v3_small", choices=ARCHS)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    def _log(ep, total, msg, _frac):
        print(f"[{ep}/{total}] {msg}", flush=True)

    rep = train_task(
        task=args.task,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained=not args.no_pretrained,
        on_progress=_log,
    )
    print(f"Model tersimpan di: {model_path(args.task)}")
    print(f"Akurasi uji: {rep['test_accuracy'] * 100:.1f}% | F1 macro: {rep['test_f1_macro']:.3f}")


if __name__ == "__main__":
    main()
