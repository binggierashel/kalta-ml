# -*- coding: utf-8 -*-
"""
Helper CLI untuk:
  1. Membuat struktur folder dataset kosong (`--init`)
  2. Mengimpor dataset publik (Kaggle / Roboflow / folder lokal) ke `dataset/<task>/<label>/`
  3. Melatih model ringan (`light_model.py`) secara lokal
  4. Mengunggah seluruh `dataset/` & `models/` ke Hugging Face Dataset Repo (`--push-hf`)

Contoh pakai:
    # 1. Buat semua folder kosong dataset/fase/* dan dataset/penyakit/*
    python import_dataset.py --init

    # 2. Impor foto dari folder hasil download Kaggle ke kelas tertentu (max 120 foto/kelas)
    python import_dataset.py --import-dir "C:\\Downloads\\powdery_mildew" --task penyakit --label embun_tepung --limit 120

    # 3. Latih kedua model secara lokal (2–5 detik)
    python import_dataset.py --train-all

    # 4. Upload dataset + model ke Hugging Face Dataset Repo (agar Render langsung siap pakai!)
    set HF_DATASET_REPO=binggiershl/kalta-farm-melon-dataset
    set HF_TOKEN=hf_xxxxx
    python import_dataset.py --push-hf
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from config import DATASET_DIR, IMG_EXT, MODEL_DIR, load_image
from hf_sync import get_hf_sync_config
from info_melon import CLASSES, TASKS
from light_model import light_model_path, train_light_task, train_object_gate


def init_folders() -> None:
    for task in ("fase", "penyakit"):
        for label in CLASSES[task]:
            folder = DATASET_DIR / task / label
            folder.mkdir(parents=True, exist_ok=True)
            print(f"[OK] {folder}")
    print("\nTaruh foto dataset publik ke masing-masing folder di atas, lalu jalankan:")
    print("  python import_dataset.py --train-all")


def import_folder(src_dir: Path, task: str, label: str, limit: int) -> None:
    if task not in ("fase", "penyakit"):
        raise SystemExit("Task harus 'fase' atau 'penyakit'.")
    if label not in CLASSES[task]:
        raise SystemExit(f"Label '{label}' tidak valid. Pilihan: {list(CLASSES[task])}")
    if not src_dir.exists():
        raise SystemExit(f"Folder sumber tidak ditemukan: {src_dir}")

    dest = DATASET_DIR / task / label
    dest.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in src_dir.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXT)
    if limit > 0:
        files = files[:limit]

    saved = 0
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for idx, f in enumerate(files):
        try:
            img = load_image(f)
            img.thumbnail((1024, 1024))
            out = dest / f"pub_{label}_{stamp}_{idx:04d}.jpg"
            img.save(out, "JPEG", quality=88)
            saved += 1
        except Exception:
            continue
    print(f"[OK] Berhasil mengimpor {saved} foto ke {dest}")


def train_all() -> None:
    for task in ("fase", "penyakit"):
        try:
            rep = train_light_task(
                task,
                on_progress=lambda s, t, m, _f: print(f"  [{task} {s}/{t}] {m}", flush=True),
            )
            print(
                f"[OK] Model '{TASKS[task]}' tersimpan di {light_model_path(task)} "
                f"(akurasi uji: {rep['test_accuracy'] * 100:.1f}%, arch: {rep['arch']})\n",
                flush=True,
            )
        except Exception as exc:
            print(f"[SKIP] {TASKS[task]}: {exc}\n", flush=True)

    try:
        rep = train_object_gate(
            on_progress=lambda s, t, m, _f: print(f"  [objek {s}/{t}] {m}", flush=True),
        )
        print(
            f"[OK] Gate 'Melon vs Bukan Melon' tersimpan di {light_model_path('objek')} "
            f"(akurasi uji: {rep['test_accuracy'] * 100:.1f}%, arch: {rep['arch']})\n",
            flush=True,
        )
    except Exception as exc:
        print(f"[SKIP] Gate 'objek': {exc}\n", flush=True)


def push_to_hf() -> None:
    repo_id, token = get_hf_sync_config()
    if not repo_id or not token:
        raise SystemExit(
            "Set environment variable HF_DATASET_REPO dan HF_TOKEN terlebih dahulu.\n"
            "Contoh:\n"
            "  set HF_DATASET_REPO=binggiershl/kalta-farm-melon-dataset\n"
            "  set HF_TOKEN=hf_xxxxx"
        )
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", token=token, private=True, exist_ok=True)

    if DATASET_DIR.exists():
        print(f"Mengunggah folder dataset/ ke {repo_id}...")
        api.upload_folder(
            folder_path=str(DATASET_DIR),
            path_in_repo="dataset",
            repo_id=repo_id,
            repo_type="dataset",
            token=token,
            commit_message="Upload dataset awal melon (publik + kebun)",
        )
    if MODEL_DIR.exists():
        print(f"Mengunggah folder models/ ke {repo_id}...")
        api.upload_folder(
            folder_path=str(MODEL_DIR),
            path_in_repo="models",
            repo_id=repo_id,
            repo_type="dataset",
            token=token,
            commit_message="Upload model terlatih melon",
        )
    print(f"[OK] Selesai sinkronisasi ke https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kelola Dataset Publik + Kebun Kalta Farm ML")
    parser.add_argument("--init", action="store_true", help="Buat seluruh folder dataset/fase/* dan dataset/penyakit/*")
    parser.add_argument("--import-dir", type=Path, help="Folder foto sumber untuk diimpor")
    parser.add_argument("--task", choices=["fase", "penyakit"], help="Task target saat --import-dir")
    parser.add_argument("--label", type=str, help="Nama kelas target saat --import-dir")
    parser.add_argument("--limit", type=int, default=150, help="Maksimal foto yang diimpor (default 150, 0 = semua)")
    parser.add_argument("--train-all", action="store_true", help="Latih model fase & penyakit dari folder dataset/")
    parser.add_argument("--push-hf", action="store_true", help="Unggah dataset/ & models/ ke Hugging Face Dataset Repo")
    args = parser.parse_args()

    if args.init:
        init_folders()
    if args.import_dir:
        if not args.task or not args.label:
            raise SystemExit("Saat memakai --import-dir, sertakan --task dan --label.")
        import_folder(args.import_dir, args.task, args.label, args.limit)
    if args.train_all:
        train_all()
    if args.push_hf:
        push_to_hf()
    if not any([args.init, args.import_dir, args.train_all, args.push_hf]):
        parser.print_help()


if __name__ == "__main__":
    main()
