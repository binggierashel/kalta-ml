# -*- coding: utf-8 -*-
"""Konfigurasi path & utilitas gambar (tanpa dependensi torch)."""
import os
from pathlib import Path

from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
# Folder model bisa diganti lewat environment variable MELON_MODEL_DIR (opsional)
MODEL_DIR = Path(os.environ.get("MELON_MODEL_DIR", BASE_DIR / "models"))
DATASET_DIR = BASE_DIR / "dataset"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def model_path(task: str) -> Path:
    return MODEL_DIR / f"model_{task}.pt"


def load_image(src) -> Image.Image:
    """Buka gambar dari path / file-like, perbaiki rotasi EXIF (foto HP), ubah ke RGB."""
    img = Image.open(src)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")
