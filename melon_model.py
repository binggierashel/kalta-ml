# -*- coding: utf-8 -*-
"""
Modul model bersama untuk training (train.py) dan aplikasi (app_melon.py).
Arsitektur: transfer learning CNN ringan (MobileNetV3 / EfficientNet-B0) dari torchvision.
"""
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from config import BASE_DIR, DATASET_DIR, IMG_EXT, MODEL_DIR, load_image, model_path  # noqa: F401

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

ARCHS = ["mobilenet_v3_large", "efficientnet_b0", "mobilenet_v3_small"]


def build_model(arch: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """Bangun backbone + ganti layer klasifikasi terakhir sesuai jumlah kelas."""
    if arch == "mobilenet_v3_large":
        w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif arch == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Arsitektur tidak dikenal: {arch}. Pilihan: {ARCHS}")
    return m


def head_parameters(model: nn.Module):
    """Parameter layer klasifikasi (dipakai saat backbone dibekukan)."""
    return model.classifier.parameters()


def eval_transform(img_size: int = 224):
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(img_size: int = 224, task: str = "penyakit"):
    aug = [
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
    ]
    if task == "penyakit":  # daun boleh dibalik vertikal; tanaman utuh tidak
        aug.append(transforms.RandomVerticalFlip())
    aug += [
        transforms.RandomRotation(20),
        # hue kecil saja: warna (kuning/putih/cokelat) adalah petunjuk penyakit
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(aug)


class MelonPredictor:
    """Memuat model terlatih dan memprediksi satu gambar."""

    def __init__(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.task = ckpt["task"]
        self.arch = ckpt["arch"]
        self.classes = ckpt["classes"]
        self.img_size = ckpt.get("img_size", 224)
        self.metrics = ckpt.get("metrics", {})
        self.model = build_model(self.arch, len(self.classes), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.tf = eval_transform(self.img_size)

    @torch.no_grad()
    def predict(self, img: Image.Image, tta: bool = True):
        """Return list [(kelas, probabilitas)] terurut dari yang paling yakin."""
        x = self.tf(img).unsqueeze(0)
        logits = self.model(x)
        if tta:  # test-time augmentation: rata-rata dengan versi cermin
            logits = (logits + self.model(torch.flip(x, dims=[3]))) / 2
        probs = torch.softmax(logits, dim=1)[0].tolist()
        return sorted(zip(self.classes, probs), key=lambda t: t[1], reverse=True)
