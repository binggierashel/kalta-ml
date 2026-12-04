# -*- coding: utf-8 -*-
"""
Mode AI Siap Pakai (Zero-Shot) menggunakan OpenAI CLIP lokal (openai/clip-vit-base-patch32).
Mendukung:
1. Validasi objek kamera (apakah gambar benar tanaman/bibit/buah melon vs bukan tanaman).
2. Prediksi kondisi buah (bagus/busuk), penyakit daun, dan fase pertumbuhan (mulai pembibitan).
"""
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from info_melon import (
    CLIP_GATE_PROMPTS,
    CLIP_OBJEK_PROMPTS,
    CLIP_PROMPTS,
    JENIS_BUAH,
    nama_objek,
)

DEFAULT_CLIP_ID = "openai/clip-vit-base-patch32"


class ZeroShotMelonPredictor:
    """Prediktor zero-shot berbasis CLIP dengan rata-rata embedding multi-prompt per kelas."""

    def __init__(self, model_id: str = DEFAULT_CLIP_ID):
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Coba muat dari cache lokal dulu agar instan & bisa jalan offline di kebun
        try:
            self.processor = CLIPProcessor.from_pretrained(model_id, local_files_only=True)
            self.model = CLIPModel.from_pretrained(
                model_id, use_safetensors=False, local_files_only=True
            ).to(self.device)
        except Exception:
            self.processor = CLIPProcessor.from_pretrained(model_id)
            try:
                self.model = CLIPModel.from_pretrained(model_id, use_safetensors=False).to(self.device)
            except Exception:
                self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self._text_cache = {}
        for task, prompt_map in CLIP_PROMPTS.items():
            self._prepare_group(task, prompt_map)
        self._prepare_group("_gate", CLIP_GATE_PROMPTS)
        self._prepare_group("_objek", CLIP_OBJEK_PROMPTS)

    @torch.no_grad()
    def _prepare_group(self, name: str, prompt_map: dict):
        classes = list(prompt_map.keys())
        class_embs = []
        for cls in classes:
            prompts = prompt_map[cls]
            inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
            feats = self.model.get_text_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
            feats = feats / feats.norm(dim=-1, keepdim=True)
            mean_feat = feats.mean(dim=0)
            mean_feat = mean_feat / mean_feat.norm()
            class_embs.append(mean_feat)
        self._text_cache[name] = (classes, torch.stack(class_embs, dim=0))

    @torch.no_grad()
    def _encode_image(self, img: Image.Image, tta: bool = True) -> torch.Tensor:
        imgs = [img, img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)] if tta else [img]
        inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
        img_feats = self.model.get_image_features(**inputs)
        if not isinstance(img_feats, torch.Tensor):
            img_feats = img_feats.pooler_output if hasattr(img_feats, "pooler_output") else img_feats[0]
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        img_feat = img_feats.mean(dim=0, keepdim=True)
        return img_feat / img_feat.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def _score_group(self, group: str, img_feat: torch.Tensor):
        classes, text_embs = self._text_cache[group]
        scale = self.model.logit_scale.exp().clamp(max=100.0)
        logits = (scale * (img_feat @ text_embs.T))[0]
        probs = torch.softmax(logits, dim=0).cpu().tolist()
        return sorted(zip(classes, probs), key=lambda t: t[1], reverse=True)

    @torch.no_grad()
    def deteksi_objek(self, img: Image.Image, ambang_objek: float = 0.40) -> dict:
        """
        Identifikasi objek dari kamera secara menyeluruh:
        - Tanaman/bibit/daun/buah melon ('melon')
        - Buah lain seperti durian, semangka, mangga, pisang, apel, dll. ('buah_lain')
        - Tanaman non-melon ('tanaman_lain')
        - Bukan tanaman / bukan buah ('bukan_tanaman')
        """
        img_feat = self._encode_image(img, tta=False)
        scores = self._score_group("_objek", img_feat)
        prob_map = dict(scores)

        buah_lain_keys = [k for k in JENIS_BUAH if k != "melon"]
        skor_melon = float(prob_map.get("melon", 0.0) + prob_map.get("tanaman_melon", 0.0))
        skor_buah_lain = float(sum(prob_map.get(k, 0.0) for k in buah_lain_keys))
        skor_tanaman_lain = float(prob_map.get("tanaman_lain", 0.0))
        skor_bukan = float(prob_map.get("bukan_tanaman", 0.0))

        kategori_scores = {
            "melon": skor_melon,
            "buah_lain": skor_buah_lain,
            "tanaman_lain": skor_tanaman_lain,
            "bukan_tanaman": skor_bukan,
        }
        kategori = max(kategori_scores, key=kategori_scores.get)

        top_buah = sorted(
            ((k, float(prob_map.get(k, 0.0))) for k in JENIS_BUAH),
            key=lambda t: t[1],
            reverse=True,
        )[:5]

        if kategori == "melon" and skor_melon >= ambang_objek:
            objek_terdeteksi = (
                "melon"
                if prob_map.get("melon", 0.0) >= prob_map.get("tanaman_melon", 0.0)
                else "tanaman_melon"
            )
            skor_objek = skor_melon
        elif kategori == "buah_lain" and (top_buah[0][1] >= 0.12 or skor_buah_lain >= ambang_objek):
            objek_terdeteksi = max(buah_lain_keys, key=lambda k: prob_map.get(k, 0.0))
            skor_objek = float(prob_map.get(objek_terdeteksi, 0.0))
        elif kategori == "tanaman_lain" and skor_tanaman_lain >= 0.30:
            objek_terdeteksi = "tanaman_lain"
            skor_objek = skor_tanaman_lain
        else:
            # Jika skor melon kecil & bukan buah lain yang jelas, klasifikasikan sebagai bukan tanaman/buah
            if skor_melon >= ambang_objek:
                kategori = "melon"
                objek_terdeteksi = (
                    "melon"
                    if prob_map.get("melon", 0.0) >= prob_map.get("tanaman_melon", 0.0)
                    else "tanaman_melon"
                )
                skor_objek = skor_melon
            else:
                kategori = "bukan_tanaman"
                objek_terdeteksi = "bukan_tanaman"
                skor_objek = skor_bukan

        is_melon = bool(kategori == "melon" and skor_melon >= ambang_objek)
        return {
            "is_tanaman": is_melon,
            "is_melon": is_melon,
            "kategori": kategori,
            "objek_terdeteksi": objek_terdeteksi,
            "nama_objek": nama_objek(objek_terdeteksi),
            "skor_objek": skor_objek,
            "skor_tanaman": skor_melon,
            "skor_melon": skor_melon,
            "skor_buah_lain": skor_buah_lain,
            "skor_tanaman_lain": skor_tanaman_lain,
            "skor_bukan": skor_bukan,
            "top_buah": top_buah,
            "top_prediksi": scores[:5],
        }

    @torch.no_grad()
    def validasi_tanaman(self, img: Image.Image, ambang_objek: float = 0.40) -> dict:
        """
        Cek apakah gambar berisi tanaman/buah melon, buah lain, tanaman lain, atau bukan tanaman.
        """
        return self.deteksi_objek(img, ambang_objek=ambang_objek)

    @torch.no_grad()
    def predict_kondisi_buah(self, img: Image.Image, fruit_key: str = "melon", tta: bool = True):
        """Prediksi kondisi buah (bagus/busuk) untuk melon maupun buah lain secara umum."""
        if fruit_key in ("melon", "tanaman_melon"):
            return self.predict("buah", img, tta=tta)

        group_name = f"_buah_{fruit_key}"
        if group_name not in self._text_cache:
            fruit_en = JENIS_BUAH.get(fruit_key, {}).get("en", "fruit")
            self._prepare_group(
                group_name,
                {
                    "buah_bagus": [
                        f"a photo of a fresh healthy {fruit_en} with clean intact skin in good condition",
                        f"a good quality ripe {fruit_en} ready to eat with no rot or mold",
                    ],
                    "buah_busuk": [
                        f"a photo of a rotten decaying {fruit_en} with dark brown soft rot spots",
                        f"a spoiled moldy {fruit_en} covered in mold, bruising, or fungal decay",
                    ],
                },
            )
        img_feat = self._encode_image(img, tta=tta)
        return self._score_group(group_name, img_feat)

    @torch.no_grad()
    def predict(self, task: str, img: Image.Image, tta: bool = True):
        """Return list [(kelas, probabilitas)] terurut dari yang paling yakin."""
        if task not in self._text_cache:
            raise ValueError(f"Task '{task}' tidak didukung oleh zero-shot.")
        img_feat = self._encode_image(img, tta=tta)
        return self._score_group(task, img_feat)
