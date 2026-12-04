# -*- coding: utf-8 -*-
"""
Prediktor AI Siap Pakai menggunakan Google Gemini Vision API (google-genai >= 3.5.0).
Menggantikan CLIP + PyTorch lokal agar server super ringan (< 200 MB RAM, bisa jalan
di Render.com Free Tier) dan lebih akurat untuk fase pertumbuhan & penyakit daun melon.

Environment variables:
  - GEMINI_API_KEY : API key dari Google AI Studio (https://aistudio.google.com/apikey)
  - GEMINI_MODEL   : opsional, default 'gemini-4-hydrogen'
"""
from __future__ import annotations

import base64
import io
import os
from typing import Literal, Optional

from PIL import Image
from pydantic import BaseModel, Field

from info_melon import FASE, PENYAKIT

DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"


class _ScoreEntry(BaseModel):
    key: str = Field(description="Exact class key from the allowed list.")
    probability: float = Field(ge=0.0, le=1.0, description="Probability between 0.0 and 1.0.")


class _MelonVisionSchema(BaseModel):
    is_melon: bool = Field(
        description="True if the image clearly shows a melon plant, seedling, leaf, flower, vine, or melon fruit."
    )
    category: Literal["melon", "buah_lain", "tanaman_lain", "bukan_tanaman"] = Field(
        description="Object category detected in the image."
    )
    detected_name: str = Field(
        description="Short Indonesian label with emoji for the main object seen, e.g. '🌱 Tanaman Melon', '🍈 Buah Melon', '❌ Bukan Tanaman'."
    )
    melon_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence (0.0 to 1.0) that the object belongs to a melon plant or fruit.",
    )
    visual_note: str = Field(
        default="",
        description="Brief 1-sentence Indonesian visual observation of what is visible in the photo.",
    )
    fase_scores: Optional[list[_ScoreEntry]] = Field(
        default=None,
        description="Probability distribution across all 5 growth phase keys (sums to ~1.0) when growth phase analysis is requested.",
    )
    penyakit_scores: Optional[list[_ScoreEntry]] = Field(
        default=None,
        description="Probability distribution across all 6 leaf disease keys (sums to ~1.0) when leaf disease analysis is requested.",
    )


def is_gemini_configured() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def _image_to_jpeg_b64(img: Image.Image, max_side: int = 1024) -> str:
    copy_img = img.convert("RGB").copy()
    copy_img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    copy_img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _normalize_scores(entries: Optional[list[_ScoreEntry]], allowed_keys: list[str]) -> list[tuple[str, float]]:
    score_map = {k: 0.0 for k in allowed_keys}
    if entries:
        for e in entries:
            if e.key in score_map:
                score_map[e.key] = max(0.0, float(e.probability))
    total = sum(score_map.values())
    if total <= 0.0:
        uniform = 1.0 / max(1, len(allowed_keys))
        score_map = {k: uniform for k in allowed_keys}
    else:
        score_map = {k: v / total for k, v in score_map.items()}
    return sorted(score_map.items(), key=lambda t: t[1], reverse=True)


def _build_prompt(tasks: list[str], validate_object: bool) -> str:
    lines = [
        "Anda adalah ahli agronomi melon hidroponik greenhouse di Indonesia.",
        "Analisis foto yang diberikan secara teliti dan objektif.",
    ]
    if validate_object:
        lines.append(
            "1. Validasi objek: tentukan apakah foto benar berisi tanaman/bibit/daun/bunga/buah melon "
            "(is_melon=true, category='melon') atau bukan melon ('buah_lain', 'tanaman_lain', atau 'bukan_tanaman')."
        )
    else:
        lines.append(
            "1. Anggap foto adalah tanaman/daun melon (set is_melon=true, category='melon', melon_score=0.95)."
        )

    if "fase" in tasks:
        fase_desc = "\n".join(
            f"   - {k}: {v['nama']} ({v['hst'][0]}-{v['hst'][1]} HST) — {v['ciri']}"
            for k, v in FASE.items()
        )
        lines.append(
            "2. Untuk 'fase_scores', berikan probabilitas (total ~1.0) untuk SEMUA 5 key berikut:\n"
            f"{fase_desc}"
        )

    if "penyakit" in tasks:
        penyakit_desc = "\n".join(
            f"   - {k}: {v['nama']} — {v['gejala']}"
            for k, v in PENYAKIT.items()
        )
        lines.append(
            "3. Untuk 'penyakit_scores', berikan probabilitas (total ~1.0) untuk SEMUA 6 key berikut:\n"
            f"{penyakit_desc}"
        )

    lines.append(
        "Kembalikan HANYA JSON valid sesuai schema. Gunakan key kelas persis seperti daftar di atas."
    )
    return "\n\n".join(lines)


class GeminiMelonPredictor:
    """Prediktor multimodal berbasis Google Gemini API (Interactions API)."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            raise RuntimeError(
                "GEMINI_API_KEY belum diatur. Buat API key gratis di https://aistudio.google.com/apikey "
                "lalu set environment variable GEMINI_API_KEY."
            )
        from google import genai

        self.model = (model or DEFAULT_GEMINI_MODEL).strip()
        self.client = genai.Client(api_key=key)

    def analyze(
        self,
        img: Image.Image,
        tasks: list[str],
        validate_object: bool = True,
    ) -> dict:
        image_b64 = _image_to_jpeg_b64(img)
        prompt = _build_prompt(tasks, validate_object)

        interaction = self.client.interactions.create(
            model=self.model,
            input=[
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "data": image_b64,
                    "mime_type": "image/jpeg",
                },
            ],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": _MelonVisionSchema.model_json_schema(),
            },
            store=False,
        )

        raw_text = interaction.output_text
        if not raw_text:
            raise RuntimeError("Gemini API mengembalikan respons kosong.")

        parsed = _MelonVisionSchema.model_validate_json(raw_text)

        gate = {
            "is_tanaman": bool(parsed.is_melon) if validate_object else True,
            "is_melon": bool(parsed.is_melon) if validate_object else True,
            "kategori": parsed.category if validate_object else "melon",
            "objek_terdeteksi": "tanaman_melon" if parsed.is_melon else parsed.category,
            "nama_objek": parsed.detected_name or "🌱 Tanaman Melon",
            "skor_objek": float(parsed.melon_score) if parsed.is_melon else float(1.0 - parsed.melon_score),
            "skor_tanaman": float(parsed.melon_score) if validate_object else 1.0,
        }

        predictions: dict[str, list[tuple[str, float]]] = {}
        if "fase" in tasks:
            predictions["fase"] = _normalize_scores(parsed.fase_scores, list(FASE.keys()))
        if "penyakit" in tasks:
            predictions["penyakit"] = _normalize_scores(parsed.penyakit_scores, list(PENYAKIT.keys()))

        return {
            "gate": gate,
            "predictions": predictions,
            "visual_note": parsed.visual_note,
            "model": self.model,
        }
