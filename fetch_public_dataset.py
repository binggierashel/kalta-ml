# -*- coding: utf-8 -*-
"""
Pengunduh dataset publik sementara (open-license) dari Wikimedia Commons API & iNaturalist API
untuk mengisi 5 kelas Fase Pertumbuhan Melon & 6 kelas Penyakit Daun Melon.

Semua foto adalah foto asli lapangan (bukan gambar buatan AI), di-resize rapi ke max 800px
JPEG di `dataset/<fase|penyakit>/<kelas>/`, lalu nantinya bisa terus ditambah foto asli
dari greenhouse Kalta Farm lewat aplikasi Flutter.

Jalankan:
    python fetch_public_dataset.py --per-class 30
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

from config import DATASET_DIR, IMG_EXT

UA = "KaltaFarmMelonDatasetBuilder/1.0 (https://github.com/kalta-farm; educational IoT project)"

# Sumber query per kelas:
#   - commons: kata kunci pencarian file gambar di Wikimedia Commons
#   - inat_taxa: nama ilmiah takson di iNaturalist (sangat akurat untuk patogen & fase tanaman!)
SOURCES: dict[str, dict[str, dict]] = {
    "fase": {
        "1_semai": {
            "commons": [
                "Cucumis melo seedling",
                "melon seedling cotyledon",
                "Cucumis sativus seedling sprout",
                "cantaloupe seedling",
            ],
            "inat_queries": [],
        },
        "2_vegetatif": {
            "commons": [
                "Cucumis melo plant leaves",
                "Cucumis melo vine greenhouse",
                "Cucumis melo habitus",
                "melon vine leaves",
            ],
            "inat_taxa": [],
        },
        "3_pembungaan": {
            "commons": [
                "Cucumis melo flower",
                "Cucumis melo blossom",
                "melon yellow flower",
            ],
            "inat_taxa": [],
        },
        "4_pembentukan_buah": {
            "commons": [
                "Cucumis melo young fruit",
                "Cucumis melo unripe fruit",
                "Cucumis melo fruit vine greenhouse",
                "immature melon fruit vine",
            ],
            "inat_taxa": [],
        },
        "5_siap_panen": {
            "commons": [
                "Cucumis melo cantaloupe fruit",
                "muskmelon netted melon",
                "rockmelon ripe fruit",
                "Cucumis melo reticulatus",
            ],
            "inat_taxa": [],
        },
    },
    "penyakit": {
        "sehat": {
            "commons": [
                "Cucumis melo leaf",
                "Cucumis melo foliage",
                "Cucumis melo blatt",
                "melon green leaf",
            ],
            "inat_taxa": [],
        },
        "embun_tepung": {
            "commons": [
                "Podosphaera xanthii",
                "powdery mildew cucurbit leaf",
                "powdery mildew melon cucumber leaf",
                "Erysiphe cichoracearum leaf",
            ],
            "inat_taxa": ["Podosphaera xanthii", "Golovinomyces cichoracearum"],
        },
        "embun_bulu": {
            "commons": [
                "Pseudoperonospora cubensis",
                "downy mildew cucurbit leaf",
                "downy mildew cucumber melon",
            ],
            "inat_taxa": ["Pseudoperonospora cubensis"],
        },
        "antraknosa": {
            "commons": [
                "Colletotrichum orbiculare",
                "anthracnose cucumber melon leaf",
                "Colletotrichum lagenarium",
                "anthracnose leaf spot cucurbit",
            ],
            "inat_taxa": ["Colletotrichum orbiculare", "Colletotrichum"],
        },
        "virus_mosaik": {
            "commons": [
                "Cucumber mosaic virus",
                "mosaic virus cucurbit leaf",
                "Zucchini yellow mosaic virus",
                "Watermelon mosaic virus",
            ],
            "inat_taxa": ["Cucumber mosaic virus"],
        },
        "gummy_stem_blight": {
            "commons": [
                "Didymella bryoniae",
                "Stagonosporopsis cucurbitacearum",
                "gummy stem blight melon",
                "Alternaria cucumerina leaf blight",
            ],
            "inat_taxa": ["Didymella bryoniae", "Stagonosporopsis cucurbitacearum"],
        },
    },
    "objek": {
        "bukan_melon": {
            "commons": [
                "Citrullus lanatus watermelon fruit",
                "watermelon striped green fruit",
                "sliced red watermelon fruit",
                "Cucumis sativus cucumber fruit",
                "Cucurbita pumpkin squash fruit",
                "green apple fruit Malus domestica",
                "Mangifera indica mango fruit",
                "Persea americana avocado fruit",
                "Citrus sinensis orange fruit",
                "Musa banana fruit bunch",
                "Solanum lycopersicum tomato fruit",
                "Durio zibethinus durian fruit",
                "potted cactus houseplant indoor",
                "office desk computer laptop room",
            ],
            "inat_taxa": [],
        },
    },
}


def _http_get_json(url: str, timeout: int = 20) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_image(url: str, timeout: int = 20) -> Image.Image | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "svg" in ctype or "html" in ctype:
            return None
        data = resp.read()
    if len(data) < 4000:
        return None
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if min(img.size) < 120:
        return None
    return img


def _search_commons_urls(query: str, limit: int = 25) -> list[str]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrnamespace": 6,  # File:
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": 640,
            "format": "json",
        }
    )
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    try:
        data = _http_get_json(url)
    except Exception:
        return []

    pages = (data.get("query") or {}).get("pages") or {}
    out: list[str] = []
    for page in pages.values():
        title = (page.get("title") or "").lower()
        if any(bad in title for bad in ("map", "diagram", "logo", "icon", "drawing", "illustration", "stamp", "botanical", "herbarium", "microscop", "spore")):
            continue
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        img_url = info.get("thumburl") or info.get("url")
        if img_url:
            out.append(img_url)
    return out


def _search_inat_urls(taxon_name: str, limit: int = 30) -> list[str]:
    params = urllib.parse.urlencode(
        {
            "taxon_name": taxon_name,
            "photos": "true",
            "per_page": limit,
            "order_by": "votes",
        }
    )
    url = f"https://api.inaturalist.org/v1/observations?{params}"
    try:
        data = _http_get_json(url)
    except Exception:
        return []

    out: list[str] = []
    for obs in data.get("results") or []:
        for ph in obs.get("photos") or []:
            u = ph.get("url") or ""
            if u:
                out.append(u.replace("square.", "medium."))
    return out


def fetch_class(task: str, label: str, spec: dict, target: int) -> int:
    dest = DATASET_DIR / task / label
    dest.mkdir(parents=True, exist_ok=True)
    existing = [f for f in dest.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXT]
    if len(existing) >= target:
        print(f"  [SKIP] {task}/{label}: sudah ada {len(existing)} foto.")
        return len(existing)

    candidate_urls: list[str] = []
    seen_urls: set[str] = set()

    for taxon in spec.get("inat_taxa", []):
        for u in _search_inat_urls(taxon, limit=target):
            if u not in seen_urls:
                seen_urls.add(u)
                candidate_urls.append(u)

    per_query_lists: list[list[str]] = []
    for q in spec.get("commons", []):
        per_query_lists.append(_search_commons_urls(q, limit=25))
    max_len = max((len(lst) for lst in per_query_lists), default=0)
    for i in range(max_len):
        for lst in per_query_lists:
            if i < len(lst) and lst[i] not in seen_urls:
                seen_urls.add(lst[i])
                candidate_urls.append(lst[i])

    saved_hashes: set[str] = set()
    for f in existing:
        try:
            saved_hashes.add(hashlib.md5(f.read_bytes()).hexdigest())
        except Exception:
            pass

    count = len(existing)
    for idx, url in enumerate(candidate_urls):
        if count >= target:
            break
        try:
            img = _download_image(url)
            if img is None:
                continue
            img.thumbnail((800, 800))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=88)
            raw = buf.getvalue()
            h = hashlib.md5(raw).hexdigest()
            if h in saved_hashes:
                continue
            saved_hashes.add(h)
            out_path = dest / f"pub_{label}_{count + 1:03d}.jpg"
            out_path.write_bytes(raw)
            count += 1
            time.sleep(0.12)
        except Exception:
            continue

    print(f"  [OK] {task}/{label}: {count}/{target} foto tersimpan.")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Unduh dataset publik sementara (Wikimedia + iNaturalist)")
    parser.add_argument("--per-class", type=int, default=25, help="Target foto per kelas (default 25)")
    parser.add_argument("--only-task", choices=["fase", "penyakit", "objek"], default=None)
    args = parser.parse_args()

    total = 0
    for task, classes in SOURCES.items():
        if args.only_task and task != args.only_task:
            continue
        target = args.per_class * 4 if task == "objek" and args.per_class <= 30 else args.per_class
        print(f"\n=== Mengunduh dataset publik: {task.upper()} (target {target} foto/kelas) ===", flush=True)
        for label, spec in classes.items():
            total += fetch_class(task, label, spec, target)
    print(f"\nTotal foto publik terkumpul: {total} foto di {DATASET_DIR}", flush=True)


if __name__ == "__main__":
    main()
