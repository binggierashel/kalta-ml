# -*- coding: utf-8 -*-
"""
Sinkronisasi opsional folder `dataset/` dan `models/` ke Hugging Face Dataset Repo.
Berguna saat API di-deploy ke Hugging Face Spaces (gratis) agar foto dataset kebun
dan model `.pt` hasil training tidak hilang ketika Space restart atau rebuild.

Aktifkan dengan mengatur Environment Variables / Secrets di HF Space:
  - HF_DATASET_REPO : contoh "username/kalta-farm-melon-dataset"
  - HF_TOKEN        : Hugging Face Access Token dengan izin Write
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from config import DATASET_DIR, MODEL_DIR

_sync_lock = threading.Lock()


def get_hf_sync_config() -> tuple[str, str]:
    repo_id = os.environ.get("HF_DATASET_REPO", "").strip()
    token = os.environ.get("HF_TOKEN", "").strip()
    return repo_id, token


def is_hf_sync_enabled() -> bool:
    repo_id, token = get_hf_sync_config()
    return bool(repo_id and token)


def _ensure_repo(api, repo_id: str, token: str) -> None:
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        token=token,
        private=True,
        exist_ok=True,
    )


def restore_from_hf_hub() -> dict:
    """Unduh backup `dataset/` dan `models/` dari HF Dataset Repo saat startup."""
    repo_id, token = get_hf_sync_config()
    if not repo_id or not token:
        return {"enabled": False, "restored": False, "message": "HF sync nonaktif."}

    try:
        from huggingface_hub import HfApi, snapshot_download

        api = HfApi(token=token)
        _ensure_repo(api, repo_id, token)

        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        # Unduh hanya folder dataset/* dan models/* langsung ke BASE_DIR
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            token=token,
            local_dir=str(DATASET_DIR.parent),
            allow_patterns=["dataset/**", "models/**"],
        )
        return {
            "enabled": True,
            "restored": True,
            "repo_id": repo_id,
            "message": f"Sinkronisasi awal dari {repo_id} berhasil.",
        }
    except Exception as exc:
        return {
            "enabled": True,
            "restored": False,
            "repo_id": repo_id,
            "message": f"Restore dari {repo_id} dilewati: {exc}",
        }


def upload_files_async(local_paths: list[Path], commit_message: str) -> None:
    """Unggah file dataset/model baru ke HF Dataset Repo di background thread."""
    repo_id, token = get_hf_sync_config()
    if not repo_id or not token or not local_paths:
        return

    base_dir = DATASET_DIR.parent.resolve()
    paths_copy = [Path(p).resolve() for p in local_paths if Path(p).exists()]
    if not paths_copy:
        return

    def _worker():
        with _sync_lock:
            try:
                from huggingface_hub import HfApi

                api = HfApi(token=token)
                _ensure_repo(api, repo_id, token)
                for p in paths_copy:
                    try:
                        rel = p.relative_to(base_dir).as_posix()
                    except ValueError:
                        continue
                    api.upload_file(
                        path_or_fileobj=str(p),
                        path_in_repo=rel,
                        repo_id=repo_id,
                        repo_type="dataset",
                        token=token,
                        commit_message=commit_message,
                    )
            except Exception as exc:
                print(f"[hf_sync] Gagal sinkronisasi ke {repo_id}: {exc}", flush=True)

    threading.Thread(target=_worker, daemon=True).start()
