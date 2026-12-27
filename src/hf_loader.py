"""Download and cache cheminformatics models and FDA RAG index from Hugging Face Hub."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
from huggingface_hub import hf_hub_download


DEFAULT_CACHE_DIR = Path("artifacts_cache")
REQUIRED_FILES = [
    "esol_xgb.joblib",
    "tox21_xgb.joblib",
    "model_metadata.json",
    "fda_chunks.json",
    "fda_tfidf_index.joblib",
]


def load_all_artifacts(
    repo_id: str | None = None,
    hf_token: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    repo = (repo_id or os.getenv("HF_REPO_ID", "")).strip()
    token = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None

    local_dir = Path("models")
    if not repo and all((local_dir / f).exists() for f in REQUIRED_FILES):
        return _load_from_folder(local_dir, source="local")

    if not repo:
        return {"ready": False, "source": "unavailable", "error": "Set HF_REPO_ID in sidebar or Secrets."}

    cache_dir.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_FILES:
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            token=token,
            local_dir=str(cache_dir),
        )
    return _load_from_folder(cache_dir, source=f"hf://{repo}")


def _load_from_folder(folder: Path, source: str) -> dict[str, Any]:
    return {
        "ready": True,
        "source": source,
        "esol_model": joblib.load(folder / "esol_xgb.joblib"),
        "tox21_model": joblib.load(folder / "tox21_xgb.joblib"),
        "metadata": json.loads((folder / "model_metadata.json").read_text(encoding="utf-8")),
        "fda_chunks": json.loads((folder / "fda_chunks.json").read_text(encoding="utf-8")),
        "fda_index": joblib.load(folder / "fda_tfidf_index.joblib"),
    }
