"""Model download and verification helpers (all cached inside project dir)."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

from .config import (
    DEFAULT_FLIGHT_MODEL,
    DEFAULT_KEYPOINT_MODEL,
    DEFAULT_VLM_MODEL,
    DEFAULT_YOLO_MODEL,
    FLIGHT_MODEL_FILENAME,
    FLIGHT_MODEL_SHA256,
    HF_CACHE_DIR,
    KEYPOINT_MODEL_FILENAME,
    KEYPOINT_MODEL_REPO,
    KEYPOINT_MODEL_SHA256,
    MODELS_DIR,
    PROJECT_DIR,
)

logger = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_yolo_model(target: Path = DEFAULT_YOLO_MODEL) -> Path:
    """Ensure yolo11l-seg.pt exists in project models/ directory."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 10_000_000:
        return target

    ref_model = PROJECT_DIR / "references" / "SuperPicky" / "models" / "yolo11l-seg.pt"
    if ref_model.exists():
        logger.info("Copying yolo11l-seg.pt from references/SuperPicky/models ...")
        shutil.copy2(ref_model, target)
        return target

    from huggingface_hub import hf_hub_download

    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    downloaded = hf_hub_download(
        repo_id="Ultralytics/YOLO11",
        filename="yolo11l-seg.pt",
        local_dir=str(MODELS_DIR),
    )
    return Path(downloaded)


def _download_superpicky_weight(
    filename: str,
    expected_sha256: str,
    target: Path,
    endpoint: Optional[str] = None,
) -> Optional[Path]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(target) == expected_sha256:
            return target
        logger.warning("Existing %s checksum mismatch; re-downloading.", filename)

    from huggingface_hub import hf_hub_download

    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    endpoints = [endpoint] if endpoint else [
        os.environ.get("HF_ENDPOINT"),
        "https://huggingface.co",
        "https://hf-mirror.com",
    ]
    seen = set()
    for ep in endpoints:
        if not ep or ep in seen:
            continue
        seen.add(ep)
        try:
            logger.info("Downloading %s from %s ...", filename, ep)
            downloaded = hf_hub_download(
                repo_id=KEYPOINT_MODEL_REPO,
                filename=filename,
                local_dir=str(MODELS_DIR),
                endpoint=ep,
            )
            p = Path(downloaded)
            if p.exists() and sha256_file(p) == expected_sha256:
                logger.info("Model verified: %s", p)
                return p
            logger.warning("Downloaded %s failed sha256 verification.", filename)
        except Exception as exc:
            logger.warning("Download from %s failed: %s", ep, exc)
    return None


def ensure_keypoint_model(
    target: Path = DEFAULT_KEYPOINT_MODEL,
    endpoint: Optional[str] = None,
) -> Optional[Path]:
    """Download CUB-200 bird eye/beak keypoint ResNet50 weights if missing."""
    return _download_superpicky_weight(
        KEYPOINT_MODEL_FILENAME, KEYPOINT_MODEL_SHA256, target, endpoint=endpoint
    )


def ensure_flight_model(
    target: Path = DEFAULT_FLIGHT_MODEL,
    endpoint: Optional[str] = None,
) -> Optional[Path]:
    """Download SuperFlier EfficientNet-B3 bird-in-flight weights if missing."""
    return _download_superpicky_weight(
        FLIGHT_MODEL_FILENAME, FLIGHT_MODEL_SHA256, target, endpoint=endpoint
    )


def ensure_vlm_model(model_id: str = DEFAULT_VLM_MODEL, endpoint: Optional[str] = None) -> Path:
    """Pre-download MLX-VLM snapshot into project HF cache."""
    from huggingface_hub import snapshot_download

    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)

    endpoints = [endpoint] if endpoint else [
        os.environ.get("HF_ENDPOINT"),
        "https://huggingface.co",
        "https://hf-mirror.com",
    ]
    seen = set()
    last_err: Optional[Exception] = None
    for ep in endpoints:
        if not ep or ep in seen:
            continue
        seen.add(ep)
        try:
            logger.info("Caching VLM model %s via %s ...", model_id, ep)
            local_path = snapshot_download(
                repo_id=model_id,
                cache_dir=str(HF_CACHE_DIR / "hub"),
                endpoint=ep,
            )
            return Path(local_path)
        except Exception as exc:
            logger.warning("VLM download via %s failed: %s", ep, exc)
            last_err = exc
    raise RuntimeError(f"Failed to download VLM model {model_id}: {last_err}")
