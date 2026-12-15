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
    DEFAULT_SPECIES_MODEL,
    GGUF_VLM_DIR,
    GGUF_VLM_MMPROJ_FILENAME,
    GGUF_VLM_MMPROJ_SHA256,
    GGUF_VLM_MODEL_FILENAME,
    GGUF_VLM_MODEL_SHA256,
    GGUF_VLM_REPO,
    SPECIES_MODEL_SHA256,
    SPECIES_SOURCE_FILENAME,
    SPECIES_SOURCE_REPO,
    SPECIES_SOURCE_REVISION,
    SPECIES_SOURCE_SHA256,
    YOLO_MODEL_SHA256,
)

logger = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_yolo_model(
    target: Path = DEFAULT_YOLO_MODEL, endpoint: Optional[str] = None
) -> Path:
    """Ensure yolo11l-seg.pt exists in project models/ directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and sha256_file(target) == YOLO_MODEL_SHA256:
        return target

    ref_model = PROJECT_DIR / "references" / "SuperPicky" / "models" / target.name
    if ref_model.is_file() and sha256_file(ref_model) == YOLO_MODEL_SHA256:
        shutil.copy2(ref_model, target)
        return target

    downloaded = _download_verified_weight(
        "Ultralytics/YOLO11", DEFAULT_YOLO_MODEL.name, YOLO_MODEL_SHA256, target, endpoint
    )
    if downloaded is None:
        raise RuntimeError("无法下载或校验 YOLO 模型。请检查网络后重试。")
    return downloaded


def _download_verified_weight(
    repository: str,
    filename: str,
    expected_sha256: str,
    target: Path,
    endpoint: Optional[str] = None,
    revision: Optional[str] = None,
) -> Optional[Path]:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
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
                repo_id=repository,
                filename=filename,
                local_dir=str(target.parent),
                endpoint=ep,
                revision=revision,
                force_download=(target.parent / filename).exists(),
            )
            p = Path(downloaded)
            if p.exists() and sha256_file(p) == expected_sha256:
                if p != target:
                    shutil.copy2(p, target)
                logger.info("Model verified: %s", target)
                return target
            logger.warning("Downloaded %s failed sha256 verification.", filename)
        except Exception as exc:
            logger.warning("Download from %s failed: %s", ep, exc)
    return None


def ensure_species_model(
    target: Path = DEFAULT_SPECIES_MODEL,
    endpoint: Optional[str] = None,
) -> Optional[Path]:
    """Download BioCLIP 2 (pinned revision, sha256-verified) and keep only its fp16 image tower."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and sha256_file(target) == SPECIES_MODEL_SHA256:
        return target

    staging = MODELS_DIR / ".cache" / "bioclip-2"
    source = _download_verified_weight(
        SPECIES_SOURCE_REPO,
        SPECIES_SOURCE_FILENAME,
        SPECIES_SOURCE_SHA256,
        staging / SPECIES_SOURCE_FILENAME,
        endpoint,
        revision=SPECIES_SOURCE_REVISION,
    )
    if source is None:
        return None

    from .species_id import export_visual_fp16

    logger.info("Extracting BioCLIP 2 image tower (fp16) ...")
    export_visual_fp16(source, target)
    shutil.rmtree(staging, ignore_errors=True)  # drop the 1.7 GB full checkpoint
    if sha256_file(target) != SPECIES_MODEL_SHA256:
        logger.warning("Converted species model failed sha256 verification.")
        target.unlink(missing_ok=True)
        return None
    return target


def ensure_keypoint_model(
    target: Path = DEFAULT_KEYPOINT_MODEL,
    endpoint: Optional[str] = None,
) -> Optional[Path]:
    """Download CUB-200 bird eye/beak keypoint ResNet50 weights if missing."""
    return _download_verified_weight(
        KEYPOINT_MODEL_REPO, KEYPOINT_MODEL_FILENAME, KEYPOINT_MODEL_SHA256, target, endpoint=endpoint
    )


def ensure_flight_model(
    target: Path = DEFAULT_FLIGHT_MODEL,
    endpoint: Optional[str] = None,
) -> Optional[Path]:
    """Download SuperFlier EfficientNet-B3 bird-in-flight weights if missing."""
    return _download_verified_weight(
        KEYPOINT_MODEL_REPO, FLIGHT_MODEL_FILENAME, FLIGHT_MODEL_SHA256, target, endpoint=endpoint
    )


def ensure_gguf_vlm_model(endpoint: Optional[str] = None) -> tuple[Path, Path]:
    """Download (once) and verify the Qwen2.5-VL GGUF weights for the llama.cpp backend.

    Returns (model, mmproj). Tries huggingface.co, then hf-mirror.com.
    """
    paths = []
    for filename, checksum in (
        (GGUF_VLM_MODEL_FILENAME, GGUF_VLM_MODEL_SHA256),
        (GGUF_VLM_MMPROJ_FILENAME, GGUF_VLM_MMPROJ_SHA256),
    ):
        got = _download_verified_weight(
            GGUF_VLM_REPO, filename, checksum, GGUF_VLM_DIR / filename, endpoint=endpoint
        )
        if got is None:
            raise RuntimeError(
                f"无法下载或校验深度精评模型 {filename}（约 6 GB），请检查网络后重试。"
            )
        paths.append(got)
    return paths[0], paths[1]


def gguf_vlm_model_present() -> bool:
    return (GGUF_VLM_DIR / GGUF_VLM_MODEL_FILENAME).is_file() and (
        GGUF_VLM_DIR / GGUF_VLM_MMPROJ_FILENAME
    ).is_file()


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
