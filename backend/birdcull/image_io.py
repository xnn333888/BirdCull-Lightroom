"""Non-destructive image & RAW preview loader + EXIF metadata extractor."""

from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import RAW_EXTENSIONS

logger = logging.getLogger(__name__)


@dataclass
class PhotoData:
    """Loaded RGB preview image and minimal EXIF metadata (read-only)."""

    path: Path
    rgb: np.ndarray  # H x W x 3 uint8 RGB
    width: int
    height: int
    capture_timestamp: Optional[float] = None
    iso: Optional[int] = None
    camera_key: str = ""
    source_kind: str = "image"  # 'image', 'raw_thumb', 'raw_demosaic'
    dhash: int = 0
    # Precise mode only: full-resolution decode (embedded full-size JPEG / original image) used to
    # measure eye sharpness at native resolution. None in standard mode to keep memory low.
    full_rgb: Optional[np.ndarray] = None


def compute_dhash(rgb: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash for fast burst visual similarity checks."""
    img = Image.fromarray(rgb).convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    return int.from_bytes(np.packbits(diff.flatten()).tobytes(), "big")


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def extract_exif_info(path: Path) -> tuple[Optional[float], Optional[int], str]:
    """Read capture timestamp (with subsecond), ISO, and camera body identifier."""
    ts: Optional[float] = None
    iso: Optional[int] = None
    camera_parts: list[str] = []

    try:
        import exifread

        with path.open("rb") as f:
            tags = exifread.process_file(f, details=False)

        dt_tag = tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime")
        subsec_tag = tags.get("EXIF SubSecTimeOriginal") or tags.get("EXIF SubSecTime")
        if dt_tag:
            dt_str = str(dt_tag).strip()
            try:
                dt = datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S")
                frac = 0.0
                if subsec_tag:
                    sub_digits = "".join(ch for ch in str(subsec_tag) if ch.isdigit())
                    if sub_digits:
                        frac = float(f"0.{sub_digits}")
                ts = dt.timestamp() + frac
            except ValueError:
                pass

        iso_tag = tags.get("EXIF ISOSpeedRatings") or tags.get("EXIF PhotographicSensitivity")
        if iso_tag:
            try:
                raw_iso = str(iso_tag).strip().split()[0].strip("[],")
                iso = int(float(raw_iso))
            except ValueError:
                pass

        for key in ("Image Make", "Image Model"):
            val = tags.get(key)
            if val:
                camera_parts.append(str(val).strip())
    except Exception as exc:
        logger.debug("exifread fallback for %s: %s", path.name, exc)

    if ts is None:
        try:
            ts = os.path.getmtime(path)
        except OSError:
            ts = None

    return ts, iso, "|".join(camera_parts)


def _load_pil_rgb(path: Path, max_long_side: Optional[int] = 2048) -> tuple[np.ndarray, str]:
    with Image.open(path) as img:
        if max_long_side and img.format == "JPEG":
            # LibJPEG DCT-domain subsampling: 4x-8x faster decode on 45MP JPEGs
            img.draft("RGB", (max_long_side, max_long_side))
        img = ImageOps.exif_transpose(img)
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return rgb, "image"


def _load_raw_rgb(
    path: Path,
    min_thumb_long_side: int = 1200,
    max_long_side: Optional[int] = 2048,
) -> tuple[np.ndarray, str]:
    """Extract embedded JPEG from RAW with fast DCT subsampling; fall back to half-size demosaic."""
    import rawpy

    with rawpy.imread(str(path)) as raw:
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                with Image.open(io.BytesIO(thumb.data)) as img:
                    if max(img.size) >= min_thumb_long_side:
                        if max_long_side:
                            img.draft("RGB", (max_long_side, max_long_side))
                        img = ImageOps.exif_transpose(img)
                        return np.asarray(img.convert("RGB"), dtype=np.uint8), "raw_thumb"
            elif thumb.format == rawpy.ThumbFormat.BITMAP:
                arr = thumb.data
                if arr is not None and max(arr.shape[:2]) >= min_thumb_long_side:
                    return np.asarray(arr[:, :, :3], dtype=np.uint8), "raw_thumb"
        except Exception as exc:
            logger.debug("Embedded RAW thumb unavailable for %s: %s", path.name, exc)

        rgb = raw.postprocess(
            half_size=True,
            use_camera_wb=True,
            no_auto_bright=False,
            output_bps=8,
        )
        return np.asarray(rgb, dtype=np.uint8), "raw_demosaic"


def load_photo(path: str | Path, max_long_side: int = 2048, keep_full: bool = False) -> PhotoData:
    """Load an image or RAW file non-destructively into RGB numpy array + EXIF info.

    keep_full=True also keeps the full-resolution decode in `full_rgb` (precise mode). The
    analysis preview is still capped at `max_long_side`, so all calibrated scores stay comparable.
    """
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Photo not found: {p}")

    ts, iso, camera_key = extract_exif_info(p)
    decode_cap = None if keep_full else max_long_side
    if p.suffix.lower() in RAW_EXTENSIONS:
        rgb, source_kind = _load_raw_rgb(p, max_long_side=decode_cap)
    else:
        rgb, source_kind = _load_pil_rgb(p, max_long_side=decode_cap)
    full_rgb = rgb if keep_full else None

    # Cap huge images using fast multi-threaded cv2 INTER_AREA (much faster than PIL LANCZOS)
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if max_long_side and long_side > max_long_side:
        scale = max_long_side / float(long_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]

    return PhotoData(
        path=p,
        rgb=rgb,
        width=w,
        height=h,
        capture_timestamp=ts,
        iso=iso,
        camera_key=camera_key,
        source_kind=source_kind,
        dhash=compute_dhash(rgb),
        full_rgb=full_rgb,
    )
