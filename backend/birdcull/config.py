"""Configuration and data schemas for BirdCull."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import List, Literal, Optional
from pydantic import BaseModel, Field

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BIRDCULL_DATA_DIR", PROJECT_DIR)).expanduser().resolve()
MODELS_DIR = DATA_DIR / "models"
CACHE_DIR = DATA_DIR / "cache"
HF_CACHE_DIR = CACHE_DIR / "huggingface"

# Deep AI review runs Qwen2.5-VL locally through one of two backends:
#   "mlx"   - Apple Silicon Macs (mlx-vlm, Metal).
#   "llama" - the Windows NVIDIA edition, which bundles a CUDA build of llama.cpp's
#             llama-server in DATA_DIR/llama (BIRDCULL_LLAMA_SERVER overrides the path).
LLAMA_SERVER_EXE = Path(
    os.environ.get(
        "BIRDCULL_LLAMA_SERVER",
        DATA_DIR / "llama" / ("llama-server.exe" if sys.platform == "win32" else "llama-server"),
    )
)


def detect_deep_backend() -> Optional[str]:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mlx"
    if LLAMA_SERVER_EXE.is_file():
        return "llama"
    return None


DEEP_BACKEND = detect_deep_backend()
DEEP_MODE_SUPPORTED = DEEP_BACKEND is not None
DEEP_UNSUPPORTED_MESSAGE = (
    "这个版本不含深度 AI 精评（需要 Apple 芯片的 Mac，或 Windows NVIDIA 显卡版），"
    "请选择标准或精细筛片。"
)

# Keep HuggingFace & Ultralytics caches inside the project directory by default
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "ultralytics"))

DEFAULT_YOLO_MODEL = MODELS_DIR / "yolo11l-seg.pt"
YOLO_MODEL_SHA256 = "cabe90049795dfc9a370b7934d6dec7f6b9e44a20e573b0ff81b7e205512c872"
DEFAULT_KEYPOINT_MODEL = MODELS_DIR / "cub200_keypoint_resnet50_slim.pth"
DEFAULT_FLIGHT_MODEL = MODELS_DIR / "superFlier_efficientnet.pth"
DEFAULT_VLM_MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
FAST_VLM_MODEL = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"

# llama.cpp backend: the same Qwen2.5-VL-7B at 4-bit (Q4_K_M), with its f16 vision
# encoder. About 5.8 GB on disk and ~6.5 GB of VRAM, so it fits 8 GB cards.
# Checksums are the Hugging Face LFS sha256 of each file.
GGUF_VLM_REPO = "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF"
GGUF_VLM_DIR = MODELS_DIR / "qwen2.5-vl-7b-gguf"
GGUF_VLM_MODEL_FILENAME = "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
GGUF_VLM_MODEL_SHA256 = "9258bf05b12686d097ff3b6b18d968ab393649780aa2b3cd67fec43d50554392"
GGUF_VLM_MMPROJ_FILENAME = "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf"
GGUF_VLM_MMPROJ_SHA256 = "c24a7f5fcfc68286f0a217023b6738e73bea4f11787a43e8238d4bb1b8604cde"
GGUF_VLM_LABEL = "Qwen2.5-VL-7B-Instruct Q4_K_M (llama.cpp)"

KEYPOINT_MODEL_REPO = "jamesphotography/SuperPicky-models"
KEYPOINT_MODEL_FILENAME = "cub200_keypoint_resnet50_slim.pth"
KEYPOINT_MODEL_SHA256 = "25bee11a4846e9065185bf22512e0ce4f81a62da79aece8f1683209f375904a6"

FLIGHT_MODEL_FILENAME = "superFlier_efficientnet.pth"
FLIGHT_MODEL_SHA256 = "cf2d5bd10fff0af83fbf57fe365221339152aedd712c4bbbb5b757f2838451a7"

# BioCLIP 2 (MIT) species identification: source checkpoint is verified, then only its image tower
# is kept as fp16 (`bioclip2_visual_fp16.safetensors`, ~0.6 GB).
SPECIES_SOURCE_REPO = "imageomics/bioclip-2"
SPECIES_SOURCE_REVISION = "2957b322090f9cb17ae72c71981c7218a28d81e0"
SPECIES_SOURCE_FILENAME = "open_clip_model.safetensors"
SPECIES_SOURCE_SHA256 = "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef"
DEFAULT_SPECIES_MODEL = MODELS_DIR / "bioclip2_visual_fp16.safetensors"
SPECIES_MODEL_SHA256 = "976ce81dee2bae3652a2d724eccf7a00b97d2a0e265988f99241d87113077d17"

RAW_EXTENSIONS = {
    ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".srf", ".sr2",
    ".raf", ".orf", ".rw2", ".dng", ".pef", ".srw", ".iiq", ".3fr",
}
IMAGE_EXTENSIONS = RAW_EXTENSIONS | {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic"}


class CullConfig(BaseModel):
    """Runtime options for a culling batch."""

    mode: Literal["standard", "precise", "deep", "fast", "full"] = Field(
        default="standard",
        description=(
            "standard (default, ~0.2s/photo): YOLO11 + Eye Keypoints (sharpness & front-facing) "
            "+ SuperFlier (flight) + Mask Bokeh/Framing; "
            "precise (~0.3-0.5s/photo): standard + two-scale/tiled detection, mirrored keypoints and "
            "full-resolution eye detail used to pick the sharpest frame in each burst; "
            "deep/full: also runs local MLX Qwen2.5-VL on top candidates (~20s/photo, best for <=30 finalists); "
            "fast: alias for standard"
        ),
    )
    vlm_model: str = Field(default=DEFAULT_VLM_MODEL)
    burst_gap_seconds: float = Field(default=3.0, ge=0.0, le=30.0)
    burst_top_k: int = Field(default=1, ge=1, le=10)
    max_vlm_per_burst: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Max sharpest frames per burst sent into Stage 2 VLM to keep large bursts fast",
    )
    prefer_front_facing: bool = Field(
        default=True,
        description="Give extra ranking boost when bird faces camera with clear eye contact",
    )
    stage1_min_sharpness_for_vlm: float = Field(
        default=260.0,
        description="Normalized head sharpness (0-1000) required to pass into Stage 2 VLM",
    )
    bird_conf_threshold: float = Field(default=0.18, ge=0.05, le=0.95)
    write_xmp: bool = Field(default=False, description="Write non-destructive .xmp sidecars")
    identify_species: bool = Field(
        default=True,
        description="Identify bird species (China list, BioCLIP 2) once per burst and add a species keyword",
    )


class Stage1Result(BaseModel):
    """Output of Stage 1 fast detection & sharpness measurement."""

    bird_detected: bool = False
    bird_confidence: float = 0.0
    bird_count: int = 0
    bird_area_ratio: float = 0.0
    bbox: Optional[List[int]] = None  # [x1, y1, x2, y2] on loaded preview
    head_bbox: Optional[List[int]] = None
    left_eye_vis: float = 0.0
    right_eye_vis: float = 0.0
    beak_vis: float = 0.0
    visible_eye: Optional[str] = None  # 'left', 'right', 'both', None
    raw_head_sharpness: float = 0.0  # 0-1000 before ISO factor
    iso_factor: float = 1.0
    head_sharpness: float = 0.0      # 0-1000 after ISO factor
    sharpness_tier: str = "无主体"     # 眼部极锐 / 主体清晰 / 轻微偏软 / 模糊 / 无主体
    detail_sharpness: float = 0.0     # Precise mode: full-res eye detail (relative, compare within a burst)
    head_angle_fast: str = "未评估"    # Fast keypoint geometry: 正面直视 / 侧脸有眼神 / 背影或无眼
    is_flying: bool = False          # SuperFlier EfficientNet-B3 flight classification
    flight_confidence: float = 0.0
    background_score: float = 0.0    # 0-10 mask-based bokeh cleanliness (high = clean, low = cluttered)
    framing_score: float = 0.0       # 0-10 subject size + rule-of-thirds composition score
    passed_to_vlm: bool = False


class Stage2Result(BaseModel):
    """Output of Stage 2 local MLX-VLM evaluation."""

    evaluated: bool = False
    head_angle: str = "未评估"         # 正面直视 / 侧脸有眼神 / 回眸 / 背影或无眼
    eye_contact: bool = False
    eye_clarity: str = "未评估"        # 极锐 / 清晰 / 偏软 / 不可见
    pose: str = "未评估"               # 飞版展翅 / 停栖 / 捕食互动 / 梳理 / 普通姿态
    composition_score: float = 0.0    # 0-10
    background_score: float = 0.0     # 0-10
    aesthetic_score: float = 0.0      # 0-10
    summary: str = ""
    raw_response: Optional[str] = None


class PhotoCullResult(BaseModel):
    """Final aggregated culling decision for one photo."""

    path: str
    filename: str
    capture_timestamp: Optional[float] = None
    camera_key: str = ""
    iso: Optional[int] = None
    burst_id: str = ""
    burst_size: int = 1
    burst_rank: int = 1
    is_burst_best: bool = False
    stage1: Stage1Result = Field(default_factory=Stage1Result)
    stage2: Stage2Result = Field(default_factory=Stage2Result)
    overall_score: float = 0.0        # 0-100
    rating: int = 0                   # 0-5 stars
    pick_status: int = 0              # 1=Pick, 0=Unflagged, -1=Reject
    keywords: List[str] = Field(default_factory=list)  # Hierarchical paths using '>'
    summary: str = ""
    decision_reason: str = ""         # Explicit Chinese keep / not-keep / reject reason
    species_zh: str = ""              # Most likely species (Chinese name), e.g. 游隼
    species_latin: str = ""
    species_confidence: float = 0.0   # 0-1 softmax probability over the China species list
    species_candidates: List[str] = Field(default_factory=list)  # e.g. ["游隼 92%", "猎隼 5%"]
    error: Optional[str] = None
