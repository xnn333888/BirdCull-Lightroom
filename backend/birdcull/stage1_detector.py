"""Stage 1 (Fast All-in-One): YOLO11-seg + CUB-200 Eye Keypoints (sharpness & head angle) + SuperFlier (flight) + Mask Bokeh Cleanliness."""

from __future__ import annotations

import logging
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .config import (
    DEFAULT_FLIGHT_MODEL,
    DEFAULT_KEYPOINT_MODEL,
    DEFAULT_YOLO_MODEL,
    FLIGHT_MODEL_SHA256,
    KEYPOINT_MODEL_SHA256,
    YOLO_MODEL_SHA256,
    Stage1Result,
)
from .image_io import PhotoData
from .models_manager import sha256_file

logger = logging.getLogger(__name__)
INTEL_MAC = sys.platform == "darwin" and platform.machine() == "x86_64"

# COCO class ID for bird
COCO_BIRD_CLASS = 14
# COCO-trained YOLO often labels raptors soaring against open sky as "kite" (33) or even
# "airplane" (4) instead of "bird", which made them invisible to a bird-only filter.
COCO_KITE_CLASS = 33
COCO_AIRPLANE_CLASS = 4
DETECT_CLASSES = [COCO_BIRD_CLASS, COCO_KITE_CLASS, COCO_AIRPLANE_CLASS]
# Confidence multiplier for bird-like detections that came in under a non-bird label
CLASS_CONF_SCALE = {COCO_BIRD_CLASS: 1.0, COCO_KITE_CLASS: 0.85, COCO_AIRPLANE_CLASS: 0.7}
# How many top detections get a sharpness check when choosing the primary subject
PRIMARY_CANDIDATES = 4

# Calibrated sharpness constants (adapted from SuperPicky's controlled rescaling & ISO studies)
SHARP_MIN_VAL = 100.0
SHARP_MAX_VAL = 154016.0
SIZE_COMP_K = 87.4
SIZE_COMP_REF = 300.0
ISO_BASE = 800.0
ISO_PENALTY_FACTOR = 0.05
ISO_MIN_FACTOR = 0.5


def iso_sharpness_factor(iso_value: Optional[int | float]) -> float:
    """Log-decay discount for high-ISO grain inflation (-5% per doubling above ISO 800, min 0.5)."""
    if iso_value is None or iso_value <= ISO_BASE:
        return 1.0
    penalty = ISO_PENALTY_FACTOR * math.log2(float(iso_value) / ISO_BASE)
    return max(ISO_MIN_FACTOR, 1.0 - penalty)


SIZE_COMP_MAX_FRACTION = 0.4


def size_compensation(score: float, roi_side: int) -> float:
    """Subtract geometric Tenengrad density inflation for small ROIs (<300px).

    The penalty is capped at 40% of the score: an uncapped log penalty (up to ~220 for a 24px head)
    used to wipe out distant birds entirely and report a misleading sharpness of 0.
    """
    if SIZE_COMP_K <= 0 or roi_side <= 0 or roi_side >= SIZE_COMP_REF:
        return score
    penalty = SIZE_COMP_K * math.log(SIZE_COMP_REF / float(roi_side))
    penalty = min(penalty, score * SIZE_COMP_MAX_FRACTION)
    return max(0.0, score - penalty)


def compute_tenengrad_sharpness(
    rgb: np.ndarray, mask: Optional[np.ndarray] = None, size_comp: bool = True
) -> float:
    """Compute log-normalized, size-compensated Tenengrad sharpness (0-1000) within mask."""
    if rgb is None or rgb.size == 0:
        return 0.0

    h, w = rgb.shape[:2]
    if mask is not None:
        mask_u8 = mask.astype(np.uint8, copy=False)
        if mask_u8.shape[:2] != (h, w) or cv2.countNonZero(mask_u8) == 0:
            return 0.0
        x, y, rw, rh = cv2.boundingRect(mask_u8)
        if rw <= 0 or rh <= 0:
            return 0.0
        roi = rgb[y : y + rh, x : x + rw]
        roi_mask = mask_u8[y : y + rh, x : x + rw]
    else:
        roi = rgb
        roi_mask = None

    roi_side = max(roi.shape[:2])
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY) if roi.ndim == 3 else roi
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_sq = cv2.add(cv2.multiply(gx, gx), cv2.multiply(gy, gy))
    raw = float(cv2.mean(grad_sq, mask=roi_mask)[0])

    if raw <= SHARP_MIN_VAL:
        return 0.0
    if raw >= SHARP_MAX_VAL:
        score = 1000.0
    else:
        score = (math.log(raw) - math.log(SHARP_MIN_VAL)) / (
            math.log(SHARP_MAX_VAL) - math.log(SHARP_MIN_VAL)
        ) * 1000.0

    return size_compensation(score, roi_side) if size_comp else score


def classify_sharpness_tier(sharpness: float, bird_detected: bool) -> str:
    if not bird_detected:
        return "无主体"
    if sharpness >= 560.0:
        return "眼部极锐"
    if sharpness >= 400.0:
        return "主体清晰"
    if sharpness >= 260.0:
        return "轻微偏软"
    return "模糊"


def classify_head_angle_fast(
    left_eye_vis: float,
    right_eye_vis: float,
    beak_vis: float,
    left_eye: Tuple[float, float],
    right_eye: Tuple[float, float],
    beak: Tuple[float, float],
) -> str:
    """
    Fast geometric head-angle classification from CUB-200 eye/beak landmarks (~0ms).
    - Both eyes clearly visible (>=0.35): 正面直视
    - One eye clearly visible (>=0.30): 侧脸有眼神
    - Neither eye clearly visible: 背影或无眼
    """
    if left_eye_vis >= 0.35 and right_eye_vis >= 0.35:
        return "正面直视"
    if max(left_eye_vis, right_eye_vis) >= 0.30:
        return "侧脸有眼神"
    if beak_vis >= 0.40 and max(left_eye_vis, right_eye_vis) >= 0.18:
        return "侧脸有眼神"
    return "背影或无眼"


def compute_background_cleanliness(
    full_rgb: np.ndarray,
    bbox: Tuple[int, int, int, int],
    full_mask: Optional[np.ndarray] = None,
) -> float:
    """
    Fast 0-10 mask-based bokeh / background cleanliness score (~2ms).
    Measures high-frequency edge clutter in the background outside the bird (especially around it).
    Smooth sky/bokeh yields low gradient -> 8.5-9.8; messy reeds/branches yield high gradient -> 3.0-5.5.
    """
    h, w = full_rgb.shape[:2]
    scale = min(1.0, 512.0 / float(max(h, w)))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    small = cv2.resize(full_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    # Bird exclusion mask on small canvas
    if full_mask is not None:
        bird_m = cv2.resize(full_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        bird_m = (bird_m > 127).astype(np.uint8) * 255
    else:
        bird_m = np.zeros((sh, sw), dtype=np.uint8)
        x1, y1, x2, y2 = [int(round(v * scale)) for v in bbox]
        cv2.rectangle(bird_m, (x1, y1), (x2, y2), 255, -1)

    # Dilate bird mask slightly so bird outline edges don't pollute background clutter
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    bird_dilated = cv2.dilate(bird_m, kernel, iterations=1)
    bg_mask = cv2.bitwise_not(bird_dilated)

    # Also build a surrounding ring around the bird (where reeds/branches hurt most)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71))
    ring_outer = cv2.dilate(bird_dilated, ring_kernel, iterations=1)
    ring_mask = cv2.bitwise_and(ring_outer, bg_mask)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    if cv2.countNonZero(bg_mask) < 50:
        return 6.5

    global_clutter = float(cv2.mean(grad_mag, mask=bg_mask)[0])
    ring_clutter = (
        float(cv2.mean(grad_mag, mask=ring_mask)[0])
        if cv2.countNonZero(ring_mask) >= 50
        else global_clutter
    )
    # Weight immediate surroundings heavier than distant corners
    clutter = 0.65 * ring_clutter + 0.35 * global_clutter

    # Empirical calibration on 512px Sobel magnitude:
    # ~2-8: pure blue sky / smooth bokeh -> 9.5
    # ~10-20: soft bokeh with mild reed/water -> 7.5-8.5
    # ~25-45: busy reeds / ripples -> 5.0-6.8
    # >55: heavy dense reeds / twigs -> 2.5-4.5
    if clutter <= 4.0:
        score = 9.6
    elif clutter >= 70.0:
        score = 2.5
    else:
        t = (math.log(clutter) - math.log(4.0)) / (math.log(70.0) - math.log(4.0))
        score = 9.6 - t * 7.1
    return round(max(1.0, min(10.0, score)), 1)


def compute_framing_score(
    img_w: int,
    img_h: int,
    bbox: Tuple[int, int, int, int],
    bird_area_ratio: float,
) -> float:
    """Fast 0-10 framing score evaluating subject proportion, edge clipping, and thirds placement."""
    x1, y1, x2, y2 = bbox

    # 1. Subject size score (ideal 3% - 35% of frame)
    if 0.03 <= bird_area_ratio <= 0.35:
        size_s = 9.0
    elif 0.015 <= bird_area_ratio < 0.03:
        size_s = 7.6
    elif 0.008 <= bird_area_ratio < 0.015:
        size_s = 6.2
    elif bird_area_ratio < 0.008:
        size_s = 4.2
    else:
        size_s = 7.5

    # 2. Edge clipping penalty (bird touching frame border)
    margin = 4
    clipped_edges = int(x1 <= margin) + int(y1 <= margin) + int(x2 >= img_w - margin) + int(y2 >= img_h - margin)
    clip_pen = clipped_edges * 1.2

    # 3. Rule-of-thirds / balanced composition bonus
    cx = (x1 + x2) / (2.0 * max(1, img_w))
    cy = (y1 + y2) / (2.0 * max(1, img_h))
    thirds = [(1 / 3, 1 / 3), (2 / 3, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2 / 3), (0.5, 0.5)]
    min_d = min(math.hypot(cx - tx, cy - ty) for tx, ty in thirds)
    comp_bonus = max(-1.0, 0.8 - min_d * 3.0)

    return round(max(1.0, min(10.0, size_s - clip_pen + comp_bonus)), 1)


def letterbox_mask_to_image(mask: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Map an Ultralytics mask (letterboxed inference shape) back onto the original image as uint8 0/255.

    Non-retina YOLO-seg masks are returned at the padded network input size (e.g. 448x640 for a
    3:2 photo at imgsz=640). Stretching that straight to the photo size would shift the mask by the
    padding, so crop the centered letterbox padding first (same rounding as ultralytics scale_image).
    """
    mh, mw = mask.shape[:2]
    gain = min(mh / float(img_h), mw / float(img_w))
    pad_x = (mw - img_w * gain) / 2.0
    pad_y = (mh - img_h * gain) / 2.0
    top, left = int(round(pad_y - 0.1)), int(round(pad_x - 0.1))
    bottom, right = mh - int(round(pad_y + 0.1)), mw - int(round(pad_x + 0.1))
    if bottom > top and right > left:
        mask = mask[top:bottom, left:right]
    binary = (mask > 0.5).astype(np.uint8) * 255
    return cv2.resize(binary, (img_w, img_h), interpolation=cv2.INTER_NEAREST)


def select_primary_bird(
    rgb: np.ndarray,
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    class_ids: Optional[np.ndarray] = None,
    mask_fn=None,
    max_candidates: int = PRIMARY_CANDIDATES,
) -> int:
    """Pick the photographer's intended subject among several detected birds.

    Confidence alone favoured whichever bird YOLO found most "bird-like" (e.g. a perched magpie
    over a falcon), so the top candidates are also weighed by how sharp they are: the bird the
    photographer focused on is almost always the sharpest one.
    `mask_fn(i)` returns the full-size uint8 mask for detection i, or None.
    """
    n = len(boxes_xyxy)
    if n <= 1:
        return 0
    img_h, img_w = rgb.shape[:2]
    img_area = float(img_h * img_w)

    eff_conf = np.asarray(confs, dtype=np.float64).copy()
    if class_ids is not None:
        for i, c in enumerate(class_ids):
            eff_conf[i] *= CLASS_CONF_SCALE.get(int(c), 0.7)

    order = np.argsort(-eff_conf)[:max_candidates]
    best_idx, best_priority = int(order[0]), -1.0
    for i in order:
        x1, y1, x2, y2 = [int(round(float(v))) for v in boxes_xyxy[i]]
        x1, y1 = max(0, min(x1, img_w - 1)), max(0, min(y1, img_h - 1))
        x2, y2 = max(x1 + 1, min(x2, img_w)), max(y1 + 1, min(y2, img_h))
        area_ratio = max(1e-6, (x2 - x1) * (y2 - y1) / img_area)
        crop = rgb[y1:y2, x1:x2]
        mask = mask_fn(int(i)) if mask_fn is not None else None
        seg = mask[y1:y2, x1:x2] if mask is not None else None
        if seg is not None and cv2.countNonZero(seg) < 25:
            seg = None
        sharp = compute_tenengrad_sharpness(crop, seg, size_comp=False)
        priority = float(eff_conf[i]) * (area_ratio ** 0.2) * (0.25 + sharp / 1000.0)
        if priority > best_priority:
            best_priority, best_idx = priority, int(i)
    return best_idx


@dataclass
class DetCandidate:
    """One detection in preview coordinates; the full-size mask is materialised lazily."""

    box: Tuple[float, float, float, float]
    conf: float
    cls: int = COCO_BIRD_CLASS
    mask_fn: Optional[Callable[[], Optional[np.ndarray]]] = None

    def mask(self) -> Optional[np.ndarray]:
        return self.mask_fn() if self.mask_fn is not None else None


def box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def merge_candidates(cands: List[DetCandidate], iou_thr: float = 0.5) -> List[DetCandidate]:
    """Deduplicate detections from several passes (sizes / tiles), keeping the most confident."""
    kept: List[DetCandidate] = []
    for c in sorted(cands, key=lambda c: c.conf, reverse=True):
        if all(box_iou(c.box, k.box) < iou_thr for k in kept):
            kept.append(c)
    return kept


def make_tiles(img_w: int, img_h: int, grid: int = 2, overlap: float = 0.2) -> List[Tuple[int, int, int, int]]:
    """Overlapping grid tiles (x1, y1, x2, y2) covering the image, for small distant birds."""
    def spans(length: int) -> List[Tuple[int, int]]:
        size = int(math.ceil(length * (1.0 + overlap * (grid - 1)) / grid))
        size = min(length, size)
        if grid <= 1 or size >= length:
            return [(0, length)]
        step = (length - size) / float(grid - 1)
        return [(int(round(i * step)), int(round(i * step)) + size) for i in range(grid)]

    return [(x1, y1, x2, y2) for (y1, y2) in spans(img_h) for (x1, x2) in spans(img_w)]


def measure_detail_sharpness(
    full_rgb: np.ndarray,
    preview_shape: Tuple[int, int],
    roi_box: Tuple[int, int, int, int],
    roi_mask: Optional[np.ndarray] = None,
) -> float:
    """Contrast-normalised gradient energy of a preview ROI, measured on the full-resolution image.

    Only meaningful *relative* to other frames of the same scene (e.g. within a burst): it separates
    "eye exactly in focus" from "nearly in focus", which the 2048px preview can no longer resolve.
    """
    ph, pw = preview_shape
    fh, fw = full_rgb.shape[:2]
    sx, sy = fw / float(pw), fh / float(ph)
    x1, y1, x2, y2 = roi_box
    X1, Y1 = max(0, int(math.floor(x1 * sx))), max(0, int(math.floor(y1 * sy)))
    X2, Y2 = min(fw, int(math.ceil(x2 * sx))), min(fh, int(math.ceil(y2 * sy)))
    if X2 - X1 < 4 or Y2 - Y1 < 4:
        return 0.0
    region = full_rgb[Y1:Y2, X1:X2]
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY) if region.ndim == 3 else region
    # Light denoise so high-ISO grain at native resolution doesn't masquerade as detail
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    mask = None
    if roi_mask is not None and roi_mask.size:
        mask = cv2.resize(roi_mask.astype(np.uint8), (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_NEAREST)
        if cv2.countNonZero(mask) < 16:
            mask = None
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = float(cv2.mean(cv2.add(cv2.multiply(gx, gx), cv2.multiply(gy, gy)), mask=mask)[0])
    brightness = float(cv2.mean(gray, mask=mask)[0])
    return round(energy / ((brightness + 10.0) ** 2) * 1000.0, 3)


def fuse_flip_keypoints(
    coords: np.ndarray, vis: np.ndarray, coords_f: np.ndarray, vis_f: np.ndarray, max_disagree: float = 0.08
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge keypoints from the original and the horizontally flipped crop (test-time augmentation).

    Parts are [left_eye, right_eye, beak]. Mirroring swaps the bird's left/right eye, so the flipped
    prediction is un-mirrored and its eyes swapped. Where both passes agree the positions are
    averaged; where they disagree the more confident pass wins instead of landing in between.
    """
    order = [1, 0, 2]
    cf = coords_f[order].copy()
    cf[:, 0] = 1.0 - cf[:, 0]
    vf = vis_f[order]
    out_c = coords.copy()
    for k in range(coords.shape[0]):
        if float(np.hypot(*(coords[k] - cf[k]))) <= max_disagree:
            out_c[k] = (coords[k] + cf[k]) / 2.0
        elif vf[k] > vis[k]:
            out_c[k] = cf[k]
    return out_c, (vis + vf) / 2.0


def _get_torch_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _build_part_localizer():
    """ResNet50 CUB-200 keypoint model architecture compatible with SuperPicky weights."""
    import torch
    import torch.nn as nn
    import torchvision.models as models

    class PartLocalizer(nn.Module):
        def __init__(self, num_parts: int = 3, hidden_dim: int = 512, dropout: float = 0.2):
            super().__init__()
            self.num_parts = num_parts
            self.backbone = models.resnet50(weights=None)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            self.head = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.BatchNorm1d(hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.coord_head = nn.Linear(hidden_dim // 2, num_parts * 2)
            self.vis_head = nn.Linear(hidden_dim // 2, num_parts)

        def forward(self, x):
            features = self.head(self.backbone(x))
            coords = torch.sigmoid(self.coord_head(features)).view(-1, self.num_parts, 2)
            vis = torch.sigmoid(self.vis_head(features))
            return coords, vis

    return PartLocalizer()


def _build_flight_classifier():
    """EfficientNet-B3 bird-in-flight binary classifier compatible with SuperFlier weights."""
    import torch.nn as nn
    import torchvision.models as models

    model = models.efficientnet_b3(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, 1),
        nn.Sigmoid(),
    )
    return model


@dataclass
class Stage1Output:
    result: Stage1Result
    head_crop: Optional[np.ndarray] = None  # RGB head close-up for optional deep VLM


class Stage1Detector:
    """Fast all-in-one GPU detector: YOLO11-seg + CUB-200 Keypoints + SuperFlier + Mask Bokeh."""

    KEYPOINT_IMG_SIZE = 416
    FLIGHT_IMG_SIZE = 384
    VIS_THRESHOLD = 0.3

    def __init__(
        self,
        yolo_model_path: Path = DEFAULT_YOLO_MODEL,
        keypoint_model_path: Path = DEFAULT_KEYPOINT_MODEL,
        flight_model_path: Path = DEFAULT_FLIGHT_MODEL,
    ):
        self.yolo_model_path = Path(yolo_model_path)
        self.keypoint_model_path = Path(keypoint_model_path)
        self.flight_model_path = Path(flight_model_path)
        self.device = _get_torch_device()
        self._yolo = None
        self._kp_model = None
        self._kp_transform = None
        self._kp_half = False
        self._kp_checked = False
        self._flight_model = None
        self._flight_transform = None
        self._flight_checked = False

    def _load_yolo(self):
        if self._yolo is not None:
            return
        from ultralytics import YOLO

        # Restore OpenCV thread pool that ultralytics disables on import
        cv2.setNumThreads(-1)

        if not self.yolo_model_path.exists():
            raise FileNotFoundError(
                f"YOLO model not found at {self.yolo_model_path}. Run scripts/download_models.sh first."
            )
        if INTEL_MAC and sha256_file(self.yolo_model_path) != YOLO_MODEL_SHA256:
            raise ValueError("YOLO 权重校验失败，请重新下载 BirdCull 标准模型。")
        logger.info("Loading YOLO11 segmentation model from %s on %s", self.yolo_model_path, self.device)
        self._yolo = YOLO(str(self.yolo_model_path))

    def _load_keypoint_model(self):
        if self._kp_checked:
            return
        self._kp_checked = True
        if not self.keypoint_model_path.exists():
            logger.warning("Keypoint model not found at %s; using segmented bird sharpness.", self.keypoint_model_path)
            return

        import torch
        from torchvision import transforms

        if INTEL_MAC and sha256_file(self.keypoint_model_path) != KEYPOINT_MODEL_SHA256:
            logger.warning("Keypoint model checksum mismatch; using segmentation sharpness.")
            return
        logger.info("Loading CUB-200 keypoint model from %s on %s", self.keypoint_model_path, self.device)
        model = _build_part_localizer()
        ckpt = torch.load(str(self.keypoint_model_path), map_location="cpu", weights_only=True)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
        self._kp_half = False
        try:
            model = model.to(self.device)
            if self.device in ("mps", "cuda"):
                model = model.half()
                self._kp_half = True
        except Exception:
            self.device = "cpu"
            model = model.to("cpu")
            self._kp_half = False
        model.eval()
        self._kp_model = model
        self._kp_transform = transforms.Compose(
            [
                transforms.Resize((self.KEYPOINT_IMG_SIZE, self.KEYPOINT_IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def _load_flight_model(self):
        if self._flight_checked:
            return
        self._flight_checked = True
        if not self.flight_model_path.exists():
            logger.info("SuperFlier model not found at %s; skipping fast flight detection.", self.flight_model_path)
            return

        import torch
        from torchvision import transforms

        if INTEL_MAC and sha256_file(self.flight_model_path) != FLIGHT_MODEL_SHA256:
            logger.warning("Flight model checksum mismatch; skipping flight classification.")
            return
        logger.info("Loading SuperFlier model from %s on %s", self.flight_model_path, self.device)
        model = _build_flight_classifier()
        state = torch.load(str(self.flight_model_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        try:
            model = model.to(self.device)
        except Exception:
            model = model.to("cpu")
        model.eval()
        self._flight_model = model
        self._flight_transform = transforms.Compose(
            [
                transforms.Resize((self.FLIGHT_IMG_SIZE, self.FLIGHT_IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def release_gpu_cache(self) -> None:
        """Free PyTorch MPS/CUDA cached memory."""
        import gc
        import torch

        gc.collect()
        if torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _predict_flight(self, bird_crop: np.ndarray) -> Tuple[bool, float]:
        if self._flight_model is None or bird_crop is None or bird_crop.size == 0:
            return False, 0.0
        import torch

        dev = next(self._flight_model.parameters()).device
        tensor = self._flight_transform(Image.fromarray(bird_crop)).unsqueeze(0).to(dev)
        with torch.inference_mode():
            prob = float(self._flight_model(tensor).item())
        return prob >= 0.5, round(prob, 3)

    def _predict(self, source, imgsz: int, conf: float):
        return self._yolo.predict(
            source=source,
            classes=DETECT_CLASSES,
            agnostic_nms=True,
            conf=conf,
            imgsz=imgsz,
            device=self.device,
            verbose=False,
        )

    @staticmethod
    def _candidates_from_pred(
        pred,
        img_w: int,
        img_h: int,
        tile: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[DetCandidate]:
        if pred is None or pred.boxes is None or len(pred.boxes) == 0:
            return []
        tx1, ty1, tx2, ty2 = tile if tile is not None else (0, 0, img_w, img_h)
        tw, th = tx2 - tx1, ty2 - ty1
        boxes = pred.boxes.xyxy.cpu().numpy()
        confs = pred.boxes.conf.cpu().numpy()
        classes = pred.boxes.cls.cpu().numpy() if pred.boxes.cls is not None else None

        def mask_fn_for(i: int) -> Callable[[], Optional[np.ndarray]]:
            cache: dict[str, Optional[np.ndarray]] = {}

            def fn() -> Optional[np.ndarray]:
                if "m" not in cache:
                    if pred.masks is None or i >= len(pred.masks.data):
                        cache["m"] = None
                    else:
                        m = letterbox_mask_to_image(pred.masks.data[i].float().cpu().numpy(), tw, th)
                        if tile is None:
                            cache["m"] = m
                        else:
                            full = np.zeros((img_h, img_w), dtype=np.uint8)
                            full[ty1:ty2, tx1:tx2] = m
                            cache["m"] = full
                return cache["m"]

            return fn

        return [
            DetCandidate(
                box=(float(b[0]) + tx1, float(b[1]) + ty1, float(b[2]) + tx1, float(b[3]) + ty1),
                conf=float(c),
                cls=int(classes[i]) if classes is not None else COCO_BIRD_CLASS,
                mask_fn=mask_fn_for(i),
            )
            for i, (b, c) in enumerate(zip(boxes, confs))
        ]

    def _detect(self, rgb: np.ndarray, conf: float, precise: bool) -> List[DetCandidate]:
        img_h, img_w = rgb.shape[:2]
        # Pass BGR numpy directly (Ultralytics expects BGR for ndarray input)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        rescue_conf = max(0.14, conf - 0.04)

        def first(preds):
            return preds[0] if preds else None

        if not precise:
            cands = self._candidates_from_pred(first(self._predict(bgr, 640, conf)), img_w, img_h)
            if not cands:
                # Rescue pass at 1024px only if 640px missed a tiny distant bird
                cands = self._candidates_from_pred(first(self._predict(bgr, 1024, rescue_conf)), img_w, img_h)
            return cands

        # Precise: always run both scales so a small falcon is still found next to a large magpie
        cands = self._candidates_from_pred(first(self._predict(bgr, 640, conf)), img_w, img_h)
        cands += self._candidates_from_pred(first(self._predict(bgr, 1280, conf)), img_w, img_h)
        cands = merge_candidates(cands)
        if not cands:
            # Sliced inference (SAHI-style) for tiny distant birds in big skies
            tiles = make_tiles(img_w, img_h, grid=2, overlap=0.2)
            preds = self._predict([bgr[y1:y2, x1:x2] for (x1, y1, x2, y2) in tiles], 1024, rescue_conf)
            for pred, tile in zip(preds, tiles):
                cands += self._candidates_from_pred(pred, img_w, img_h, tile=tile)
            cands = merge_candidates(cands)
        return cands

    def analyze(
        self,
        photo: PhotoData,
        conf_threshold: float = 0.18,
        need_head_crop: bool = False,
        precise: bool = False,
    ) -> Stage1Output:
        self._load_yolo()
        self._load_keypoint_model()
        self._load_flight_model()

        rgb = photo.rgb
        img_h, img_w = rgb.shape[:2]

        cands = self._detect(rgb, conf_threshold, precise)
        if not cands:
            res = Stage1Result(
                bird_detected=False,
                iso_factor=iso_sharpness_factor(photo.iso),
                sharpness_tier="无主体",
            )
            return Stage1Output(result=res, head_crop=None)

        # Pick the primary subject: confidence x size x sharpness (the focused bird wins)
        best_idx = select_primary_bird(
            rgb,
            np.array([c.box for c in cands], dtype=np.float32),
            np.array([c.conf for c in cands], dtype=np.float32),
            np.array([c.cls for c in cands]),
            lambda i: cands[i].mask(),
        )
        best = cands[best_idx]
        img_area = float(img_h * img_w)

        x1, y1, x2, y2 = [int(round(v)) for v in best.box]
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(x1 + 1, min(x2, img_w))
        y2 = max(y1 + 1, min(y2, img_h))

        bird_crop = rgb[y1:y2, x1:x2]
        bird_area_ratio = float((x2 - x1) * (y2 - y1)) / img_area

        seg_crop: Optional[np.ndarray] = None
        full_mask = best.mask()
        if full_mask is not None:
            seg_crop = full_mask[y1:y2, x1:x2]

        # Keypoint & head sharpness + fast head orientation
        left_vis = right_vis = beak_vis = 0.0
        visible_eye: Optional[str] = None
        head_angle_fast = "未评估"
        head_bbox_full: Optional[list[int]] = None
        head_crop: Optional[np.ndarray] = None
        seg_ok = seg_crop if seg_crop is not None and cv2.countNonZero(seg_crop) >= 25 else None
        # Region the sharpness was measured on (crop coords + mask), reused for the full-res check
        sharp_roi: Tuple[Tuple[int, int, int, int], Optional[np.ndarray]] = ((0, 0, x2 - x1, y2 - y1), seg_ok)

        if self._kp_model is not None and bird_crop.size > 0:
            (
                raw_sharp,
                left_vis,
                right_vis,
                beak_vis,
                visible_eye,
                head_angle_fast,
                head_bbox_full,
                head_crop,
                sharp_roi,
            ) = self._analyze_with_keypoints(
                rgb, bird_crop, seg_crop, (x1, y1, x2, y2), need_head_crop=need_head_crop, flip_tta=precise
            )
        else:
            raw_sharp = compute_tenengrad_sharpness(bird_crop, seg_ok)
            head_bbox_full = [x1, y1, x2, y2]
            if need_head_crop:
                head_crop = self._expand_crop(rgb, x1, y1, x2, y2, pad_ratio=0.12)

        iso_fac = iso_sharpness_factor(photo.iso)
        norm_sharp = raw_sharp * iso_fac
        tier = classify_sharpness_tier(norm_sharp, bird_detected=True)

        detail_sharp = 0.0
        if precise and photo.full_rgb is not None:
            (rx1, ry1, rx2, ry2), rmask = sharp_roi
            roi_mask = rmask[ry1:ry2, rx1:rx2] if rmask is not None else None
            detail_sharp = measure_detail_sharpness(
                photo.full_rgb, (img_h, img_w), (x1 + rx1, y1 + ry1, x1 + rx2, y1 + ry2), roi_mask
            )

        # Fast flight detection (padded bird crop) + mask-based background cleanliness & framing
        flight_crop = self._expand_crop(rgb, x1, y1, x2, y2, pad_ratio=0.15)
        is_flying, flight_conf = self._predict_flight(flight_crop)
        bg_score = compute_background_cleanliness(rgb, (x1, y1, x2, y2), full_mask)
        frame_score = compute_framing_score(img_w, img_h, (x1, y1, x2, y2), bird_area_ratio)

        res = Stage1Result(
            bird_detected=True,
            bird_confidence=round(float(best.conf), 4),
            bird_count=len(cands),
            bird_area_ratio=round(bird_area_ratio, 4),
            bbox=[x1, y1, x2, y2],
            head_bbox=head_bbox_full,
            left_eye_vis=round(left_vis, 3),
            right_eye_vis=round(right_vis, 3),
            beak_vis=round(beak_vis, 3),
            visible_eye=visible_eye,
            raw_head_sharpness=round(raw_sharp, 1),
            iso_factor=round(iso_fac, 3),
            head_sharpness=round(norm_sharp, 1),
            sharpness_tier=tier,
            detail_sharpness=detail_sharp,
            head_angle_fast=head_angle_fast,
            is_flying=is_flying,
            flight_confidence=flight_conf,
            background_score=bg_score,
            framing_score=frame_score,
        )
        return Stage1Output(result=res, head_crop=head_crop)

    def _analyze_with_keypoints(
        self,
        full_rgb: np.ndarray,
        bird_crop: np.ndarray,
        seg_crop: Optional[np.ndarray],
        bbox: Tuple[int, int, int, int],
        need_head_crop: bool = False,
        flip_tta: bool = False,
    ) -> tuple:
        import torch

        x1, y1, x2, y2 = bbox
        ch, cw = bird_crop.shape[:2]

        tensor = self._kp_transform(Image.fromarray(bird_crop)).unsqueeze(0).to(self.device)
        if self._kp_half:
            tensor = tensor.half()
        if flip_tta:
            # Precise mode: also run the mirrored crop and fuse (more stable eye placement)
            tensor = torch.cat([tensor, torch.flip(tensor, dims=[3])], dim=0)
        with torch.inference_mode():
            coords_t, vis_t = self._kp_model(tensor)
        coords_all = coords_t.float().cpu().numpy()
        vis_all = vis_t.float().cpu().numpy()
        coords, vis = coords_all[0], vis_all[0]
        if flip_tta:
            coords, vis = fuse_flip_keypoints(coords, vis, coords_all[1], vis_all[1])

        left_eye = (float(coords[0, 0]), float(coords[0, 1]))
        right_eye = (float(coords[1, 0]), float(coords[1, 1]))
        beak = (float(coords[2, 0]), float(coords[2, 1]))
        left_vis, right_vis, beak_vis = float(vis[0]), float(vis[1]), float(vis[2])

        l_ok = left_vis >= self.VIS_THRESHOLD
        r_ok = right_vis >= self.VIS_THRESHOLD
        b_ok = beak_vis >= self.VIS_THRESHOLD

        if l_ok and r_ok:
            visible_eye = "both"
            d_l = math.hypot(left_eye[0] - beak[0], left_eye[1] - beak[1])
            d_r = math.hypot(right_eye[0] - beak[0], right_eye[1] - beak[1])
            eye = left_eye if d_l >= d_r else right_eye
            low_vis_penalty = 1.0
        elif l_ok:
            visible_eye = "left"
            eye = left_eye
            low_vis_penalty = 1.0
        elif r_ok:
            visible_eye = "right"
            eye = right_eye
            low_vis_penalty = 1.0
        else:
            visible_eye = None
            eye = left_eye if left_vis >= right_vis else right_eye
            low_vis_penalty = 0.8

        head_angle_fast = classify_head_angle_fast(
            left_vis, right_vis, beak_vis, left_eye, right_eye, beak
        )

        eye_px = (int(eye[0] * cw), int(eye[1] * ch))
        beak_px = (int(beak[0] * cw), int(beak[1] * ch))

        if b_ok:
            radius = int(math.hypot(eye_px[0] - beak_px[0], eye_px[1] - beak_px[1]) * 1.2)
        else:
            radius = int(max(cw, ch) * 0.15)
        radius = max(12, min(radius, max(12, min(cw, ch) // 2)))

        circle_mask = np.zeros((ch, cw), dtype=np.uint8)
        cv2.circle(circle_mask, eye_px, radius, 255, -1)
        has_seg = seg_crop is not None and seg_crop.shape[:2] == (ch, cw) and cv2.countNonZero(seg_crop) >= 25
        head_on_bird = 1.0
        if has_seg:
            head_mask = cv2.bitwise_and(circle_mask, seg_crop)
            head_px = cv2.countNonZero(head_mask)
            head_on_bird = head_px / float(max(1, cv2.countNonZero(circle_mask)))
            if head_px < 25:
                head_mask = circle_mask
        else:
            head_mask = circle_mask

        raw_sharp = compute_tenengrad_sharpness(bird_crop, head_mask) * low_vis_penalty
        hx, hy, hw, hh = cv2.boundingRect(head_mask)
        sharp_roi = ((hx, hy, hx + max(1, hw), hy + max(1, hh)), head_mask)

        # The CUB-200 keypoint model is trained on perched birds; on flying raptors, backs or odd
        # angles it can place the "eye" on sky/background, which used to report sharpness ~0 for a
        # perfectly sharp bird. When the head estimate is unreliable, fall back to the bird's body.
        if has_seg and (visible_eye is None or head_on_bird < 0.3):
            body_sharp = compute_tenengrad_sharpness(bird_crop, seg_crop) * 0.85
            if body_sharp > raw_sharp:
                raw_sharp = body_sharp
                sharp_roi = ((0, 0, cw, ch), seg_crop)

        cx = x1 + eye_px[0]
        cy = y1 + eye_px[1]
        crop_r = max(int(radius * 2.2), 96)
        hx1 = max(0, cx - crop_r)
        hy1 = max(0, cy - crop_r)
        hx2 = min(full_rgb.shape[1], cx + crop_r)
        hy2 = min(full_rgb.shape[0], cy + crop_r)
        head_crop = full_rgb[hy1:hy2, hx1:hx2].copy() if need_head_crop else None

        return (
            raw_sharp,
            left_vis,
            right_vis,
            beak_vis,
            visible_eye,
            head_angle_fast,
            [hx1, hy1, hx2, hy2],
            head_crop,
            sharp_roi,
        )

    @staticmethod
    def _expand_crop(rgb: np.ndarray, x1: int, y1: int, x2: int, y2: int, pad_ratio: float = 0.12) -> np.ndarray:
        h, w = rgb.shape[:2]
        pw = int((x2 - x1) * pad_ratio)
        ph = int((y2 - y1) * pad_ratio)
        return rgb[max(0, y1 - ph) : min(h, y2 + ph), max(0, x1 - pw) : min(w, x2 + pw)].copy()
