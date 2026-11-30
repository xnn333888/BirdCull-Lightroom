"""Stage 2: Local Apple Silicon MLX-VLM evaluation (Qwen2.5-VL-7B-Instruct-4bit) for head angle, eye contact, pose & aesthetics."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .config import DEFAULT_VLM_MODEL, HF_CACHE_DIR, Stage2Result

logger = logging.getLogger(__name__)

VLM_PROMPT = """你是一位要求严苛的野生鸟类摄影比赛评委，请拉开评分档次，切忌给普通照片打高分。
图1是完整照片（用于判断主体占比、构图、背景是否杂乱或有芦苇树枝干扰、飞行/展翅姿态）；
图2是鸟类头部局部放大图（用于判断鸟嘴朝向、可见眼睛数量与眼部细节）。

请先客观观察鸟嘴朝向和可见眼睛数量，再给出分类（注意：大部分拍鸟照是侧面单眼，只有真正双眼都正面朝向镜头、鸟嘴冲向镜头时才能判为"正面直视"）：
- beak_direction："朝左" | "朝右" | "正对镜头" | "背对镜头"
- eyes_visible：0 | 1 | 2（画面中能清楚看到几只鸟眼）
- head_angle：
  - 看到1只眼且嘴朝左或朝右 -> 选 "侧脸有眼神"（若身体背对但头回头看镜头选 "回眸"）
  - 看到2只眼且嘴大致正对镜头 -> 选 "正面直视"
  - 看不到眼睛或完全背对 -> 选 "背影或无眼"
- background_score（0-10）：纯净蓝天/水面/奶油虚化无干扰=8.5-9.5；有少量枝条但主体突出=6.5-8.0；背景是密集芦苇/杂草/树枝穿插=3.0-5.5；严重遮挡=1-3
- composition_score（0-10）：主体比例适中且构图舒展=7.5-9.5；主体过小（画面里只占极小一点）最高不超过5.5；居中死板或裁切局促=4-6.5
- aesthetic_score（0-10）：普通清晰记录照=5.5-6.8；优秀清晰成片=7.2-8.2；惊艳大片才给8.5以上

请严格只输出一个 JSON 对象，不要输出任何额外文字或 Markdown 代码块：
{
  "beak_direction": "朝左" 或 "朝右" 或 "正对镜头" 或 "背对镜头",
  "eyes_visible": 1,
  "head_angle": "侧脸有眼神" 或 "回眸" 或 "正面直视" 或 "背影或无眼",
  "eye_contact": true 或 false,
  "eye_clarity": "极锐" 或 "清晰" 或 "偏软" 或 "不可见",
  "pose": "停栖" 或 "飞版展翅" 或 "捕食互动" 或 "梳理" 或 "普通姿态",
  "composition_score": 0到10的浮点数,
  "background_score": 0到10的浮点数,
  "aesthetic_score": 0到10的浮点数,
  "summary": "一句不超过22字的中文评语，客观指出亮点或不足"
}"""

VALID_HEAD_ANGLES = {"正面直视", "侧脸有眼神", "回眸", "背影或无眼"}
VALID_EYE_CLARITY = {"极锐", "清晰", "偏软", "不可见"}
VALID_POSES = {"飞版展翅", "停栖", "捕食互动", "梳理", "普通姿态"}


def _resize_pil(rgb: np.ndarray, max_side: int) -> Image.Image:
    img = Image.fromarray(rgb)
    w, h = img.size
    long_side = max(w, h)
    if long_side > max_side:
        scale = max_side / float(long_side)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return img


def parse_vlm_json(text: str) -> Stage2Result:
    """Robustly parse JSON object from VLM response text."""
    cleaned = text.strip()
    # Strip markdown code fences if model ignored instruction
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        logger.warning("VLM output did not contain JSON: %s", text[:200])
        return Stage2Result(evaluated=True, summary="VLM 输出解析失败", raw_response=text)

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        logger.warning("VLM JSON parse error (%s): %s", exc, match.group(0)[:200])
        return Stage2Result(evaluated=True, summary="VLM JSON 解析异常", raw_response=text)

    head_angle = str(data.get("head_angle", "侧脸有眼神")).strip()
    if head_angle not in VALID_HEAD_ANGLES:
        if "正" in head_angle:
            head_angle = "正面直视"
        elif "背" in head_angle or "无" in head_angle:
            head_angle = "背影或无眼"
        elif "回" in head_angle:
            head_angle = "回眸"
        else:
            head_angle = "侧脸有眼神"

    # Cross-check VLM's own beak_direction & eyes_visible observation to curb label bias
    beak_dir = str(data.get("beak_direction", "")).strip()
    try:
        eyes_vis = int(data.get("eyes_visible", -1))
    except (TypeError, ValueError):
        eyes_vis = -1
    if head_angle == "正面直视" and (beak_dir in ("朝左", "朝右") or eyes_vis == 1):
        head_angle = "侧脸有眼神"
    elif head_angle == "正面直视" and (beak_dir == "背对镜头" or eyes_vis == 0):
        head_angle = "背影或无眼"

    eye_clarity = str(data.get("eye_clarity", "清晰")).strip()
    if eye_clarity not in VALID_EYE_CLARITY:
        if "极" in eye_clarity or "锐" in eye_clarity:
            eye_clarity = "极锐"
        elif "软" in eye_clarity or "糊" in eye_clarity:
            eye_clarity = "偏软"
        elif "不" in eye_clarity or "无" in eye_clarity:
            eye_clarity = "不可见"
        else:
            eye_clarity = "清晰"

    pose = str(data.get("pose", "普通姿态")).strip()
    if pose not in VALID_POSES:
        if "飞" in pose or "翅" in pose:
            pose = "飞版展翅"
        elif "捕" in pose or "食" in pose or "衔" in pose or "互动" in pose:
            pose = "捕食互动"
        elif "梳" in pose or "理" in pose:
            pose = "梳理"
        elif "停" in pose or "站" in pose or "栖" in pose:
            pose = "停栖"
        else:
            pose = "普通姿态"

    def _clamp_score(val: object, default: float = 5.0) -> float:
        try:
            return round(max(0.0, min(10.0, float(val))), 1)
        except (TypeError, ValueError):
            return default

    return Stage2Result(
        evaluated=True,
        head_angle=head_angle,
        eye_contact=bool(data.get("eye_contact", head_angle != "背影或无眼")),
        eye_clarity=eye_clarity,
        pose=pose,
        composition_score=_clamp_score(data.get("composition_score"), 5.0),
        background_score=_clamp_score(data.get("background_score"), 5.0),
        aesthetic_score=_clamp_score(data.get("aesthetic_score"), 5.0),
        summary=str(data.get("summary", "")).strip()[:60],
        raw_response=text,
    )


class Stage2VLMEvaluator:
    """Lazy-loaded Apple MLX-VLM evaluator for sharp candidate bird photos."""

    def __init__(self, model_id: str = DEFAULT_VLM_MODEL):
        self.model_id = model_id
        self._model = None
        self._processor = None
        self._config = None

    def load(self) -> None:
        if self._model is not None:
            return
        os.environ["HF_HOME"] = str(HF_CACHE_DIR)
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        logger.info("Loading MLX-VLM model: %s ...", self.model_id)
        self._model, self._processor = load(self.model_id)
        self._config = load_config(self.model_id)
        logger.info("MLX-VLM model loaded.")

    def evaluate(
        self,
        full_rgb: np.ndarray,
        head_crop_rgb: Optional[np.ndarray] = None,
    ) -> Stage2Result:
        self.load()
        import mlx.core as mx
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        # Compact dynamic resolution keeps visual tokens fast on Apple Silicon
        # while preserving composition (full) and eye/beak detail (head crop)
        full_img = _resize_pil(full_rgb, max_side=560)
        head_img = _resize_pil(head_crop_rgb if head_crop_rgb is not None else full_rgb, max_side=336)

        with tempfile.TemporaryDirectory(prefix="birdcull_vlm_") as tmpdir:
            p_full = str(Path(tmpdir) / "full.jpg")
            p_head = str(Path(tmpdir) / "head.jpg")
            full_img.save(p_full, format="JPEG", quality=88)
            head_img.save(p_head, format="JPEG", quality=92)
            image_paths = [p_full, p_head]

            formatted_prompt = apply_chat_template(
                self._processor,
                self._config,
                VLM_PROMPT,
                num_images=len(image_paths),
            )
            output = generate(
                self._model,
                self._processor,
                formatted_prompt,
                image=image_paths,
                max_tokens=180,
                temperature=0.0,
                verbose=False,
            )

        # Free MLX Metal cache between photos to prevent progressive slowdown in long batches
        mx.clear_cache()

        # mlx-vlm >=0.1.25 returns a GenerationResult object with `.text`; older versions return str
        raw_text = output.text if hasattr(output, "text") else str(output)
        return parse_vlm_json(raw_text)
