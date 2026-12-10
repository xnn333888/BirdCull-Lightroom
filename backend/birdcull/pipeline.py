"""End-to-end bird culling pipeline with concurrent RAW prefetching."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np

from .burst_grouper import BurstItem, group_bursts
from .config import CullConfig, PhotoCullResult
from .image_io import PhotoData, load_photo
from .scorer import finalize_batch_rankings
from .stage1_detector import Stage1Detector
from .stage2_vlm import Stage2VLMEvaluator
from .xmp_writer import write_xmp_sidecar

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str, str], None]
ItemCallback = Callable[[str, Optional[PhotoCullResult]], None]
CancelCheck = Callable[[], bool]


# Stage 2 VLM only looks at a ~560px overview, so keep a small copy instead of the 2048px preview
VLM_CACHE_LONG_SIDE = 768


def _shrink_for_vlm_cache(rgb: np.ndarray, max_side: int = VLM_CACHE_LONG_SIDE) -> np.ndarray:
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return rgb
    scale = max_side / float(long_side)
    return cv2.resize(
        rgb,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


class BirdCullPipeline:
    """Reusable pipeline keeping fast GPU models warm across requests, with idle auto-unload."""

    PREFETCH_WORKERS = 6
    PREFETCH_WINDOW = 12
    # Precise mode keeps full-resolution decodes (~130MB each for 45MP), so prefetch fewer
    PRECISE_PREFETCH_WORKERS = 4
    PRECISE_PREFETCH_WINDOW = 5

    def __init__(self):
        self.stage1 = Stage1Detector()
        self._vlm_evaluators: dict[str, Stage2VLMEvaluator] = {}

    def _get_vlm(self, model_id: str) -> Stage2VLMEvaluator:
        if model_id not in self._vlm_evaluators:
            self._vlm_evaluators[model_id] = Stage2VLMEvaluator(model_id=model_id)
        return self._vlm_evaluators[model_id]

    @property
    def has_loaded_models(self) -> bool:
        return (
            self.stage1._yolo is not None
            or self.stage1._kp_model is not None
            or self.stage1._flight_model is not None
            or any(ev._model is not None for ev in self._vlm_evaluators.values())
        )

    def unload_models(self) -> None:
        """Unload YOLO, keypoint, flight, and MLX-VLM weights to free unified memory when idle."""
        import gc

        if not self.has_loaded_models:
            return
        logger.info("Idle timeout reached; unloading AI models to free memory...")
        self.stage1._yolo = None
        self.stage1._kp_model = None
        self.stage1._kp_checked = False
        self.stage1._flight_model = None
        self.stage1._flight_checked = False
        self.stage1.release_gpu_cache()

        had_vlm = any(ev._model is not None for ev in self._vlm_evaluators.values())
        self._vlm_evaluators.clear()
        gc.collect()
        if had_vlm:
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:
                pass
        logger.info("All AI models unloaded cleanly.")

    def run_batch(
        self,
        paths: List[str],
        config: Optional[CullConfig] = None,
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
        item_cb: Optional[ItemCallback] = None,
    ) -> List[PhotoCullResult]:
        cfg = config or CullConfig()
        use_vlm = cfg.mode in ("deep", "full")
        precise = cfg.mode == "precise"
        workers = self.PRECISE_PREFETCH_WORKERS if precise else self.PREFETCH_WORKERS
        window = self.PRECISE_PREFETCH_WINDOW if precise else self.PREFETCH_WINDOW
        loader = partial(load_photo, keep_full=precise)
        total = len(paths)
        results: List[PhotoCullResult] = []
        # idx -> (path, downscaled overview RGB, head crop) for Stage 2 candidates
        loaded_cache: dict[int, tuple[Path, np.ndarray, Optional[np.ndarray]]] = {}
        burst_items: List[BurstItem] = []

        # --- Pass 1: Concurrent RAW/JPEG prefetch + Fast GPU All-in-One Analysis ---
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending: dict[int, object] = {}
            next_submit = 0

            def _refill() -> None:
                nonlocal next_submit
                while next_submit < total and len(pending) < window:
                    pending[next_submit] = pool.submit(loader, paths[next_submit])
                    next_submit += 1

            _refill()

            for idx in range(total):
                if cancel_check and cancel_check():
                    logger.info("Batch cancelled during Stage 1 at %d/%d", idx, total)
                    for fut in pending.values():
                        fut.cancel()
                    break

                raw_path = paths[idx]
                p = Path(raw_path)
                if item_cb:
                    item_cb(str(p), None)
                if progress_cb:
                    progress_cb(idx + 1, total, "stage1", f"正在识别: {p.name}")

                res = PhotoCullResult(path=str(p), filename=p.name)
                fut = pending.pop(idx)
                _refill()

                try:
                    photo: PhotoData = fut.result()
                    res.capture_timestamp = photo.capture_timestamp
                    res.camera_key = photo.camera_key
                    res.iso = photo.iso

                    s1_out = self.stage1.analyze(
                        photo,
                        conf_threshold=cfg.bird_conf_threshold,
                        need_head_crop=use_vlm,
                        precise=precise,
                    )
                    photo.full_rgb = None  # free the full-res decode right away
                    res.stage1 = s1_out.result

                    burst_items.append(
                        BurstItem(
                            index=idx,
                            path=str(p),
                            timestamp=photo.capture_timestamp,
                            camera_key=photo.camera_key,
                            dhash=photo.dhash,
                        )
                    )

                    if (
                        use_vlm
                        and res.stage1.bird_detected
                        and res.stage1.head_sharpness >= cfg.stage1_min_sharpness_for_vlm
                    ):
                        res.stage1.passed_to_vlm = True
                        loaded_cache[idx] = (p, _shrink_for_vlm_cache(photo.rgb), s1_out.head_crop)
                        res.decision_reason = (
                            f"初筛通过（{res.stage1.sharpness_tier} {res.stage1.head_sharpness:.0f} · "
                            f"{res.stage1.head_angle_fast}），等待深度精评..."
                        )
                    elif not res.stage1.bird_detected:
                        res.pick_status = -1
                        res.decision_reason = "排除理由：未检测到清晰鸟类主体。"
                    elif res.stage1.sharpness_tier == "模糊":
                        res.pick_status = -1
                        res.decision_reason = f"排除理由：头部模糊（锐度 {res.stage1.head_sharpness:.0f} < 260）。"
                    else:
                        pose_txt = "飞版展翅" if res.stage1.is_flying else "停栖"
                        res.decision_reason = (
                            f"已识别：{res.stage1.sharpness_tier}({res.stage1.head_sharpness:.0f}) · "
                            f"{res.stage1.head_angle_fast} · {pose_txt} · 背景{res.stage1.background_score:.1f}/10"
                        )
                except Exception as exc:
                    logger.exception("Failed Stage 1 on %s", raw_path)
                    res.error = str(exc)
                    res.decision_reason = f"读取或分析失败：{exc}"

                results.append(res)
                if item_cb:
                    item_cb(str(p), res)

        # --- Pass 2: Burst Grouping ---
        burst_map = group_bursts(burst_items, max_gap_seconds=cfg.burst_gap_seconds)
        for idx, (burst_id, burst_size) in burst_map.items():
            if idx < len(results):
                results[idx].burst_id = burst_id
                results[idx].burst_size = burst_size

        # --- Pass 3: Optional Deep MLX-VLM (only when mode == deep/full) ---
        if use_vlm and loaded_cache:
            self.stage1.release_gpu_cache()
            by_burst: dict[str, list[int]] = {}
            for idx in loaded_cache:
                bid = results[idx].burst_id or str(idx)
                by_burst.setdefault(bid, []).append(idx)

            cand_indices: list[int] = []
            for bid, idxs in by_burst.items():
                idxs_sorted = sorted(
                    idxs,
                    key=lambda i: results[i].stage1.head_sharpness,
                    reverse=True,
                )
                keep = idxs_sorted[: cfg.max_vlm_per_burst]
                for dropped in idxs_sorted[cfg.max_vlm_per_burst :]:
                    results[dropped].stage1.passed_to_vlm = False
                    loaded_cache.pop(dropped, None)
                cand_indices.extend(keep)
            cand_indices.sort()

            vlm = self._get_vlm(cfg.vlm_model)
            cand_total = len(cand_indices)
            for c_i, idx in enumerate(cand_indices, start=1):
                if cancel_check and cancel_check():
                    logger.info("Batch cancelled during Stage 2 at %d/%d", c_i, cand_total)
                    break

                photo_path, overview_rgb, head_crop = loaded_cache[idx]
                if item_cb:
                    item_cb(str(photo_path), None)
                if progress_cb:
                    progress_cb(
                        c_i,
                        cand_total,
                        "stage2",
                        f"深度 AI 精评 ({c_i}/{cand_total}): {photo_path.name}",
                    )
                try:
                    results[idx].stage2 = vlm.evaluate(overview_rgb, head_crop)
                    s2 = results[idx].stage2
                    results[idx].decision_reason = (
                        f"深度精评完成：{s2.head_angle} · {s2.pose} · "
                        f"构图{s2.composition_score:.0f}/背景{s2.background_score:.0f}/美感{s2.aesthetic_score:.0f}"
                    )
                except Exception as exc:
                    logger.exception("Stage 2 VLM failed on %s", photo_path)
                    results[idx].stage2.summary = f"VLM 跳过: {exc}"
                if item_cb:
                    item_cb(str(photo_path), results[idx])

            loaded_cache.clear()

        # --- Pass 4: Final Burst-Relative Ranking & Explicit Reasons ---
        finalize_batch_rankings(results, cfg)

        # --- Pass 5: Optional XMP Sidecar Writing ---
        if cfg.write_xmp:
            for r in results:
                if not r.error:
                    try:
                        write_xmp_sidecar(r)
                    except Exception as exc:
                        logger.warning("Failed to write XMP for %s: %s", r.path, exc)

        return results
