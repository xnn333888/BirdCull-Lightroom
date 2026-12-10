"""Score aggregation, burst-relative ranking, star rating, pick/reject flags, and Chinese keywords."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import List

from .config import CullConfig, PhotoCullResult
from .species_id import KEYWORD_MIN_PROB

KEYWORD_ROOT = "鸟类筛片"


def reconcile_head_angle_with_keypoints(result: PhotoCullResult) -> None:
    """
    Physics guardrail: if Stage 1 CUB-200 keypoints clearly detect only ONE eye
    (strong single eye >= 0.50, opposite eye < 0.20), the bird is physically in side profile
    and cannot be '正面直视' even if a VLM had prompt-order bias.
    """
    s1 = result.stage1
    s2 = result.stage2
    if not s2.evaluated or s2.head_angle != "正面直视":
        return
    hi_eye = max(s1.left_eye_vis, s1.right_eye_vis)
    lo_eye = min(s1.left_eye_vis, s1.right_eye_vis)
    if s1.visible_eye in ("left", "right") and hi_eye >= 0.50 and lo_eye < 0.20:
        s2.head_angle = "侧脸有眼神"


def effective_head_angle(result: PhotoCullResult) -> str:
    if result.stage2.evaluated and result.stage2.head_angle != "未评估":
        return result.stage2.head_angle
    return result.stage1.head_angle_fast


def effective_pose(result: PhotoCullResult) -> str:
    if result.stage2.evaluated and result.stage2.pose != "未评估":
        return result.stage2.pose
    if not result.stage1.bird_detected:
        return "未评估"
    return "飞版展翅" if result.stage1.is_flying else "停栖"


def effective_background_score(result: PhotoCullResult) -> float:
    if result.stage2.evaluated and result.stage2.background_score > 0:
        return result.stage2.background_score
    return result.stage1.background_score


def compute_single_score(result: PhotoCullResult, config: CullConfig) -> float:
    """Compute 0-100 composite quality score from Stage 1 all-in-one signals (+ optional Stage 2 VLM)."""
    reconcile_head_angle_with_keypoints(result)
    s1 = result.stage1
    s2 = result.stage2

    if not s1.bird_detected:
        return 0.0

    sharp_norm = min(100.0, max(0.0, (s1.head_sharpness / 700.0) * 100.0))

    if s1.bird_area_ratio >= 0.04:
        size_bonus = 4.0
    elif s1.bird_area_ratio >= 0.015:
        size_bonus = 1.0
    elif s1.bird_area_ratio >= 0.008:
        size_bonus = -4.0
    else:
        size_bonus = -10.0

    angle = effective_head_angle(result)
    pose = effective_pose(result)

    angle_scores = {
        "正面直视": 96.0 if config.prefer_front_facing else 86.0,
        "回眸": 90.0,
        "侧脸有眼神": 80.0 if config.prefer_front_facing else 86.0,
        "背影或无眼": 28.0,
        "未评估": 72.0,
    }
    angle_score = angle_scores.get(angle, 72.0)

    pose_bonus = {
        "飞版展翅": 8.0,
        "捕食互动": 8.0,
        "梳理": 4.0,
        "停栖": 1.0,
        "普通姿态": 0.0,
    }.get(pose, 0.0)

    if not s2.evaluated:
        # Standard fast all-in-one scoring (YOLO + Eye Keypoints + SuperFlier + Mask Bokeh + Framing)
        bg_100 = (s1.background_score if s1.background_score > 0 else 6.0) * 10.0
        frame_100 = (s1.framing_score if s1.framing_score > 0 else 6.5) * 10.0
        composite = (
            sharp_norm * 0.44
            + angle_score * 0.20
            + bg_100 * 0.22
            + frame_100 * 0.14
            + pose_bonus * 0.5
            + size_bonus * 0.7
        )
        return round(max(0.0, min(100.0, composite)), 1)

    # Deep VLM mode
    if s2.eye_contact and angle != "背影或无眼":
        angle_score = min(100.0, angle_score + 4.0)

    clarity_adj = {
        "极锐": 6.0,
        "清晰": 1.0,
        "偏软": -12.0,
        "不可见": -18.0,
    }.get(s2.eye_clarity, 0.0)

    aesthetic_100 = (
        s2.composition_score * 0.30
        + s2.background_score * 0.35
        + s2.aesthetic_score * 0.35
    ) * 10.0

    composite = (
        sharp_norm * 0.36
        + angle_score * 0.22
        + aesthetic_100 * 0.42
        + clarity_adj
        + pose_bonus * 0.5
        + size_bonus
    )
    return round(max(0.0, min(100.0, composite)), 1)


def build_keywords(result: PhotoCullResult) -> List[str]:
    """Generate Chinese hierarchical Lightroom keywords (separator '>')."""
    kws: List[str] = []
    s1 = result.stage1
    s2 = result.stage2

    if not s1.bird_detected:
        kws.append(f"{KEYWORD_ROOT}>清晰度>无鸟主体")
        return kws

    kws.append(f"{KEYWORD_ROOT}>清晰度>{s1.sharpness_tier}")

    if result.species_zh and result.species_confidence >= KEYWORD_MIN_PROB:
        kws.append(f"{KEYWORD_ROOT}>鸟种>{result.species_zh}")

    angle = effective_head_angle(result)
    if angle and angle != "未评估":
        kws.append(f"{KEYWORD_ROOT}>朝向>{angle}")
    if s2.evaluated and s2.eye_contact:
        kws.append(f"{KEYWORD_ROOT}>朝向>有眼神光")

    pose = effective_pose(result)
    if pose and pose != "未评估":
        kws.append(f"{KEYWORD_ROOT}>姿态>{pose}")

    bg = effective_background_score(result)
    if bg >= 7.5:
        kws.append(f"{KEYWORD_ROOT}>画质>背景干净")

    if result.is_burst_best and result.burst_size >= 2:
        kws.append(f"{KEYWORD_ROOT}>连拍>连拍精选")

    return kws


DETAIL_ADJ_PER_HALVING = 6.0
DETAIL_ADJ_MAX_PENALTY = 10.0


def apply_detail_sharpness_adjustment(group: List[PhotoCullResult]) -> None:
    """Precise mode: within one burst, penalise frames whose full-res eye detail trails the best frame.

    The preview-based sharpness score can't separate "eye exactly in focus" from "nearly in focus";
    the full-resolution detail measure can, but it is only comparable between frames of the same
    scene, so it adjusts scores relative to the burst's sharpest frame (-6 per halving, max -10).
    """
    measured = [r for r in group if r.stage1.bird_detected and r.stage1.detail_sharpness > 0]
    if len(measured) < 2:
        return
    best = max(r.stage1.detail_sharpness for r in measured)
    for r in measured:
        ratio = r.stage1.detail_sharpness / best
        adj = max(-DETAIL_ADJ_MAX_PENALTY, DETAIL_ADJ_PER_HALVING * math.log2(ratio))
        r.overall_score = round(max(0.0, min(100.0, r.overall_score + adj)), 1)


def detail_ratio_in_group(item: PhotoCullResult, group: List[PhotoCullResult]) -> float:
    vals = [r.stage1.detail_sharpness for r in group if r.stage1.bird_detected and r.stage1.detail_sharpness > 0]
    if len(vals) < 2 or item.stage1.detail_sharpness <= 0:
        return 1.0
    return item.stage1.detail_sharpness / max(vals)


def finalize_batch_rankings(results: List[PhotoCullResult], config: CullConfig) -> List[PhotoCullResult]:
    """
    Score every photo, rank within each burst group, and assign stars, pick/reject flags,
    keywords, and explicit Chinese keep/not-keep/reject reasons.
    """
    for r in results:
        if r.error:
            continue
        r.overall_score = compute_single_score(r, config)

    by_burst: dict[str, List[PhotoCullResult]] = defaultdict(list)
    for r in results:
        if r.error:
            continue
        bid = r.burst_id or r.path
        by_burst[bid].append(r)

    for bid, group in by_burst.items():
        apply_detail_sharpness_adjustment(group)
        group_sorted = sorted(
            group,
            key=lambda x: (x.overall_score, x.stage1.head_sharpness),
            reverse=True,
        )
        winner = group_sorted[0]
        for rank, item in enumerate(group_sorted, start=1):
            item.burst_rank = rank
            item.burst_size = len(group_sorted)

            angle = effective_head_angle(item)
            pose = effective_pose(item)
            bg = effective_background_score(item)

            if not item.stage1.bird_detected:
                item.rating = 0
                item.pick_status = -1
            elif item.stage1.sharpness_tier == "模糊":
                item.rating = 1
                item.pick_status = -1
            elif angle == "背影或无眼" and item.overall_score < 55.0:
                item.rating = 1
                item.pick_status = -1
            else:
                if item.overall_score >= 84.0:
                    item.rating = 5
                elif item.overall_score >= 72.0:
                    item.rating = 4
                elif item.overall_score >= 58.0:
                    item.rating = 3
                elif item.overall_score >= 44.0:
                    item.rating = 2
                else:
                    item.rating = 1

                if len(group_sorted) >= 2:
                    if rank <= config.burst_top_k and item.rating >= 3:
                        item.is_burst_best = True
                        item.pick_status = 1
                    elif rank > config.burst_top_k and item.rating >= 4:
                        item.rating = max(2, item.rating - 1)
                        item.pick_status = 0
                    else:
                        item.pick_status = 0
                else:
                    item.is_burst_best = item.rating >= 4
                    item.pick_status = 1 if item.rating >= 4 else (0 if item.rating >= 2 else -1)

            item.keywords = build_keywords(item)

            # Compose concise summary + explicit keep / not-keep / reject reason
            if not item.stage1.bird_detected:
                item.summary = "未检测到清晰鸟类主体"
                item.decision_reason = "排除理由：未检测到清晰鸟类主体（空拍、严重脱焦或遮挡）。"
            elif item.stage1.sharpness_tier == "模糊":
                item.summary = f"模糊（锐度{item.stage1.head_sharpness:.0f}）"
                item.decision_reason = (
                    f"排除理由：鸟头模糊（锐度 {item.stage1.head_sharpness:.0f} < 260 清晰门槛）。"
                )
            elif item.pick_status == -1:
                if angle == "背影或无眼":
                    item.decision_reason = f"排除理由：背影或无清晰鸟眼，综合分仅 {item.overall_score:.1f}。"
                else:
                    item.decision_reason = (
                        f"排除理由：综合质量偏低（{item.overall_score:.1f}分，锐度{item.stage1.head_sharpness:.0f}）。"
                    )
                item.summary = item.decision_reason
            elif item.pick_status == 1:
                highlights = [f"{item.stage1.sharpness_tier}({item.stage1.head_sharpness:.0f})"]
                if angle != "未评估":
                    highlights.append(angle)
                if pose not in ("未评估", "普通姿态"):
                    highlights.append(pose)
                if bg >= 7.5:
                    highlights.append(f"背景虚化干净({bg:.1f}/10)")
                if item.stage2.evaluated and item.stage2.summary:
                    highlights.append(item.stage2.summary)
                win_prefix = (
                    f"连拍组 {item.burst_id} 第{rank}/{len(group_sorted)}胜出"
                    if len(group_sorted) >= 2
                    else "单张精选"
                )
                item.decision_reason = f"留用理由：{win_prefix}；" + "，".join(highlights) + "。"
                item.summary = item.decision_reason
            else:
                reasons = []
                if len(group_sorted) >= 2 and rank > config.burst_top_k:
                    reasons.append(
                        f"连拍组 {item.burst_id} 第{rank}/{len(group_sorted)}，已有更优的 {winner.filename}"
                        f"（{winner.overall_score:.1f}分/锐度{winner.stage1.head_sharpness:.0f}）胜出"
                    )
                detail_ratio = detail_ratio_in_group(item, group_sorted)
                if detail_ratio < 0.8:
                    reasons.append(f"原图眼部细节仅为组内最清晰一张的 {detail_ratio*100:.0f}%")
                if item.stage1.bird_area_ratio < 0.01:
                    reasons.append(f"主体偏小({item.stage1.bird_area_ratio*100:.1f}%)")
                if bg > 0 and bg < 6.0:
                    reasons.append(f"背景较杂乱({bg:.1f}/10)")
                if not reasons:
                    reasons.append(f"清晰可用但综合分 {item.overall_score:.1f} 未达 4 星精选线")
                item.decision_reason = "不留用理由：" + "；".join(reasons) + "。"
                item.summary = item.decision_reason

    return results
