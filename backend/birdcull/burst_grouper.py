"""Burst sequence grouping using EXIF timestamps and perceptual dHash similarity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .image_io import hamming_distance


@dataclass
class BurstItem:
    index: int
    path: str
    timestamp: Optional[float]
    camera_key: str
    dhash: int


def group_bursts(
    items: List[BurstItem],
    max_gap_seconds: float = 3.0,
    tight_gap_seconds: float = 0.5,
    max_phash_distance: int = 18,
) -> Dict[int, tuple[str, int]]:
    """
    Group photos into burst sequences.

    Returns a mapping: original_index -> (burst_id, burst_size).
    - Photos shot within `tight_gap_seconds` (e.g. <=0.5s) from the same camera are always grouped.
    - Photos shot within `max_gap_seconds` (e.g. 0.5s..3.0s) are grouped if visually similar (dHash).
    """
    if not items:
        return {}

    sorted_items = sorted(
        items,
        key=lambda x: (x.camera_key, x.timestamp if x.timestamp is not None else float("inf"), x.index),
    )

    groups: List[List[BurstItem]] = []
    current_group: List[BurstItem] = [sorted_items[0]]

    for item in sorted_items[1:]:
        prev = current_group[-1]
        same_camera = item.camera_key == prev.camera_key
        same_burst = False

        if same_camera and item.timestamp is not None and prev.timestamp is not None:
            gap = abs(item.timestamp - prev.timestamp)
            if gap <= tight_gap_seconds:
                same_burst = True
            elif gap <= max_gap_seconds:
                dist = hamming_distance(item.dhash, prev.dhash)
                if dist <= max_phash_distance:
                    same_burst = True

        if same_burst:
            current_group.append(item)
        else:
            groups.append(current_group)
            current_group = [item]

    groups.append(current_group)

    result: Dict[int, tuple[str, int]] = {}
    for g_idx, grp in enumerate(groups, start=1):
        burst_id = f"B{g_idx:03d}"
        size = len(grp)
        for member in grp:
            result[member.index] = (burst_id, size)
    return result
