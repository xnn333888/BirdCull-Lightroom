#!/usr/bin/env python3
"""Re-score a saved calibration report with latest rules and write non-destructive .xmp sidecars."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from birdcull.config import CullConfig, PhotoCullResult
from birdcull.scorer import finalize_batch_rankings
from birdcull.xmp_writer import write_xmp_sidecar


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: apply_xmp_from_report.py <report.json>")
        return 1

    report_path = Path(sys.argv[1]).resolve()
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    records = raw["results"] if isinstance(raw, dict) and "results" in raw else raw
    items = [PhotoCullResult(**r) for r in records]

    ranked = finalize_batch_rankings(items, CullConfig(burst_top_k=1, prefer_front_facing=True))

    out_json = report_path.parent / "report_calibrated.json"
    out_json.write_text(
        json.dumps([r.model_dump() for r in ranked], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    written = 0
    for r in ranked:
        if r.error:
            continue
        xmp_path = write_xmp_sidecar(r)
        written += 1
        flag = {1: "PICK", 0: "----", -1: "REJ "}[r.pick_status]
        stars = "★" * r.rating + "☆" * (5 - r.rating)
        print(f"Wrote {xmp_path.name}: {flag} {stars} [{r.overall_score:5.1f}] angle={r.stage2.head_angle} pose={r.stage2.pose}")

    print(f"\nDone: wrote {written} non-destructive .xmp sidecars (original .NEF files untouched).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
