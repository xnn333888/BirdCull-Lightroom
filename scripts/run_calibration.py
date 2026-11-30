#!/usr/bin/env python3
"""Run non-destructive calibration on a list of photos and generate report + visual contact sheet."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from birdcull.config import CullConfig
from birdcull.image_io import load_photo
from birdcull.pipeline import BirdCullPipeline


def _load_font(size: int = 18):
    for candidate in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_contact_sheet(results, out_path: Path, cols: int = 4) -> None:
    if not results:
        return
    ordered = sorted(results, key=lambda r: (r.overall_score, r.stage1.head_sharpness), reverse=True)
    cell_w, cell_h = 460, 390
    img_h = 285
    rows = math.ceil(len(ordered) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    font_b = _load_font(17)
    font_s = _load_font(14)

    for idx, r in enumerate(ordered):
        col = idx % cols
        row = idx // cols
        x0 = col * cell_w
        y0 = row * cell_h

        # Border color by pick_status
        border = (60, 200, 110) if r.pick_status == 1 else ((220, 75, 75) if r.pick_status == -1 else (110, 115, 130))
        draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 5, y0 + cell_h - 5], outline=border, width=3)

        try:
            photo = load_photo(r.path, max_long_side=800)
            pil = Image.fromarray(photo.rgb)
            # Draw bbox if detected
            if r.stage1.bbox:
                bx1, by1, bx2, by2 = r.stage1.bbox
                # Stage1 ran on max_long_side=2560; rescale proportionally
                full_p = load_photo(r.path, max_long_side=2560)
                sx = pil.width / float(full_p.width)
                sy = pil.height / float(full_p.height)
                pdraw = ImageDraw.Draw(pil)
                pdraw.rectangle(
                    [int(bx1 * sx), int(by1 * sy), int(bx2 * sx), int(by2 * sy)],
                    outline=(80, 240, 120),
                    width=3,
                )
                if r.stage1.head_bbox:
                    hx1, hy1, hx2, hy2 = r.stage1.head_bbox
                    pdraw.rectangle(
                        [int(hx1 * sx), int(hy1 * sy), int(hx2 * sx), int(hy2 * sy)],
                        outline=(255, 200, 50),
                        width=3,
                    )
            pil.thumbnail((cell_w - 20, img_h - 8), Image.Resampling.LANCZOS)
            px = x0 + (cell_w - pil.width) // 2
            py = y0 + 10 + (img_h - 8 - pil.height) // 2
            sheet.paste(pil, (px, py))
        except Exception as exc:
            draw.text((x0 + 16, y0 + 120), f"Preview err: {exc}", fill=(255, 100, 100), font=font_s)

        flag = {1: "PICK", 0: "KEEP", -1: "REJ"}.get(r.pick_status, "----")
        stars = "★" * r.rating + "☆" * (5 - r.rating)
        line1 = f"#{idx+1} {r.filename} | {flag} {stars} ({r.overall_score:.1f})"
        line2 = (
            f"锐度:{r.stage1.head_sharpness:.0f}({r.stage1.sharpness_tier}) "
            f"ISO:{r.iso or '?'} 连拍:{r.burst_id}#{r.burst_rank}/{r.burst_size}"
        )
        line3 = f"朝向:{r.stage2.head_angle} | 姿态:{r.stage2.pose} | 构/背/美:{r.stage2.composition_score:.0f}/{r.stage2.background_score:.0f}/{r.stage2.aesthetic_score:.0f}"
        line4 = (r.stage2.summary or r.summary)[:28]

        ty = y0 + img_h + 6
        draw.text((x0 + 12, ty), line1, fill=(245, 245, 250), font=font_b)
        draw.text((x0 + 12, ty + 24), line2, fill=(195, 215, 240), font=font_s)
        draw.text((x0 + 12, ty + 46), line3, fill=(240, 220, 140), font=font_s)
        draw.text((x0 + 12, ty + 68), line4, fill=(180, 185, 195), font=font_s)

    sheet.save(out_path, format="JPEG", quality=88)


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: run_calibration.py <output_dir> <photo1> [photo2 ...]")
        return 1

    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    photos = sys.argv[2:]

    cfg = CullConfig(mode="full", burst_gap_seconds=3.0, burst_top_k=1, prefer_front_facing=True, write_xmp=False)
    pipeline = BirdCullPipeline()

    t0 = time.time()

    def progress(done: int, total: int, phase: str, msg: str) -> None:
        elapsed = time.time() - t0
        print(f"[{elapsed:5.1f}s] [{phase}] ({done}/{total}) {msg}", flush=True)

    results = pipeline.run_batch(photos, config=cfg, progress_cb=progress)
    elapsed_total = time.time() - t0

    report_path = out_dir / "report.json"
    report_path.write_text(
        json.dumps(
            {
                "elapsed_seconds": round(elapsed_total, 2),
                "photo_count": len(results),
                "results": [r.model_dump() for r in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    sheet_path = out_dir / "contact_sheet.jpg"
    build_contact_sheet(results, sheet_path, cols=4)

    print(f"\n=== Completed {len(results)} photos in {elapsed_total:.1f}s ===")
    for r in sorted(results, key=lambda x: (x.overall_score, x.stage1.head_sharpness), reverse=True):
        flag = {1: "PICK", 0: "----", -1: "REJ "}.get(r.pick_status, "----")
        stars = "★" * r.rating + "☆" * (5 - r.rating)
        print(
            f"{flag} {stars} [{r.overall_score:5.1f}] sharp={r.stage1.head_sharpness:5.1f}({r.stage1.sharpness_tier}) "
            f"angle={r.stage2.head_angle} pose={r.stage2.pose} [{r.burst_id} #{r.burst_rank}/{r.burst_size}] "
            f"{r.filename} | {r.summary}"
        )
    print(f"\nReport: {report_path}")
    print(f"Contact sheet: {sheet_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
