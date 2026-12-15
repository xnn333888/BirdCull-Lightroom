"""Command-line interface for BirdCull (folder batch culling, server, model setup)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

from .config import (
    DEEP_BACKEND,
    DEEP_MODE_SUPPORTED,
    DEEP_UNSUPPORTED_MESSAGE,
    DEFAULT_VLM_MODEL,
    FAST_VLM_MODEL,
    IMAGE_EXTENSIONS,
    CullConfig,
)
from .models_manager import (
    ensure_flight_model,
    ensure_keypoint_model,
    ensure_species_model,
    ensure_vlm_model,
    ensure_yolo_model,
)


def _collect_photos(target: Path, recursive: bool = False) -> List[str]:
    if target.is_file():
        return [str(target.resolve())]
    iterator = target.rglob("*") if recursive else target.glob("*")
    files = [
        str(p.resolve())
        for p in sorted(iterator)
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return files


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "birdcull.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


def cmd_download_models(args: argparse.Namespace) -> int:
    if args.vlm != "none" and not DEEP_MODE_SUPPORTED:
        print(DEEP_UNSUPPORTED_MESSAGE + "（请使用 --vlm none）", file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    print(">>> 1/4 Checking YOLO11l-seg model ...")
    yolo_path = ensure_yolo_model(endpoint=args.hf_endpoint)
    print(f"    OK: {yolo_path}")

    print(">>> 2/4 Checking CUB-200 bird eye/beak keypoint model ...")
    kp_path = ensure_keypoint_model(endpoint=args.hf_endpoint)
    if kp_path:
        print(f"    OK: {kp_path}")
    else:
        print("    WARN: Keypoint model download failed; Stage 1 will fall back to YOLO segmentation mask sharpness.")

    print(">>> 3/4 Checking SuperFlier bird-in-flight model ...")
    fl_path = ensure_flight_model(endpoint=args.hf_endpoint)
    if fl_path:
        print(f"    OK: {fl_path}")
    else:
        print("    WARN: SuperFlier download failed; fast flight tagging will be skipped.")

    print(">>> 3b/4 Checking BioCLIP 2 bird species model (China list) ...")
    sp_path = ensure_species_model(endpoint=args.hf_endpoint)
    if sp_path:
        print(f"    OK: {sp_path}")
    else:
        print("    WARN: Species model download failed; species keywords will be skipped.")

    if args.require_standard and not (kp_path and fl_path and sp_path):
        print("标准筛片模型下载不完整。请检查网络后重试。", file=sys.stderr)
        return 1

    if args.vlm != "none" and DEEP_BACKEND == "llama":
        print(">>> 4/4 Pre-downloading optional deep-review model (Qwen2.5-VL-7B GGUF, ~6 GB) ...")
        from .models_manager import ensure_gguf_vlm_model

        print(f"    OK: {ensure_gguf_vlm_model(endpoint=args.hf_endpoint)[0]}")
    elif args.vlm != "none":
        model_id = DEFAULT_VLM_MODEL if args.vlm == "7b" else FAST_VLM_MODEL
        print(f">>> 4/4 Pre-downloading optional Apple MLX VLM model ({model_id}) ...")
        vlm_path = ensure_vlm_model(model_id=model_id, endpoint=args.hf_endpoint)
        print(f"    OK: {vlm_path}")
    else:
        print(">>> 4/4 Skipped optional VLM download (--vlm none).")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    if args.mode in ("deep", "full") and not DEEP_MODE_SUPPORTED:
        print(DEEP_UNSUPPORTED_MESSAGE, file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    from .pipeline import BirdCullPipeline

    target = Path(args.path).expanduser().resolve()
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    photos = _collect_photos(target, recursive=args.recursive)
    if not photos:
        print(f"No supported photos found in {target}")
        return 0

    model_id = FAST_VLM_MODEL if args.vlm_size == "3b" else DEFAULT_VLM_MODEL
    cfg = CullConfig(
        mode=args.mode,
        vlm_model=model_id,
        burst_gap_seconds=args.burst_gap,
        burst_top_k=args.top_k,
        prefer_front_facing=not args.no_front_boost,
        write_xmp=args.xmp,
    )

    pipeline = BirdCullPipeline()

    def _progress(done: int, total: int, phase: str, msg: str) -> None:
        print(f"[{phase}] ({done}/{total}) {msg}")

    results = pipeline.run_batch(photos, config=cfg, progress_cb=_progress)

    print("\n=== BirdCull Results ===")
    for r in results:
        flag = {1: "PICK", 0: "----", -1: "REJ "}.get(r.pick_status, "----")
        stars = "★" * r.rating + "☆" * (5 - r.rating)
        print(
            f"{flag} {stars} [{r.overall_score:5.1f}] [{r.burst_id} #{r.burst_rank}/{r.burst_size}] "
            f"{r.filename} | {r.summary}"
        )

    if args.json_out:
        out_path = Path(args.json_out).expanduser().resolve()
        out_path.write_text(
            json.dumps([r.model_dump() for r in results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved JSON report to: {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="birdcull", description="Local AI Bird Photography Culling Engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start local HTTP API server for Lightroom Classic plugin")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.set_defaults(func=cmd_serve)

    p_dl = sub.add_parser("download-models", help="Download and verify required local AI models")
    p_dl.add_argument("--vlm", choices=["7b", "3b", "none"], default="7b")
    p_dl.add_argument("--require-standard", action="store_true", help="Fail if any standard model is unavailable")
    p_dl.add_argument("--hf-endpoint", default=None, help="Optional HF mirror e.g. https://hf-mirror.com")
    p_dl.set_defaults(func=cmd_download_models)

    p_scan = sub.add_parser("scan", help="Batch-cull a photo folder and optionally write .xmp sidecars")
    p_scan.add_argument("path", help="Photo file or folder path")
    p_scan.add_argument("--mode", choices=["standard", "precise", "deep", "fast", "full"], default="standard")
    p_scan.add_argument("--vlm-size", choices=["7b", "3b"], default="7b")
    p_scan.add_argument("--burst-gap", type=float, default=3.0)
    p_scan.add_argument("--top-k", type=int, default=2)
    p_scan.add_argument("--no-front-boost", action="store_true")
    p_scan.add_argument("--xmp", action="store_true", help="Write non-destructive .xmp sidecars")
    p_scan.add_argument("--recursive", action="store_true")
    p_scan.add_argument("--json-out", default=None)
    p_scan.set_defaults(func=cmd_scan)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
