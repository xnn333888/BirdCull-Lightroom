"""Install a ready-to-run Python tree and verified standard models from local files."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

from birdcull.config import (
    DEFAULT_FLIGHT_MODEL,
    DEFAULT_KEYPOINT_MODEL,
    DEFAULT_SPECIES_MODEL,
    DEFAULT_YOLO_MODEL,
    FLIGHT_MODEL_SHA256,
    KEYPOINT_MODEL_SHA256,
    SPECIES_MODEL_SHA256,
    YOLO_MODEL_SHA256,
)
from birdcull.models_manager import sha256_file


def _install_models_and_marker(
    payload: Path,
    data_dir: Path,
    python: Path,
    models: dict[Path, str],
) -> None:
    marker = data_dir / "runtime-path"
    with tempfile.TemporaryDirectory(dir=data_dir) as staging_dir:
        staging = Path(staging_dir)
        for target, checksum in models.items():
            if target.is_file() and sha256_file(target) == checksum:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            staged = staging / target.name
            shutil.copyfile(payload / "models" / target.name, staged)
            staged.replace(target)

        staged_marker = staging / marker.name
        staged_marker.write_text(str(python) + "\n", encoding="utf-8")
        staged_marker.replace(marker)


def _install_llama(payload: Path, data_dir: Path) -> None:
    """Windows NVIDIA edition: put the bundled llama.cpp server in data_dir/llama.

    The standard edition carries no llama directory, so installing it over the
    NVIDIA edition removes deep review again.
    """
    source = payload / "llama"
    target = data_dir / "llama"
    if not source.is_dir():
        shutil.rmtree(target, ignore_errors=True)
        return
    staged = data_dir / "llama.new"
    shutil.rmtree(staged, ignore_errors=True)
    shutil.copytree(source, staged)
    shutil.rmtree(target, ignore_errors=True)
    staged.replace(target)


def install(payload: Path, data_dir: Path, *, in_place_runtime: bool = False) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    models = {
        DEFAULT_YOLO_MODEL: YOLO_MODEL_SHA256,
        DEFAULT_KEYPOINT_MODEL: KEYPOINT_MODEL_SHA256,
        DEFAULT_FLIGHT_MODEL: FLIGHT_MODEL_SHA256,
        DEFAULT_SPECIES_MODEL: SPECIES_MODEL_SHA256,
    }
    for target, checksum in models.items():
        source = payload / "models" / target.name
        if not source.is_file() or sha256_file(source) != checksum:
            raise ValueError(f"Invalid bundled model: {source.name}")

    if in_place_runtime:
        # Keep the bundled Python inside BirdCull.app so macOS does not duplicate
        # ~2 GB of executables or attach fresh unapproved quarantine tags outside the app.
        python = Path(sys.executable)
        if not python.is_file():
            raise FileNotFoundError(python)
        _install_models_and_marker(payload, data_dir, python, models)
        return python

    _install_llama(payload, data_dir)
    runtimes = data_dir / "runtimes"
    runtimes.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix="python-", dir=runtimes))
    try:
        shutil.copytree(payload / "python", destination, symlinks=True, dirs_exist_ok=True)
        python = destination / Path(sys.executable).relative_to(payload / "python")
        if not python.is_file():
            raise FileNotFoundError(python)
        _install_models_and_marker(payload, data_dir, python, models)
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return python


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Install bundled BirdCull runtime and models.")
    parser.add_argument(
        "--in-place-runtime",
        action="store_true",
        help="Use the bundled Python executable in place instead of copying the runtime tree.",
    )
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    print(
        install(
            Path(__file__).resolve().parent,
            Path(os.environ["BIRDCULL_DATA_DIR"]),
            in_place_runtime=args.in_place_runtime,
        )
    )


if __name__ == "__main__":
    main()
