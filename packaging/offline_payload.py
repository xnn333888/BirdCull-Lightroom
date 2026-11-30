"""Install a ready-to-run Python tree and verified standard models from local files."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from birdcull.config import (
    DEFAULT_FLIGHT_MODEL,
    DEFAULT_KEYPOINT_MODEL,
    DEFAULT_YOLO_MODEL,
    FLIGHT_MODEL_SHA256,
    KEYPOINT_MODEL_SHA256,
    YOLO_MODEL_SHA256,
)
from birdcull.models_manager import sha256_file


def install(payload: Path, data_dir: Path) -> Path:
    models = {
        DEFAULT_YOLO_MODEL: YOLO_MODEL_SHA256,
        DEFAULT_KEYPOINT_MODEL: KEYPOINT_MODEL_SHA256,
        DEFAULT_FLIGHT_MODEL: FLIGHT_MODEL_SHA256,
    }
    for target, checksum in models.items():
        source = payload / "models" / target.name
        if not source.is_file() or sha256_file(source) != checksum:
            raise ValueError(f"Invalid bundled model: {source.name}")

    runtimes = data_dir / "runtimes"
    runtimes.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix="python-", dir=runtimes))
    marker = data_dir / "runtime-path"
    try:
        shutil.copytree(payload / "python", destination, symlinks=True, dirs_exist_ok=True)
        python = destination / Path(sys.executable).relative_to(payload / "python")
        if not python.is_file():
            raise FileNotFoundError(python)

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
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return python


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(install(Path(__file__).resolve().parent, Path(os.environ["BIRDCULL_DATA_DIR"])))
