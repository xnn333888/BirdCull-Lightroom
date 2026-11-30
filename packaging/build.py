"""Assemble the online installer payloads for macOS and Windows."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=("macos", "windows"))
    parser.add_argument("--native", action="store_true", help="Also build a DMG or Setup.exe on the host OS")
    args = parser.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    suffix = "macos" if args.platform == "macos" else "windows-x64-cpu"
    name = f"BirdCull-{version}-{suffix}-setup"
    dist = ROOT / "dist"
    stage = ROOT / "build" / name
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(ROOT / "packaging" / args.platform, stage)
    if args.platform == "macos":
        for script in ("Install.command", "OpenBirdCull"):
            (stage / script).chmod(0o755)
    payload = stage / "payload"
    shutil.copytree(ROOT / "plugin", payload / "plugin")
    shutil.copy2(ROOT / "LICENSE", stage / "LICENSE")
    shutil.copy2(ROOT / "README.md", stage / "README.md")
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(payload)],
        cwd=ROOT,
        check=True,
    )
    dist.mkdir(exist_ok=True)
    zip_path = Path(shutil.make_archive(str(dist / name), "zip", stage.parent, stage.name))
    assets = [zip_path]
    if args.native:
        if args.platform == "macos":
            image = dist / f"{name}.dmg"
            subprocess.run(
                ["hdiutil", "create", "-ov", "-format", "UDZO", "-volname", "BirdCull",
                 "-srcfolder", str(stage), str(image)],
                check=True,
            )
            assets.append(image)
        else:
            prefix = "/" if sys.platform == "win32" else "-"
            subprocess.run(
                ["makensis", f"{prefix}DBirdCullVersion={version}", f"{prefix}DOutputDirectory={dist}",
                 str(stage / "BirdCull.nsi")],
                check=True,
            )
            assets.append(dist / f"{name}.exe")
    for path in assets:
        with path.open("rb") as asset:
            digest = hashlib.file_digest(asset, "sha256").hexdigest()
        path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="ascii")
        print(path)


if __name__ == "__main__":
    main()
