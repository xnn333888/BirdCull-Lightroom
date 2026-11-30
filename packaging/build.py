"""Build a native BirdCull installer with Python, dependencies and standard models."""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
INSTALLER_APP = """on run
    set installerPath to (POSIX path of (path to me)) & "Contents/Resources/installer/Install.command"
    display dialog "安装 BirdCull 和 Lightroom Classic 插件？" buttons {"取消", "安装"} default button "安装" cancel button "取消" with title "BirdCull 安装"
    try
        do shell script "/bin/bash " & quoted form of installerPath
        display dialog "安装完成。请重启 Lightroom Classic 以加载 BirdCull 插件。" buttons {"完成"} default button "完成" with title "BirdCull"
    on error messageText
        display alert "BirdCull 安装失败" message messageText as critical
    end try
end run
"""


def build_runtime(payload: Path, scratch: Path, macos: bool, intel: bool) -> Path:
    managed = scratch / "managed"
    env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(managed), "UV_LINK_MODE": "copy"}
    version = "3.11" if intel else "3.12"
    subprocess.run(["uv", "python", "install", version, "--no-bin", "--no-registry"], env=env, check=True)
    source = Path(subprocess.check_output(
        ["uv", "python", "find", "--managed-python", "--no-project", version], env=env, text=True,
    ).strip())
    runtime = payload / "python"
    base = source.parent.parent if macos else source.parent
    # Keep the managed distribution's relative links and bundled shared libraries.
    shutil.move(str(base), runtime)
    python = runtime / source.relative_to(base)
    site_packages = subprocess.check_output(
        [python, "-I", "-c", 'import sysconfig; print(sysconfig.get_path("purelib"))'],
        text=True,
    ).strip()
    if not Path(site_packages).is_relative_to(runtime):
        raise ValueError(f"Python runtime is not relocatable: {site_packages}")
    wheel, = payload.glob("birdcull-*.whl")
    uv = ["uv", "--preview", "pip", "install", "--torch-backend", "cpu"] if not macos else ["uv", "pip", "install"]
    subprocess.run(
        [*uv, "--python", python, "--only-binary", ":all:", "--target", site_packages, wheel],
        env=env, check=True,
    )
    wheel.unlink()
    subprocess.run(
        [python, "-I", "-m", "birdcull.cli", "download-models", "--vlm", "none", "--require-standard"],
        env={**os.environ, "BIRDCULL_DATA_DIR": str(payload)}, check=True,
    )
    shutil.rmtree(payload / "cache", ignore_errors=True)
    shutil.rmtree(payload / "models" / ".cache", ignore_errors=True)
    return python


def verify_offline(payload: Path, python: Path, scratch: Path) -> None:
    data = scratch / "offline-test"
    env = {**os.environ, "BIRDCULL_DATA_DIR": str(data), "HF_HUB_OFFLINE": "1"}
    blocked = """
import ipaddress, runpy, sys

def check_network(event, args):
    if event == "socket.connect":
        address = args[1]
        if not isinstance(address, tuple):
            return
        host = address[0]
    elif event == "socket.getaddrinfo":
        host = args[0]
        if host in (None, "localhost"):
            return
    else:
        return

    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    raise OSError("External network disabled for offline installer test")

sys.addaudithook(check_network)
script = sys.argv.pop(1)
runpy.run_path(script, run_name="__main__")
"""
    output = subprocess.check_output(
        [python, "-I", "-c", blocked, payload / "offline_payload.py"], env=env, encoding="utf-8",
    ).strip()
    try:
        subprocess.run([output, "-I", "-c", blocked, ROOT / "packaging" / "smoke.py"], env=env, check=True)
    finally:
        shutil.rmtree(data)


def main() -> None:
    macos = sys.platform == "darwin"
    if not (macos or sys.platform == "win32"):
        raise SystemExit("Build the installer on native macOS or Windows.")
    machine = platform.machine().lower()
    arch = "arm64" if machine == "arm64" else "x64"
    if machine not in ("arm64", "amd64", "x86_64") or (not macos and arch != "x64"):
        raise SystemExit(f"Unsupported build architecture: {machine}")
    platform_name = "macos" if macos else "windows"
    name = f"BirdCull-{VERSION}-{platform_name}-{arch}-offline"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    # NSIS uses Windows APIs with MAX_PATH limits when reading the runtime tree.
    scratch = ROOT / "build" / name if macos else Path(ROOT.drive + "/") / "bc-build"
    if macos and scratch.exists():
        shutil.rmtree(scratch)
    if not macos:
        import tempfile

        scratch.mkdir(exist_ok=True)
        scratch = Path(tempfile.mkdtemp(dir=scratch, prefix="bc-"))
    stage = scratch / "installer"
    shutil.copytree(ROOT / "packaging" / platform_name, stage)
    payload = stage / "payload"
    shutil.copytree(ROOT / "plugin", payload / "plugin")
    shutil.copy2(ROOT / "packaging" / "offline_payload.py", payload)
    shutil.copy2(ROOT / "LICENSE", stage / "LICENSE")
    shutil.copy2(ROOT / "packaging" / "licenses" / "GPL-3.0.txt", stage)
    (stage / "ThirdPartyModels.txt").write_text(
        "Ultralytics YOLO11 (AGPL-3.0): https://huggingface.co/Ultralytics/YOLO11\n"
        "SuperPicky models (GPL-3.0): https://huggingface.co/jamesphotography/SuperPicky-models\n",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", payload], cwd=ROOT, check=True)
    python = build_runtime(payload, scratch, macos, macos and arch == "x64")
    verify_offline(payload, python, scratch)

    if macos:
        volume = scratch / "volume"
        volume.mkdir()
        app = volume / "Install BirdCull.app"
        subprocess.run(["osacompile", "-o", app, "-e", INSTALLER_APP], check=True)
        stage.rename(app / "Contents" / "Resources" / "installer")
        subprocess.run(["codesign", "--force", "--sign", "-", app], check=True)
        image = dist / f"{name}.dmg"
        subprocess.run(
            ["hdiutil", "create", "-ov", "-format", "UDZO", "-volname", "BirdCull",
             "-srcfolder", volume, image],
            check=True,
        )
        subprocess.run(["hdiutil", "verify", image], check=True)
    else:
        image = dist / f"{name}-setup.exe"
        subprocess.run(
            ["makensis", f"/DBirdCullVersion={VERSION}", f"/DOutputFile={image}", stage / "BirdCull.nsi"],
            check=True,
        )
    with image.open("rb") as asset:
        digest = hashlib.file_digest(asset, "sha256").hexdigest()
    image.with_suffix(image.suffix + ".sha256").write_text(f"{digest}  {image.name}\n", encoding="ascii")
    print(image)


if __name__ == "__main__":
    main()
