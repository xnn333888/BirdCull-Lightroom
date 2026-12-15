"""Build native offline BirdCull packages with Python, dependencies, models, and guides."""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
import platform
import plistlib
import shutil
import stat
import subprocess
import sys
import time
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
MACOS_BUNDLE_ID = "com.birdcull.app"
WINDOWS_GUIDE_PDF_SRC = ROOT / "docs" / "Windows安装与Lightroom插件加载图解.pdf"
WINDOWS_GUIDE_PDF_NAME = "Windows安装与Lightroom插件加载图解.pdf"
WINDOWS_GUIDE_TXT_SRC = ROOT / "packaging" / "windows" / "安装与使用说明.txt"
WINDOWS_GUIDE_TXT_NAME = "安装与使用说明.txt"
MACOS_GUIDE_TXT_SRC = ROOT / "packaging" / "macos" / "macOS安装说明.txt"

# Windows editions: "standard" (no deep review) and "nvidia", which adds a CUDA build
# of llama.cpp's llama-server for deep AI review on NVIDIA cards with 8 GB+ VRAM.
EDITION = os.environ.get("BIRDCULL_EDITION", "standard")
LLAMA_CPP_REPO = "ggml-org/llama.cpp"
# Newest published release unless pinned with LLAMA_CPP_TAG=bNNNN. llama.cpp tags
# every commit, but a release (with binaries) only appears for some of them.
LLAMA_CPP_TAG = os.environ.get("LLAMA_CPP_TAG", "")
# CUDA 12.x builds need a recent NVIDIA driver but no CUDA toolkit; the matching
# cudart package supplies the runtime DLLs.
_CUDA_VERSION = re.compile(r"cuda-?(\d+)(?:\.(\d+))?", re.IGNORECASE)


def _pick_cuda_assets(names: list[str]) -> tuple[str, str]:
    """Pick the Windows x64 CUDA server build and its matching cudart package.

    Asset names have changed across llama.cpp releases (e.g. llama-b5000-bin-win-cuda-12.4-x64.zip,
    cudart-llama-bin-win-cuda-12.4-x64.zip), so match loosely and prefer CUDA 12, which
    runs on a wider range of NVIDIA drivers than newer CUDA majors.
    """
    def cuda_key(name: str) -> tuple[int, int]:
        m = _CUDA_VERSION.search(name)
        major, minor = (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)
        return (major == 12, minor)

    win = [n for n in names if n.lower().endswith(".zip") and "win" in n.lower() and "x64" in n.lower()
           and "cuda" in n.lower()]
    runtime = sorted((n for n in win if "cudart" in n.lower()), key=cuda_key, reverse=True)
    builds = sorted((n for n in win if "cudart" not in n.lower()), key=cuda_key, reverse=True)
    for build in builds:
        version = _CUDA_VERSION.search(build).group(0).lower()
        match = [r for r in runtime if _CUDA_VERSION.search(r).group(0).lower() == version]
        if match:
            return build, match[0]
    raise LookupError(f"No Windows x64 CUDA build with matching cudart in: {names}")

MACOS_APP_SCRIPT = """on run
    set appPath to POSIX path of (path to me)
    set launcherPath to appPath & "Contents/Resources/launcher/LaunchBirdCull.sh"
    set cmd to "/bin/bash " & quoted form of launcherPath & " " & quoted form of appPath
    try
        set outText to do shell script cmd
        if outText contains "BIRDCULL_FIRST_SETUP=1" then
            display dialog "BirdCull Lightroom Classic 插件已安装完成，本地 AI 引擎已在后台就绪。请重启 Lightroom Classic，在「图库 → 增效工具额外功能 → 鸟类智能筛片 (BirdCull)…」中使用。" buttons {"好的"} default button "好的" with title "BirdCull"
        else
            display dialog "BirdCull 本地 AI 引擎正在后台运行，请直接打开 Lightroom Classic 使用插件。" buttons {"好的"} default button "好的" with title "BirdCull"
        end if
    on error messageText
        display alert "BirdCull 启动失败" message messageText as critical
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


def verify_offline(payload: Path, python: Path, scratch: Path, *, in_place: bool = False) -> None:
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
    cmd = [python, "-I", "-c", blocked, payload / "offline_payload.py"]
    if in_place:
        cmd.append("--in-place-runtime")
    output = subprocess.check_output(cmd, env=env, encoding="utf-8").strip()
    try:
        subprocess.run([output, "-I", "-c", blocked, ROOT / "packaging" / "smoke.py"], env=env, check=True)
    finally:
        shutil.rmtree(data)


def _is_macho_file(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        with path.open("rb") as fh:
            magic = fh.read(4)
    except OSError:
        return False
    return magic in (
        b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
    )


def _sign_macos_app(app: Path) -> None:
    identity = os.environ.get("MACOS_SIGN_IDENTITY", "-").strip() or "-"
    if identity == "-":
        # Keep python-build-standalone's existing ad-hoc Mach-O signatures intact
        # and sign the outer BirdCull.app bundle cleanly.
        subprocess.run(["codesign", "--force", "--sign", "-", str(app)], check=True)
        subprocess.run(["codesign", "--verify", "--verbose=2", str(app)], check=True)
        return

    # Developer ID signing: sign all nested Mach-O binaries inside-out first.
    macho_files = [
        p for p in app.rglob("*")
        if _is_macho_file(p) and p != app / "Contents" / "MacOS" / "applet"
    ]
    macho_files.sort(key=lambda p: len(p.parts), reverse=True)
    for binary in macho_files:
        subprocess.run(
            ["codesign", "--force", "--options", "runtime", "--timestamp", "--sign", identity, str(binary)],
            check=True,
        )
    subprocess.run(
        ["codesign", "--force", "--options", "runtime", "--timestamp", "--sign", identity, str(app)],
        check=True,
    )
    subprocess.run(["codesign", "--verify", "--deep", "--strict", "--verbose=2", str(app)], check=True)


def _maybe_notarize_dmg(image: Path) -> None:
    if os.environ.get("MACOS_NOTARIZE", "").strip() != "1":
        return
    apple_id = os.environ["APPLE_ID"]
    apple_password = os.environ["APPLE_APP_PASSWORD"]
    team_id = os.environ["APPLE_TEAM_ID"]
    subprocess.run(
        [
            "xcrun", "notarytool", "submit", str(image),
            "--apple-id", apple_id,
            "--password", apple_password,
            "--team-id", team_id,
            "--wait",
        ],
        check=True,
    )
    subprocess.run(["xcrun", "stapler", "staple", str(image)], check=True)


def _write_windows_readme_crlf(src: Path, dst: Path) -> None:
    text = src.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\n", "\r\n")
    dst.write_text(text, encoding="utf-8-sig")


def create_windows_zip(setup_exe: Path, zip_path: Path, folder_name: str, guide_pdf: Path, guide_txt: Path) -> Path:
    """Wrap Windows setup.exe and user guides in a clean top-level folder inside a .zip."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(setup_exe, arcname=f"{folder_name}/{setup_exe.name}")
        zf.write(guide_pdf, arcname=f"{folder_name}/{WINDOWS_GUIDE_PDF_NAME}")
        zf.write(guide_txt, arcname=f"{folder_name}/{WINDOWS_GUIDE_TXT_NAME}")
    return zip_path


def _github_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def fetch_llama_cpp(target: Path, scratch: Path) -> str:
    """Download a llama.cpp CUDA build, verify GitHub's sha256 digests, unpack to target.

    Returns the release tag used.
    """
    api = f"https://api.github.com/repos/{LLAMA_CPP_REPO}/releases"
    if LLAMA_CPP_TAG:
        releases = [_github_json(f"{api}/tags/{LLAMA_CPP_TAG}")]
    else:
        # Newest first. Not every release carries binaries (llama.cpp publishes its
        # per-build bNNNN binaries as prereleases), so take the newest with a
        # Windows CUDA build, skipping drafts.
        releases = [r for page in (1, 2) for r in _github_json(f"{api}?per_page=30&page={page}")
                    if not r.get("draft")]
    for release in releases:
        tag = release["tag_name"]
        assets = {a["name"]: a for a in release["assets"]}
        try:
            build_name, runtime_name = _pick_cuda_assets(list(assets))
            break
        except LookupError:
            print(f"llama.cpp {tag}: no Windows CUDA build ({len(assets)} assets), trying an older release")
    else:
        raise SystemExit(f"No llama.cpp release with a Windows CUDA build among {len(releases)} checked")
    print(f"llama.cpp {tag}: using {build_name} + {runtime_name}")
    chosen = [assets[build_name], assets[runtime_name]]
    cuda = _CUDA_VERSION.search(build_name).group(0)
    target.mkdir(parents=True)
    for asset in chosen:
        digest = asset.get("digest") or ""
        if not digest.startswith("sha256:"):
            raise SystemExit(f"{asset['name']} has no sha256 digest to verify against")
        archive = scratch / asset["name"]
        print(f"Downloading {asset['name']} ({asset['size'] / 2**20:.0f} MB)")
        urllib.request.urlretrieve(asset["browser_download_url"], archive)
        with archive.open("rb") as fh:
            got = hashlib.file_digest(fh, "sha256").hexdigest()
        if got != digest.removeprefix("sha256:"):
            raise SystemExit(f"{asset['name']}: sha256 {got} does not match {digest}")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
        archive.unlink()
    # Some releases nest the files in a folder; flatten so llama-server.exe is at the top.
    if not (target / "llama-server.exe").is_file():
        nested = next(target.rglob("llama-server.exe"), None)
        if nested is None:
            raise SystemExit("llama-server.exe not found in the llama.cpp release")
        for item in nested.parent.iterdir():
            shutil.move(str(item), target / item.name)
    print(f"llama.cpp {tag} (CUDA {cuda}) unpacked: {sorted(p.name for p in target.iterdir())}")
    return tag


def main() -> None:
    macos = sys.platform == "darwin"
    if not (macos or sys.platform == "win32"):
        raise SystemExit("Build the installer on native macOS or Windows.")
    machine = platform.machine().lower()
    arch = "arm64" if machine == "arm64" else "x64"
    if machine not in ("arm64", "amd64", "x86_64") or (not macos and arch != "x64"):
        raise SystemExit(f"Unsupported build architecture: {machine}")
    platform_name = "macos" if macos else "windows"
    if EDITION not in ("standard", "nvidia") or (macos and EDITION != "standard"):
        raise SystemExit(f"Unsupported edition for {platform_name}: {EDITION}")
    edition_suffix = "" if EDITION == "standard" else f"-{EDITION}"
    name = f"BirdCull-{VERSION}-{platform_name}-{arch}{edition_suffix}-offline"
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
        "SuperPicky models (GPL-3.0): https://huggingface.co/jamesphotography/SuperPicky-models\n"
        "BioCLIP 2 image tower (MIT): https://huggingface.co/imageomics/bioclip-2\n"
        "Bird names: IOC World Bird List v15.2 (CC BY 3.0), Gill F, D Donsker & P Rasmussen (Eds), "
        "doi:10.14344/IOC.ML.15.2, https://www.worldbirdnames.org/\n",
        encoding="utf-8",
    )
    if EDITION == "nvidia":
        with (stage / "ThirdPartyModels.txt").open("a", encoding="utf-8") as notice:
            notice.write(
                f"llama.cpp {fetch_llama_cpp(payload / 'llama', scratch)} CUDA build (MIT): "
                f"https://github.com/{LLAMA_CPP_REPO}\n"
                "NVIDIA CUDA runtime DLLs, redistributed with llama.cpp under the NVIDIA CUDA EULA\n"
                "Deep-review model, downloaded on first use (Apache-2.0): "
                "https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF\n"
            )
        os.environ["BIRDCULL_EXPECT_DEEP"] = "llama"
    subprocess.run([sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", payload], cwd=ROOT, check=True)
    python = build_runtime(payload, scratch, macos, macos and arch == "x64")
    verify_offline(payload, python, scratch, in_place=macos)

    if macos:
        volume = scratch / "volume"
        volume.mkdir()
        app = volume / "BirdCull.app"
        subprocess.run(["osacompile", "-o", str(app), "-e", MACOS_APP_SCRIPT], check=True)

        info_plist_path = app / "Contents" / "Info.plist"
        with info_plist_path.open("rb") as fh:
            info_plist = plistlib.load(fh)
        info_plist.update({
            "CFBundleIdentifier": MACOS_BUNDLE_ID,
            "CFBundleName": "BirdCull",
            "CFBundleDisplayName": "BirdCull",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "LSMinimumSystemVersion": "15.0",
        })
        with info_plist_path.open("wb") as fh:
            plistlib.dump(info_plist, fh)

        resources = app / "Contents" / "Resources"
        payload.rename(resources / "payload")
        launcher_dir = resources / "launcher"
        launcher_dir.mkdir(parents=True, exist_ok=True)
        for script_name in ("LaunchBirdCull.sh", "OpenBirdCull"):
            dst_script = launcher_dir / script_name
            shutil.copy2(stage / script_name, dst_script)
            dst_script.chmod(dst_script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        for license_name in ("LICENSE", "GPL-3.0.txt", "ThirdPartyModels.txt"):
            shutil.copy2(stage / license_name, resources / license_name)

        _sign_macos_app(app)
        (volume / "Applications").symlink_to("/Applications")
        shutil.copy2(MACOS_GUIDE_TXT_SRC, volume / "macOS安装说明.txt")

        image = dist / f"{name}.dmg"
        # hdiutil sometimes fails with "Resource busy" while Spotlight or XProtect
        # still holds the freshly written folder; retry a few times.
        for attempt in range(1, 6):
            try:
                subprocess.run(
                    ["hdiutil", "create", "-ov", "-format", "UDZO", "-volname", "BirdCull",
                     "-srcfolder", str(volume), str(image)],
                    check=True,
                )
                break
            except subprocess.CalledProcessError:
                if attempt == 5:
                    raise
                print(f"hdiutil create failed (attempt {attempt}); retrying in {15 * attempt} s")
                time.sleep(15 * attempt)
        subprocess.run(["hdiutil", "verify", str(image)], check=True)
        _maybe_notarize_dmg(image)
    else:
        guide_pdf_stage = stage / "Windows-Lightroom-Guide.pdf"
        guide_txt_stage = stage / "README-Windows.txt"
        shutil.copy2(WINDOWS_GUIDE_PDF_SRC, guide_pdf_stage)
        _write_windows_readme_crlf(WINDOWS_GUIDE_TXT_SRC, guide_txt_stage)

        setup_exe = scratch / f"{name}-setup.exe"
        subprocess.run(
            ["makensis", f"/DBirdCullVersion={VERSION}", f"/DOutputFile={setup_exe}",
             *(["/DPerFileCompression"] if EDITION == "nvidia" else []), str(stage / "BirdCull.nsi")],
            check=True,
        )
        image = dist / f"{name}.zip"
        create_windows_zip(setup_exe, image, name, guide_pdf_stage, guide_txt_stage)

    with image.open("rb") as asset:
        digest = hashlib.file_digest(asset, "sha256").hexdigest()
    image.with_suffix(image.suffix + ".sha256").write_text(f"{digest}  {image.name}\n", encoding="ascii")
    print(image)


if __name__ == "__main__":
    main()
