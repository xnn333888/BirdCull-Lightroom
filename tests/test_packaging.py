"""Tests for BirdCull desktop packaging scripts and offline payload modes."""
from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_offline_payload_in_place_runtime_skips_python_copy(tmp_path: Path, monkeypatch):
    payload_mod = _load_module("offline_payload_test", ROOT / "packaging" / "offline_payload.py")

    payload = tmp_path / "payload"
    models_src = payload / "models"
    models_src.mkdir(parents=True)
    data_dir = tmp_path / "data"

    fake_models = {}
    for attr_name, sha_attr, fname in (
        ("DEFAULT_YOLO_MODEL", "YOLO_MODEL_SHA256", "yolo11l-seg.pt"),
        ("DEFAULT_KEYPOINT_MODEL", "KEYPOINT_MODEL_SHA256", "cub200_keypoint_resnet50_slim.pth"),
        ("DEFAULT_FLIGHT_MODEL", "FLIGHT_MODEL_SHA256", "superFlier_efficientnet.pth"),
        ("DEFAULT_SPECIES_MODEL", "SPECIES_MODEL_SHA256", "bioclip2_visual_fp16.safetensors"),
    ):
        content = f"fake-{fname}".encode("utf-8")
        (models_src / fname).write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        target = data_dir / "models" / fname
        monkeypatch.setattr(payload_mod, attr_name, target)
        monkeypatch.setattr(payload_mod, sha_attr, digest)
        fake_models[target] = digest

    result = payload_mod.install(payload, data_dir, in_place_runtime=True)
    assert result == Path(sys.executable)
    assert not (data_dir / "runtimes").exists()
    assert (data_dir / "runtime-path").read_text(encoding="utf-8").strip() == str(Path(sys.executable))
    for target, expected in fake_models.items():
        assert target.is_file()
        assert hashlib.sha256(target.read_bytes()).hexdigest() == expected


def test_windows_zip_contains_installer_and_guides(tmp_path: Path):
    build_mod = _load_module("packaging_build_test", ROOT / "packaging" / "build.py")

    setup_exe = tmp_path / "BirdCull-0.5.0rc4-windows-x64-offline-setup.exe"
    setup_exe.write_bytes(b"MZ-fake-nsis-installer")
    guide_txt = tmp_path / "README-Windows.txt"
    build_mod._write_windows_readme_crlf(build_mod.WINDOWS_GUIDE_TXT_SRC, guide_txt)
    assert guide_txt.read_bytes().startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in guide_txt.read_bytes()

    zip_path = tmp_path / "BirdCull-0.5.0rc4-windows-x64-offline.zip"
    folder = "BirdCull-0.5.0rc4-windows-x64-offline"
    build_mod.create_windows_zip(
        setup_exe, zip_path, folder, build_mod.WINDOWS_GUIDE_PDF_SRC, guide_txt
    )

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert f"{folder}/{setup_exe.name}" in names
        assert f"{folder}/{build_mod.WINDOWS_GUIDE_PDF_NAME}" in names
        assert f"{folder}/{build_mod.WINDOWS_GUIDE_TXT_NAME}" in names
        # Stored without double-compressing the LZMA installer
        assert zf.getinfo(f"{folder}/{setup_exe.name}").compress_type == zipfile.ZIP_STORED


def test_nsis_script_has_utf8_bom_and_uninstalls_guides():
    raw = (ROOT / "packaging" / "windows" / "BirdCull.nsi").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "BirdCull.nsi must have UTF-8 BOM for Chinese paths in NSIS Unicode"
    text = raw.decode("utf-8-sig")
    assert 'File "/oname=安装与使用说明.txt" "README-Windows.txt"' in text
    assert 'File "/oname=Windows安装与Lightroom插件加载图解.pdf" "Windows-Lightroom-Guide.pdf"' in text
    assert 'Delete "$INSTDIR\\安装与使用说明.txt"' in text
    assert 'Delete "$INSTDIR\\Windows安装与Lightroom插件加载图解.pdf"' in text
    assert 'Delete "$SMPROGRAMS\\BirdCull 使用说明（图文）.lnk"' in text


def test_macos_launcher_scripts_syntax_and_dmg_guard():
    for rel in ("packaging/macos/LaunchBirdCull.sh", "packaging/macos/OpenBirdCull"):
        res = subprocess.run(["/bin/bash", "-n", str(ROOT / rel)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr

    # Verify running directly from /Volumes/* fails cleanly with drag-to-Applications guidance
    res = subprocess.run(
        ["/bin/bash", str(ROOT / "packaging/macos/LaunchBirdCull.sh"), "/Volumes/BirdCull/BirdCull.app"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "应用程序" in res.stdout

    # Ensure macOS launch stays silent (no automatic browser popup)
    launch_text = (ROOT / "packaging/macos/LaunchBirdCull.sh").read_text(encoding="utf-8")
    open_text = (ROOT / "packaging/macos/OpenBirdCull").read_text(encoding="utf-8")
    assert '"$launcher" --check-only' in launch_text
    assert 'if [[ "${1:-}" == --open-ui ]]; then' in open_text


def test_macos_applescript_compiles_and_signs(tmp_path: Path):
    if sys.platform != "darwin":
        return
    build_mod = _load_module("packaging_build_osa_test", ROOT / "packaging" / "build.py")
    app = tmp_path / "BirdCull.app"
    res = subprocess.run(
        ["osacompile", "-o", str(app), "-e", build_mod.MACOS_APP_SCRIPT],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    build_mod._sign_macos_app(app)


def test_offline_payload_installs_and_removes_llama(tmp_path: Path):
    payload_mod = _load_module("offline_payload_llama", ROOT / "packaging" / "offline_payload.py")
    payload, data_dir = tmp_path / "payload", tmp_path / "data"
    (payload / "llama").mkdir(parents=True)
    (payload / "llama" / "llama-server.exe").write_bytes(b"new")
    (data_dir / "llama").mkdir(parents=True)
    (data_dir / "llama" / "stale.dll").write_bytes(b"old")

    payload_mod._install_llama(payload, data_dir)  # NVIDIA edition replaces the folder
    assert (data_dir / "llama" / "llama-server.exe").read_bytes() == b"new"
    assert not (data_dir / "llama" / "stale.dll").exists()
    assert not (data_dir / "llama.new").exists()

    payload_mod._install_llama(tmp_path / "standard-payload", data_dir)  # standard edition removes it
    assert not (data_dir / "llama").exists()
