"""Local HTTP API server for Lightroom Classic plugin (BirdCull.lrplugin)."""

from __future__ import annotations

import io
import os
import logging
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from . import __version__
from .config import (
    DEEP_BACKEND,
    DEEP_UNSUPPORTED_MESSAGE,
    DEEP_MODE_SUPPORTED,
    GGUF_VLM_LABEL,
    DEFAULT_FLIGHT_MODEL,
    DEFAULT_KEYPOINT_MODEL,
    DEFAULT_VLM_MODEL,
    DEFAULT_YOLO_MODEL,
    IMAGE_EXTENSIONS,
    CullConfig,
    PhotoCullResult,
)
from .image_io import load_photo
from .pipeline import BirdCullPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="BirdCull Local AI Server", version=__version__)
_pipeline = BirdCullPipeline()
_pipeline_lock = threading.Lock()
_last_activity_ts = time.monotonic()
IDLE_UNLOAD_SECONDS = 900.0  # Unload heavy ML models after 15 min idle to keep RAM low


def _idle_reaper_loop() -> None:
    while True:
        time.sleep(60)
        if not _pipeline.has_loaded_models:
            continue
        if (time.monotonic() - _last_activity_ts) < IDLE_UNLOAD_SECONDS:
            continue
        if _pipeline_lock.acquire(blocking=False):
            try:
                if (time.monotonic() - _last_activity_ts) >= IDLE_UNLOAD_SECONDS:
                    _pipeline.unload_models()
            finally:
                _pipeline_lock.release()


threading.Thread(target=_idle_reaper_loop, daemon=True).start()


class JobRequest(BaseModel):
    paths: List[str] = Field(..., min_length=1)
    config: CullConfig = Field(default_factory=CullConfig)


class ScanFolderRequest(BaseModel):
    folder: str
    recursive: bool = False
    config: CullConfig = Field(default_factory=CullConfig)


class PathRequest(BaseModel):
    path: str


@dataclass
class JobState:
    job_id: str
    status: str = "queued"  # queued, running, done, cancelled, error
    phase: str = "queued"
    completed: int = 0
    total: int = 0
    message: str = "等待处理"
    current_photo_path: str = ""
    current_photo_name: str = ""
    started_at: float = field(default_factory=time.monotonic)
    finished_at: Optional[float] = None
    cancel_requested: bool = False
    partial_results: Dict[str, PhotoCullResult] = field(default_factory=dict)
    results: List[PhotoCullResult] = field(default_factory=list)
    error: Optional[str] = None


_jobs: Dict[str, JobState] = {}
MAX_FINISHED_JOBS = 20  # Keep memory bounded on long-running servers
_latest_job_id: Optional[str] = None
_jobs_lock = threading.Lock()


def _run_job(job_id: str, paths: List[str], config: CullConfig) -> None:
    with _jobs_lock:
        job = _jobs[job_id]
        job.status = "running"
        job.phase = "stage1"
        job.total = len(paths)
        job.started_at = time.monotonic()
        job.message = "开始初筛检测..."

    def on_progress(done: int, total: int, phase: str, msg: str) -> None:
        with _jobs_lock:
            j = _jobs[job_id]
            j.completed = done
            j.total = total
            j.phase = phase
            j.message = msg

    def on_item(photo_path: str, item_res: Optional[PhotoCullResult]) -> None:
        with _jobs_lock:
            j = _jobs[job_id]
            j.current_photo_path = photo_path
            j.current_photo_name = Path(photo_path).name
            if item_res is not None:
                # Re-insert so the dict stays ordered by most recent update (Stage 2 revisits photos)
                j.partial_results.pop(photo_path, None)
                j.partial_results[photo_path] = item_res

    def is_cancelled() -> bool:
        with _jobs_lock:
            return _jobs[job_id].cancel_requested

    global _last_activity_ts
    try:
        with _pipeline_lock:
            _last_activity_ts = time.monotonic()
            results = _pipeline.run_batch(
                paths=paths,
                config=config,
                progress_cb=on_progress,
                cancel_check=is_cancelled,
                item_cb=on_item,
            )
            _last_activity_ts = time.monotonic()
        with _jobs_lock:
            j = _jobs[job_id]
            j.results = results
            j.finished_at = time.monotonic()
            if j.cancel_requested:
                j.status = "cancelled"
                j.phase = "cancelled"
                j.message = "已取消（已返回已完成部分结果）"
            else:
                j.status = "done"
                j.phase = "done"
                j.completed = len(paths)
                j.total = len(paths)
                j.message = f"完成：共处理 {len(results)} 张照片"
    except Exception as exc:
        logger.exception("Job %s failed", job_id)
        with _jobs_lock:
            j = _jobs[job_id]
            j.status = "error"
            j.phase = "error"
            j.finished_at = time.monotonic()
            j.error = str(exc)
            j.message = f"处理失败: {exc}"


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    ui_path = Path(__file__).with_name("ui.html")
    return HTMLResponse(content=ui_path.read_text(encoding="utf-8"))


@app.get("/monitor", response_class=HTMLResponse)
def monitor_latest() -> HTMLResponse:
    with _jobs_lock:
        jid = _latest_job_id or ""
    html = Path(__file__).with_name("monitor.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html.replace("__JOB_ID__", jid))


@app.get("/monitor/{job_id}", response_class=HTMLResponse)
def monitor_job(job_id: str) -> HTMLResponse:
    html = Path(__file__).with_name("monitor.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html.replace("__JOB_ID__", job_id))


@app.post("/pick-folder")
def pick_folder() -> JSONResponse:
    """Return the selected folder, or an empty string on cancellation."""
    if sys.platform == "darwin":
        command = ["/usr/bin/osascript", "-e",
                   'POSIX path of (choose folder with prompt "选择要筛片的鸟类照片文件夹")']
    elif sys.platform == "win32":
        script = """
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Windows.Forms
$form = [Windows.Forms.Form]::new()
$form.TopMost = $true
$dialog = [Windows.Forms.FolderBrowserDialog]::new()
try {
    if ($dialog.ShowDialog($form) -eq [Windows.Forms.DialogResult]::OK) {
        [Console]::WriteLine($dialog.SelectedPath)
    }
} finally {
    $dialog.Dispose()
    $form.Dispose()
}
"""
        command = ["powershell.exe", "-NoProfile", "-STA", "-Command", script]
    else:
        raise HTTPException(status_code=400, detail="请直接填写照片文件夹路径。")

    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    proc = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", **options)
    if proc.returncode != 0:
        # AppleScript returns error -128 when the user cancels.
        if sys.platform == "darwin" and "(-128)" in proc.stderr:
            return JSONResponse(content={"path": ""})
        logger.warning("Folder picker failed: %s", proc.stderr.strip())
        raise HTTPException(status_code=500, detail="无法打开系统文件夹选择器。")
    return JSONResponse(content={"path": proc.stdout.rstrip("\r\n")})


@app.post("/open-in-finder")
def open_in_finder(req: PathRequest) -> JSONResponse:
    p = Path(req.path).expanduser().resolve()
    if not p.is_dir():
        raise HTTPException(status_code=404, detail="文件夹不存在。")
    if sys.platform == "darwin":
        subprocess.Popen(["/usr/bin/open", str(p)])
    elif sys.platform == "win32":
        os.startfile(p)
    else:
        raise HTTPException(status_code=400, detail="请在文件管理器中打开该路径。")
    return JSONResponse(content={"ok": True})


@app.get("/thumb")
def get_thumb(path: str = Query(...)) -> Response:
    p = Path(path).expanduser().resolve()
    if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Image not found")
    photo = load_photo(p, max_long_side=480)
    buf = io.BytesIO()
    Image.fromarray(photo.rgb).save(buf, format="JPEG", quality=82)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


@app.post("/scan-folder")
def scan_folder(req: ScanFolderRequest) -> JSONResponse:
    target = Path(req.folder).expanduser().resolve()
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"目录不存在: {target}")
    if target.is_file():
        paths = [str(target)]
    else:
        iterator = target.rglob("*") if req.recursive else target.glob("*")
        paths = [
            str(p.resolve())
            for p in sorted(iterator)
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    if not paths:
        raise HTTPException(status_code=400, detail="该目录下未找到支持的 RAW/JPG 照片")
    return create_job(JobRequest(paths=paths, config=req.config))


@app.get("/health")
def health() -> JSONResponse:
    payload = {
        "ok": True,
        "service": "BirdCull",
        "version": __version__,
        "deep_supported": DEEP_MODE_SUPPORTED,
        "deep_backend": DEEP_BACKEND,
        "folder_picker_supported": sys.platform in ("darwin", "win32"),
        "yolo_ready": DEFAULT_YOLO_MODEL.exists(),
        "keypoint_ready": DEFAULT_KEYPOINT_MODEL.exists(),
        "flight_ready": DEFAULT_FLIGHT_MODEL.exists(),
        "species_ready": _pipeline.species.available,
        "models_loaded": _pipeline.has_loaded_models,
        "default_vlm": GGUF_VLM_LABEL if DEEP_BACKEND == "llama" else DEFAULT_VLM_MODEL,
    }
    return JSONResponse(content=payload)


def _prune_finished_jobs_locked() -> None:
    finished = [jid for jid, j in _jobs.items() if j.finished_at is not None]
    for jid in finished[: max(0, len(finished) - MAX_FINISHED_JOBS)]:
        _jobs.pop(jid, None)


@app.post("/jobs")
def create_job(req: JobRequest) -> JSONResponse:
    global _latest_job_id
    if req.config.mode in ("deep", "full") and not DEEP_MODE_SUPPORTED:
        raise HTTPException(status_code=400, detail=DEEP_UNSUPPORTED_MESSAGE)
    job_id = uuid.uuid4().hex[:12]
    job = JobState(job_id=job_id, total=len(req.paths))
    with _jobs_lock:
        _prune_finished_jobs_locked()
        _jobs[job_id] = job
        _latest_job_id = job_id

    worker = threading.Thread(
        target=_run_job,
        args=(job_id, req.paths, req.config),
        daemon=True,
    )
    worker.start()
    return JSONResponse(content={"job_id": job_id, "status": "queued", "total": len(req.paths)})


@app.get("/jobs/{job_id}")
def get_job(
    job_id: str,
    tail: Optional[int] = Query(
        None,
        ge=0,
        description="Only return the N most recently updated partial results (counts stay complete).",
    ),
) -> JSONResponse:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        end_ts = job.finished_at if job.finished_at is not None else time.monotonic()
        running = job.status in ("queued", "running")
        partial: List[PhotoCullResult] = list(job.partial_results.values()) if running else []
        partial_rejected = sum(1 for r in partial if r.pick_status == -1)
        partial_scanned = len(partial)
        if tail is not None:
            partial = partial[-tail:] if tail else []
        payload = {
            "job_id": job.job_id,
            "status": job.status,
            "phase": job.phase,
            "completed": job.completed,
            "total": job.total,
            "message": job.message,
            "current_photo_path": job.current_photo_path,
            "current_photo_name": job.current_photo_name,
            "elapsed_seconds": round(max(0.0, end_ts - job.started_at), 1),
            "error": job.error,
            "partial_scanned": partial_scanned,
            "partial_rejected": partial_rejected,
            "partial_results": [r.model_dump() for r in partial],
            "results": [r.model_dump() for r in job.results] if job.status in ("done", "cancelled") else [],
        }
    return JSONResponse(content=payload)


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> JSONResponse:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        job.cancel_requested = True
    return JSONResponse(content={"job_id": job_id, "cancel_requested": True})
