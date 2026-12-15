"""Section 10's API surface: upload, create job, check status, get motion/diagnostics, download
exports, manage settings."""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile
from fastapi.responses import FileResponse

from api.jobs import create_job, get_job, get_result, run_job
from core.config import ALLOWED_VIDEO_EXTENSIONS, MAX_UPLOAD_MB, OUTPUTS_DIR, UPLOADS_DIR
from core.models import BeforeAfterDiagnostics, Job, ProcessingSettings
from ingestion.video_loader import VideoValidationError, validate_video

router = APIRouter()


@router.post("/videos/demo", response_model=dict)
async def upload_demo_video():
    """Return the bundled jogging clip as a ready-to-process demo input."""
    source = Path(__file__).resolve().parents[3] / "sample_data" / "sample_jogging.mp4"
    if not source.is_file():
        raise HTTPException(404, "The bundled demo video is unavailable.")
    try:
        meta = validate_video(source)
    except VideoValidationError as e:
        raise HTTPException(400, str(e)) from e
    return {"video_path": str(source), "metadata": meta.model_dump()}


@router.get("/videos/demo/file")
async def get_demo_video():
    source = Path(__file__).resolve().parents[3] / "sample_data" / "sample_jogging.mp4"
    if not source.is_file():
        raise HTTPException(404, "The bundled demo video is unavailable.")
    return FileResponse(source, media_type="video/mp4", filename="sample_jogging.mp4")


@router.post("/videos", response_model=dict)
async def upload_video(file: UploadFile):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(400, f"unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}")

    dest = UPLOADS_DIR / f"{uuid.uuid4()}{ext}"
    size = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"file exceeds {MAX_UPLOAD_MB} MB limit")
            out.write(chunk)

    try:
        meta = validate_video(dest)
    except VideoValidationError as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, str(e)) from e

    return {"video_path": str(dest), "metadata": meta.model_dump()}


@router.post("/jobs", response_model=Job)
async def create_processing_job(background_tasks: BackgroundTasks, video_path: str,
                                 settings: ProcessingSettings | None = None):
    if not Path(video_path).exists():
        raise HTTPException(404, f"video_path does not exist: {video_path} (upload it via POST /videos first)")
    try:
        meta = validate_video(video_path)
    except VideoValidationError as e:
        raise HTTPException(400, str(e)) from e

    job = create_job(meta)
    background_tasks.add_task(run_job, job.job_id, video_path, settings or ProcessingSettings())
    return job


@router.get("/jobs/{job_id}", response_model=Job)
async def get_job_status(job_id: str):
    job = get_job(job_id)
    if job is None:
        raise HTTPException(404, f"no such job: {job_id}")
    return job


@router.get("/jobs/{job_id}/diagnostics", response_model=BeforeAfterDiagnostics)
async def get_diagnostics(job_id: str):
    result = get_result(job_id)
    if result is None:
        raise HTTPException(404, "job not found or not finished yet")
    return BeforeAfterDiagnostics(before=result.diagnostics_before, after=result.diagnostics_after,
                                    improvement_summary=result.improvement)


@router.get("/jobs/{job_id}/motion")
async def get_motion(job_id: str):
    """Section 9.C/9.D: what the 3D viewport and before/after comparison actually render from."""
    result = get_result(job_id)
    if result is None:
        raise HTTPException(404, "job not found or not finished yet")
    from core.skeleton import JOINT_NAMES
    T = result.positions_processed.shape[0]
    frames = []
    for t in range(T):
        if not result.valid_mask[t]:
            continue
        source_frame = result.pose_result.frames[t]
        frames.append({
            "frame_index": source_frame.frame_index,
            "timestamp_sec": source_frame.timestamp_sec,
            "landmarks_2d": source_frame.landmarks[:, :2].tolist() if source_frame.detected and source_frame.landmarks is not None else None,
            "landmark_visibility": source_frame.visibility.tolist() if source_frame.detected and source_frame.visibility is not None else None,
            "positions_processed": result.positions_processed[t].tolist(),
            "positions_raw": result.positions_raw[t].tolist(),
            "confidences": result.confidences[t].tolist(),
            "rotations": {j: result.rotations_processed[j][t].tolist() for j in JOINT_NAMES},
            "foot_contact": {j: bool(mask[t]) for j, mask in result.foot_contact_result.contact_mask.items()},
        })
    return {"fps": result.pose_result.fps, "joint_names": JOINT_NAMES, "frames": frames}


_EXPORT_FILES = {"glb": "character.glb", "bvh": "motion.bvh", "npz": "motion.npz",
                  "report_json": "report.json", "report_md": "report.md"}


@router.get("/jobs/{job_id}/export/{export_format}")
async def download_export(job_id: str, export_format: str):
    if export_format not in _EXPORT_FILES:
        raise HTTPException(400, f"unknown export format '{export_format}'. Options: {list(_EXPORT_FILES)}")
    path = OUTPUTS_DIR / job_id / _EXPORT_FILES[export_format]
    if not path.exists():
        raise HTTPException(404, "export not found - job may not be finished yet")
    return FileResponse(path, filename=path.name)
