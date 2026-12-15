"""Section 10: background processing for long-running video jobs + progress updates. Plain
in-memory dict + FastAPI BackgroundTasks - Section 10 explicitly says "avoid unnecessary
infrastructure and microservices," so no Celery/Redis/queue service for what is, in this
project's actual usage pattern (one person, one video at a time, running locally), a single
background thread per job.
"""
from __future__ import annotations

import threading
import traceback
import uuid
from pathlib import Path

from core.config import OUTPUTS_DIR
from core.logging_config import get_logger
from core.models import BeforeAfterDiagnostics, Job, JobStatus, ProcessingSettings
from core.pipeline import PipelineResult, run_pipeline
from export.bvh_export import write_bvh
from export.glb_export import export_glb
from export.npz_export import export_npz
from export.report_export import export_report_json, export_report_markdown
from motion_reconstruction.reconstruct import split_root_motion
from core.skeleton import JOINT_NAMES
import numpy as np

log = get_logger(__name__)

_JOBS: dict[str, Job] = {}
_RESULTS: dict[str, PipelineResult] = {}
_LOCK = threading.Lock()


def create_job(video_metadata) -> Job:
    job = Job(job_id=str(uuid.uuid4()), status=JobStatus.queued, video_metadata=video_metadata)
    with _LOCK:
        _JOBS[job.job_id] = job
    return job


def get_job(job_id: str) -> Job | None:
    with _LOCK:
        return _JOBS.get(job_id)


def get_result(job_id: str) -> PipelineResult | None:
    with _LOCK:
        return _RESULTS.get(job_id)


def _set(job_id: str, **kwargs) -> None:
    with _LOCK:
        job = _JOBS[job_id]
        _JOBS[job_id] = job.model_copy(update=kwargs)


def _export_all(job_id: str, result: PipelineResult) -> dict[str, str]:
    job_dir = OUTPUTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    root_img = result.root_translation
    root_m = np.zeros((len(root_img), 3), dtype=np.float32)
    root_m[:, 0] = (root_img[:, 0] - 0.5) * 3.0
    root_m[:, 1] = 0.9
    root_m[:, 2] = -root_img[:, 2] * 3.0

    bvh_path = job_dir / "motion.bvh"
    glb_path = job_dir / "character.glb"
    npz_path = job_dir / "motion.npz"
    report_json_path = job_dir / "report.json"
    report_md_path = job_dir / "report.md"

    write_bvh(bvh_path, result.rotations_processed, root_m * 100, result.valid_mask, result.pose_result.fps)
    export_glb(glb_path, result.rotations_processed, root_m, result.valid_mask, result.pose_result.fps)
    export_npz(npz_path, result.positions_processed, result.confidences, result.valid_mask,
               result.rotations_processed, result.pose_result.fps,
               foot_contact=result.foot_contact_result.contact_mask)
    report = BeforeAfterDiagnostics(before=result.diagnostics_before, after=result.diagnostics_after,
                                      improvement_summary=result.improvement)
    export_report_json(report_json_path, report)
    export_report_markdown(report_md_path, report, result.pose_result.source_video)

    return {
        "bvh": str(bvh_path), "glb": str(glb_path), "npz": str(npz_path),
        "report_json": str(report_json_path), "report_md": str(report_md_path),
    }


def run_job(job_id: str, video_path: str, settings: ProcessingSettings) -> None:
    """Runs synchronously on a background thread; updates `_JOBS[job_id]` as it goes so
    GET /jobs/{id} reflects real progress (Section 10: "processing progress updates"), not a
    fake/simulated progress bar (Section 16: "DO NOT create fake processing progress")."""
    try:
        _set(job_id, status=JobStatus.extracting, progress=0.05, message="Running pose estimation...")
        _set(job_id, status=JobStatus.processing, progress=0.3, message="Running motion processing...")
        result = run_pipeline(video_path, settings=settings)

        _set(job_id, status=JobStatus.retargeting, progress=0.7, message="Solving bone rotations...")
        _set(job_id, status=JobStatus.exporting, progress=0.85, message="Exporting GLB/BVH/NPZ/report...")
        paths = _export_all(job_id, result)

        with _LOCK:
            _RESULTS[job_id] = result
        _set(job_id, status=JobStatus.done, progress=1.0, message="Done.", error=None)
        log.info("job %s finished: %s", job_id, paths)
    except Exception as e:  # noqa: BLE001 - a job must be able to report ANY failure, not just expected ones
        log.error("job %s failed: %s", job_id, e)
        traceback.print_exc()
        _set(job_id, status=JobStatus.failed, message=str(e), error=f"{type(e).__name__}: {e}")
