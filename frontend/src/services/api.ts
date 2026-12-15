import type { Job, VideoMetadata, BeforeAfterDiagnostics, MotionData, ProcessingSettings } from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8000/api";

export async function uploadDemoVideo(): Promise<{ video_path: string }> {
  const res = await fetch(`${BASE}/videos/demo`, { method: "POST" });
  return handle(res);
}

export function demoVideoUrl(): string {
  return `${BASE}/videos/demo/file`;
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`${res.status} ${res.statusText}: ${body}`);
  }
  return res.json() as Promise<T>;
}

export async function uploadVideo(file: File): Promise<{ video_path: string; metadata: VideoMetadata }> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${BASE}/videos`, { method: "POST", body: form });
  return handle(res);
}

export async function createJob(videoPath: string, settings: ProcessingSettings): Promise<Job> {
  const params = new URLSearchParams({ video_path: videoPath });
  const res = await fetch(`${BASE}/jobs?${params}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(settings),
  });
  return handle(res);
}

export async function getJob(jobId: string): Promise<Job> {
  return handle(await fetch(`${BASE}/jobs/${jobId}`));
}

export async function getDiagnostics(jobId: string): Promise<BeforeAfterDiagnostics> {
  return handle(await fetch(`${BASE}/jobs/${jobId}/diagnostics`));
}

export async function getMotion(jobId: string): Promise<MotionData> {
  return handle(await fetch(`${BASE}/jobs/${jobId}/motion`));
}

export function exportUrl(jobId: string, format: "glb" | "bvh" | "npz" | "report_json" | "report_md"): string {
  return `${BASE}/jobs/${jobId}/export/${format}`;
}

/** Polls a job until it reaches a terminal state, calling onUpdate after every poll. */
export async function pollJob(jobId: string, onUpdate: (job: Job) => void,
                               intervalMs = 800, maxWaitMs = 10 * 60 * 1000): Promise<Job> {
  const start = Date.now();
  while (true) {
    const job = await getJob(jobId);
    onUpdate(job);
    if (job.status === "done" || job.status === "failed") return job;
    if (Date.now() - start > maxWaitMs) throw new Error("timed out waiting for job to finish");
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}
