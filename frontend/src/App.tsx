import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createJob, demoVideoUrl, getDiagnostics, getMotion, pollJob, uploadDemoVideo, uploadVideo } from "./services/api";
import type { BeforeAfterDiagnostics, Job, MotionData, ProcessingSettings } from "./services/types";
import { DEFAULT_SETTINGS } from "./services/types";
import { VideoUpload } from "./components/VideoUpload";
import { PoseOverlay2D } from "./components/PoseOverlay2D";
import { ProcessingPanel } from "./components/ProcessingPanel";
import { ExportPanel } from "./components/ExportPanel";
import { Viewport3D } from "./viewport/Viewport3D";
import { Timeline } from "./timeline/Timeline";
import { DiagnosticsPanel } from "./diagnostics/DiagnosticsPanel";
import { HomePage } from "./home/HomePage";

type RightTab = "process" | "diagnostics" | "export";

function frameIndexAtTime(motion: MotionData, timeSec: number): number {
  const frames = motion.frames;
  let low = 0;
  let high = frames.length - 1;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (frames[mid].timestamp_sec < timeSec) low = mid + 1;
    else high = mid;
  }
  if (low > 0 && Math.abs(frames[low - 1].timestamp_sec - timeSec) < Math.abs(frames[low].timestamp_sec - timeSec)) {
    return low - 1;
  }
  return low;
}

export default function App() {
  const [view, setView] = useState<"home" | "studio">(() =>
    typeof window !== "undefined" && window.location.hash === "#studio" ? "studio" : "home"
  );
  const [videoPath, setVideoPath] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [motion, setMotion] = useState<MotionData | null>(null);
  const [diagnostics, setDiagnostics] = useState<BeforeAfterDiagnostics | null>(null);
  const [settings, setSettings] = useState<ProcessingSettings>(DEFAULT_SETTINGS);
  const [frameIndex, setFrameIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [tab, setTab] = useState<RightTab>("process");
  const [wireframe, setWireframe] = useState(false);
  const [compareRaw, setCompareRaw] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runJob = useCallback(async (path: string, s: ProcessingSettings) => {
    setError(null);
    try {
      const created = await createJob(path, s);
      setJob(created);
      const finished = await pollJob(created.job_id, setJob);
      if (finished.status === "failed") {
        setError(finished.error ?? "Processing failed.");
        return;
      }
      const [m, d] = await Promise.all([getMotion(finished.job_id), getDiagnostics(finished.job_id)]);
      setMotion(m);
      setDiagnostics(d);
      setFrameIndex(0);
      setPlaying(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const handleFile = useCallback(async (file: File) => {
    setUploading(true);
    setError(null);
    try {
      setVideoUrl(URL.createObjectURL(file));
      const { video_path } = await uploadVideo(file);
      setVideoPath(video_path);
      await runJob(video_path, settings);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  }, [runJob, settings]);

  const handleDemo = useCallback(async () => {
    setUploading(true);
    setError(null);
    try {
      const { video_path } = await uploadDemoVideo();
      setVideoPath(video_path);
      setVideoUrl(demoVideoUrl());
      await runJob(video_path, settings);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  }, [runJob, settings]);

  const resetStudio = useCallback(() => {
    if (videoUrl?.startsWith("blob:")) URL.revokeObjectURL(videoUrl);
    setVideoPath(null);
    setVideoUrl(null);
    setJob(null);
    setMotion(null);
    setDiagnostics(null);
    setFrameIndex(0);
    setPlaying(false);
    setTab("process");
    setWireframe(false);
    setCompareRaw(false);
    setError(null);
  }, [videoUrl]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    if (playing) {
      void video.play().catch(() => setPlaying(false));
    } else {
      video.pause();
    }
  }, [playing, videoUrl, motion]);

  useEffect(() => {
    if (!playing || !motion?.frames.length) return;
    let raf = 0;
    const syncFrame = () => {
      const video = videoRef.current;
      if (video) {
        const next = frameIndexAtTime(motion, video.currentTime);
        setFrameIndex((current) => current === next ? current : next);
      }
      raf = requestAnimationFrame(syncFrame);
    };
    raf = requestAnimationFrame(syncFrame);
    return () => cancelAnimationFrame(raf);
  }, [playing, motion]);

  const seekToMotionFrame = useCallback((index: number) => {
    const selected = Math.max(0, Math.min(index, (motion?.frames.length ?? 1) - 1));
    setPlaying(false);
    setFrameIndex(selected);
    const video = videoRef.current;
    const timestamp = motion?.frames[selected]?.timestamp_sec;
    if (video && timestamp !== undefined) {
      if (video.readyState >= 1) video.currentTime = timestamp;
      else video.addEventListener("loadedmetadata", () => { video.currentTime = timestamp; }, { once: true });
    }
  }, [motion]);

  useEffect(() => {
    const onHashChange = () => {
      setView(window.location.hash === "#studio" ? "studio" : "home");
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const enterStudio = useCallback(() => {
    if (window.location.hash !== "#studio") {
      window.location.hash = "#studio";
    }
    setView("studio");
    window.scrollTo({ top: 0 });
  }, []);

  const returnHome = useCallback(() => {
    setPlaying(false);
    if (window.location.hash === "#studio") {
      window.location.hash = "#top";
    }
    setView("home");
    window.scrollTo({ top: 0 });
  }, []);

  const launchDemoInStudio = useCallback(() => {
    enterStudio();
    void handleDemo();
  }, [enterStudio, handleDemo]);

  const busy = job !== null && job.status !== "done" && job.status !== "failed";
  const currentFrame = motion?.frames[Math.min(frameIndex, motion.frames.length - 1)] ?? null;

  const statusLabel = useMemo(() => {
    if (!job) return null;
    const labels: Record<string, string> = {
      queued: "Queued", extracting: "Extracting pose", processing: "Processing motion",
      retargeting: "Solving rotations", exporting: "Exporting", done: "Done", failed: "Failed",
    };
    return labels[job.status] ?? job.status;
  }, [job]);

  if (view === "home") {
    return <HomePage onEnterStudio={enterStudio} onLaunchDemo={launchDemoInStudio} />;
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100vh" }}>
      <header style={{
        display: "flex", alignItems: "center", gap: "var(--space-4)",
        padding: "var(--space-3) var(--space-5)", borderBottom: "1px solid var(--line-0)",
        background: "var(--black-1)",
      }}>
        <button onClick={returnHome} style={{ padding: "5px 10px", fontSize: 12 }}>
          ← Home
        </button>
        <h1 style={{ fontSize: 18 }}>PosePilot<span style={{ color: "var(--white-2)" }}> Studio</span></h1>
        {job?.video_metadata && (
          <span className="mono" style={{ fontSize: 12, color: "var(--white-2)" }}>
            {job.video_metadata.width}×{job.video_metadata.height} · {job.video_metadata.fps.toFixed(2)} fps ·{" "}
            {job.video_metadata.duration_sec.toFixed(1)}s
          </span>
        )}
        <div style={{ flex: 1 }} />
        {statusLabel && (
          <span className="mono" style={{ fontSize: 12, color: busy ? "var(--white-0)" : "var(--white-1)" }}>
            {statusLabel}{busy ? ` · ${Math.round((job?.progress ?? 0) * 100)}%` : ""}
          </span>
        )}
        {job?.status === "done" && (
          <button className="primary" onClick={resetStudio} style={{ padding: "7px 14px" }}>
            Done
          </button>
        )}
      </header>

      {error && (
        <div style={{ padding: "var(--space-2) var(--space-5)", background: "var(--black-2)", color: "var(--white-0)", fontSize: 13, borderBottom: "1px solid var(--line-0)" }}>
          {error}
        </div>
      )}

      {!motion ? (
        <main style={{ flex: 1, display: "flex", alignItems: "center", justifyContent: "center" }}>
          <div style={{ width: 480 }}>
            <VideoUpload onFile={handleFile} onDemo={handleDemo} busy={uploading || busy} />
          </div>
        </main>
      ) : (
        <div style={{ flex: 1, display: "flex", minHeight: 0 }}>
          <main style={{ flex: 1, display: "flex", flexDirection: "column", minWidth: 0 }}>
            <div style={{ flex: 1, display: "flex", minHeight: 0 }}>
              <div style={{ flex: 1, position: "relative", borderRight: "1px solid var(--line-0)" }}>
                {videoUrl && (
                  <video
                    ref={videoRef}
                    src={videoUrl}
                    muted
                    autoPlay={playing}
                    loop
                    playsInline
                    style={{ width: "100%", height: "100%", objectFit: "contain", display: "block" }}
                  />
                )}
                <div style={{ position: "absolute", inset: 0, pointerEvents: "none" }}>
                  <PoseOverlay2D
                    frame={currentFrame}
                    videoWidth={job?.video_metadata?.width ?? 854}
                    videoHeight={job?.video_metadata?.height ?? 480}
                  />
                </div>
                <div style={{ position: "absolute", top: 14, left: 14, display: "flex", alignItems: "center", gap: 8, padding: "7px 10px", border: "1px solid rgba(255,255,255,0.16)", borderRadius: 999, background: "rgba(10,10,10,0.72)", color: "var(--white-0)", fontSize: 11, letterSpacing: "0.06em", pointerEvents: "none" }}>
                  <span style={{ width: 7, height: 7, borderRadius: "50%", background: currentFrame?.landmarks_2d ? "#f4f4f4" : "#777", boxShadow: currentFrame?.landmarks_2d ? "0 0 8px rgba(255,255,255,0.75)" : "none" }} />
                  {currentFrame?.landmarks_2d ? "POSE TRACKING" : "NO POSE DETECTED"}
                </div>
              </div>
              <div style={{ flex: 1, position: "relative" }}>
                <Viewport3D frame={currentFrame} wireframe={wireframe} showRaw={compareRaw} />
                <div style={{ position: "absolute", top: 8, right: 8, display: "flex", gap: 6 }}>
                  <button onClick={() => setWireframe((w) => !w)} style={{ fontSize: 11 }}>
                    {wireframe ? "Solid" : "Wireframe"}
                  </button>
                  <button onClick={() => setCompareRaw((c) => !c)} style={{ fontSize: 11 }}>
                    {compareRaw ? "Showing raw" : "Showing processed"}
                  </button>
                </div>
              </div>
            </div>
            <div style={{ borderTop: "1px solid var(--line-0)", background: "var(--black-1)" }}>
              <Timeline
                frameCount={motion.frames.length}
                fps={motion.fps}
                frameIndex={frameIndex}
                onChange={seekToMotionFrame}
                playing={playing}
                onTogglePlay={() => setPlaying((value) => !value)}
              />
            </div>
          </main>

          <aside style={{ width: 320, borderLeft: "1px solid var(--line-0)", background: "var(--black-1)", display: "flex", flexDirection: "column" }}>
            <div style={{ display: "flex", borderBottom: "1px solid var(--line-0)" }}>
              {(["process", "diagnostics", "export"] as RightTab[]).map((t) => (
                <button
                  key={t}
                  onClick={() => setTab(t)}
                  style={{
                    flex: 1, borderRadius: 0, border: "none", borderBottom: tab === t ? "2px solid var(--white-0)" : "2px solid transparent",
                    background: "transparent", color: tab === t ? "var(--white-0)" : "var(--white-2)", textTransform: "capitalize",
                  }}
                >
                  {t}
                </button>
              ))}
            </div>
            <div style={{ padding: "var(--space-4)", overflowY: "auto" }}>
              {tab === "process" && (
                <ProcessingPanel
                  settings={settings}
                  onChange={setSettings}
                  busy={busy}
                  onReprocess={() => videoPath && runJob(videoPath, settings)}
                />
              )}
              {tab === "diagnostics" && <DiagnosticsPanel diagnostics={diagnostics} motion={motion} />}
              {tab === "export" && <ExportPanel jobId={job?.status === "done" ? job.job_id : null} />}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
