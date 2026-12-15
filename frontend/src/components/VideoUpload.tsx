import { useRef } from "react";
import { demoVideoUrl } from "../services/api";

interface Props {
  onFile: (f: File) => void;
  onDemo: () => void;
  busy: boolean;
}

export function VideoUpload({ onFile, onDemo, busy }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  return (
    <div
      style={{ width: "min(760px, calc(100vw - 48px))", color: "var(--white-1)" }}
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        const f = e.dataTransfer.files?.[0];
        if (f) onFile(f);
      }}
    >
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
        <section style={{ border: "1px dashed var(--line-1)", borderRadius: "var(--radius-md)", padding: "36px 24px", textAlign: "center" }}>
          <p style={{ fontFamily: "var(--font-display)", fontSize: 18, color: "var(--white-0)", margin: 0 }}>Upload your video</p>
          <p style={{ fontSize: 12.5, marginTop: 8, color: "var(--white-2)" }}>Drop a video here or choose a file</p>
          <p style={{ fontSize: 11, marginTop: 4, color: "var(--white-2)" }}>MP4, MOV, AVI, MKV, WebM</p>
          <button className="primary" style={{ marginTop: "var(--space-4)" }} disabled={busy}
                  onClick={() => inputRef.current?.click()}>
            {busy ? "Loading…" : "Choose video"}
          </button>
        </section>
        <section style={{ border: "1px solid var(--line-0)", borderRadius: "var(--radius-md)", padding: "36px 24px", textAlign: "center", background: "var(--black-1)" }}>
          <p style={{ fontFamily: "var(--font-display)", fontSize: 18, color: "var(--white-0)", margin: 0 }}>Try the demo</p>
          <p style={{ fontSize: 12.5, marginTop: 8, color: "var(--white-2)" }}>Preview a real sample clip, then process it</p>
          <video
            src={demoVideoUrl()}
            muted
            autoPlay
            loop
            playsInline
            preload="metadata"
            aria-label="Preview of the PosePilot jogging demo video"
            style={{ width: "100%", height: 120, marginTop: 14, borderRadius: "var(--radius-sm)", objectFit: "cover", background: "var(--black-2)" }}
          />
          <button style={{ marginTop: "var(--space-4)" }} disabled={busy} onClick={onDemo}>
            {busy ? "Loading…" : "Use demo video"}
          </button>
        </section>
      </div>
      <input
        ref={inputRef} type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/webm,video/x-matroska"
        style={{ display: "none" }}
        onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); }}
      />
    </div>
  );
}
