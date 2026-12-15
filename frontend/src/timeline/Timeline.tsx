interface Props {
  frameCount: number;
  fps: number;
  frameIndex: number;
  onChange: (i: number) => void;
  playing: boolean;
  onTogglePlay: () => void;
}

function timecode(frame: number, fps: number): string {
  const totalSec = frame / fps;
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = Math.floor(totalSec % 60);
  const f = Math.floor(frame % fps);
  const pad = (n: number) => n.toString().padStart(2, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)}:${pad(f)}`;
}

export function Timeline({ frameCount, fps, frameIndex, onChange, playing, onTogglePlay }: Props) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: "var(--space-3)", padding: "var(--space-2) var(--space-3)" }}>
      <button onClick={onTogglePlay} aria-label={playing ? "Pause" : "Play"} style={{ width: 36 }}>
        {playing ? "❚❚" : "▶"}
      </button>
      <input
        type="range" min={0} max={Math.max(frameCount - 1, 0)} value={frameIndex}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ flex: 1 }}
      />
      <span className="mono" style={{ color: "var(--white-1)", fontSize: 12, minWidth: 110, textAlign: "right" }}>
        {timecode(frameIndex, fps)}
      </span>
      <span className="mono" style={{ color: "var(--white-2)", fontSize: 12, minWidth: 90, textAlign: "right" }}>
        frame {frameIndex}/{frameCount}
      </span>
    </div>
  );
}
