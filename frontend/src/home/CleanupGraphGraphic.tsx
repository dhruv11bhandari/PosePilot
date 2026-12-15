import { useMemo, useState } from "react";

export function CleanupGraphGraphic() {
  const [mode, setMode] = useState<"compare" | "cleaned">("compare");

  const { rawPath, cleanPath, dots } = useMemo(() => {
    const n = 44;
    const width = 560;
    const midY = 105;
    const rawPts: string[] = [];
    const cleanPts: string[] = [];
    const sampleDots: { x: number; y: number }[] = [];

    for (let i = 0; i < n; i++) {
      const t = i / (n - 1);
      const x = 18 + t * (width - 36);
      const base = Math.sin(t * Math.PI * 2.5) * 44 + Math.cos(t * Math.PI * 1.2) * 14;
      const jitter = Math.sin(i * 4.7) * 16 + Math.cos(i * 7.3) * 9;
      const yClean = midY - base;
      const yRaw = yClean - jitter;
      rawPts.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${yRaw.toFixed(1)}`);
      cleanPts.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${yClean.toFixed(1)}`);
      if (i % 6 === 0) sampleDots.push({ x, y: yClean });
    }
    return { rawPath: rawPts.join(" "), cleanPath: cleanPts.join(" "), dots: sampleDots };
  }, []);

  return (
    <div className="dw-panel">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, marginBottom: 14 }}>
        <div>
          <div style={{ fontSize: 16, fontFamily: "var(--font-display)", color: "var(--dw-moon)" }}>
            Motion smoothing
          </div>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <button className="dw-chip" aria-pressed={mode === "compare"} onClick={() => setMode("compare")}>
            Before / After
          </button>
          <button className="dw-chip" aria-pressed={mode === "cleaned"} onClick={() => setMode("cleaned")}>
            Studio Curve
          </button>
        </div>
      </div>

      <svg
        viewBox="0 0 560 210"
        role="img"
        aria-label="Motion curve comparison between noisy raw landmarks and PosePilot smoothed trajectory"
        style={{ width: "100%", height: "auto", display: "block", background: "#060a16", borderRadius: 6, border: "1px solid rgba(185, 200, 232, 0.14)" }}
      >
        <defs>
          <linearGradient id="dwGoldCurve" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#b9c8e8" />
            <stop offset="50%" stopColor="#f0c36d" />
            <stop offset="100%" stopColor="#ffffff" />
          </linearGradient>
        </defs>

        {/* Horizontal Studio Reticle Lines */}
        {[45, 105, 165].map((y) => (
          <line key={y} x1="18" y1={y} x2="542" y2={y} stroke="rgba(185, 200, 232, 0.12)" strokeDasharray="4 4" />
        ))}

        {/* Raw noisy path */}
        {mode === "compare" && (
          <path
            d={rawPath}
            fill="none"
            stroke="rgba(185, 200, 232, 0.42)"
            strokeWidth="1.75"
            strokeDasharray="4 3"
          />
        )}

        {/* Smoothed studio path */}
        <path
          d={cleanPath}
          fill="none"
          stroke="url(#dwGoldCurve)"
          strokeWidth="3"
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {dots.map((d, idx) => (
          <circle key={idx} cx={d.x} cy={d.y} r="4" fill="#f0c36d" stroke="#060a16" strokeWidth="1.5" />
        ))}

      </svg>
    </div>
  );
}
