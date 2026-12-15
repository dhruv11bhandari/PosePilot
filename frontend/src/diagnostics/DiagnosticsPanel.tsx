import type { BeforeAfterDiagnostics, MotionData } from "../services/types";

interface Props {
  diagnostics: BeforeAfterDiagnostics | null;
  motion: MotionData | null;
}

function MetricRow({ label, before, after, pct, unit = "" }: {
  label: string; before: number; after: number; pct?: number; unit?: string;
}) {
  return (
    <div style={{ padding: "8px 0", borderBottom: "1px solid var(--line-0)" }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, color: "var(--white-1)" }}>
        <span>{label}</span>
        {pct !== undefined && (
          <span className="mono" style={{ color: pct >= 0 ? "var(--white-0)" : "var(--white-2)" }}>
            {pct >= 0 ? "+" : ""}{pct.toFixed(1)}%
          </span>
        )}
      </div>
      <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontSize: 13, marginTop: 2 }}>
        <span style={{ color: "var(--white-2)" }}>{before.toFixed(3)}{unit}</span>
        <span>→</span>
        <span>{after.toFixed(3)}{unit}</span>
      </div>
    </div>
  );
}

/** A minimal inline line chart drawn as raw SVG — confidence over time is genuinely a signal
 * worth seeing as a waveform, not decoration (Section 9.E "confidence timeline"). */
function Sparkline({ values, height = 44 }: { values: number[]; height?: number }) {
  if (values.length === 0) return null;
  const width = 280;
  const max = Math.max(...values, 1e-6);
  const min = Math.min(...values, 0);
  const span = max - min || 1;
  const points = values
    .map((v, i) => `${(i / (values.length - 1)) * width},${height - ((v - min) / span) * height}`)
    .join(" ");
  return (
    <svg width={width} height={height} style={{ display: "block" }}>
      <polyline points={points} fill="none" stroke="var(--white-0)" strokeWidth={1.25} />
    </svg>
  );
}

export function DiagnosticsPanel({ diagnostics, motion }: Props) {
  if (!diagnostics) {
    return <p style={{ color: "var(--white-2)", fontSize: 13 }}>No diagnostics yet — process a video first.</p>;
  }
  const { before, after, improvement_summary: imp } = diagnostics;
  const totalSlideBefore = Object.values(before.foot_sliding_mm_equiv).reduce((a, b) => a + b, 0);
  const totalSlideAfter = Object.values(after.foot_sliding_mm_equiv).reduce((a, b) => a + b, 0);

  const confidenceSeries = motion?.frames.map((f) => f.confidences.reduce((a, b) => a + b, 0) / f.confidences.length) ?? [];

  return (
    <div>
      <h3 style={{ fontSize: 14, marginBottom: "var(--space-2)" }}>Motion quality</h3>
      <p style={{ fontSize: 12, color: "var(--white-2)", marginTop: 0, marginBottom: "var(--space-4)" }}>
        Measured on this clip only — not a universal quality score.
      </p>

      <MetricRow label="Jitter score" before={before.jitter_score} after={after.jitter_score} pct={imp.jitter_reduction_pct} />
      <MetricRow label="Discontinuities" before={before.discontinuity_count} after={after.discontinuity_count} pct={imp.discontinuity_reduction_pct} />
      <MetricRow label="Constraint violations" before={before.constraint_violations.length} after={after.constraint_violations.length} pct={imp.constraint_violation_reduction_pct} />
      <MetricRow label="Total foot sliding" before={totalSlideBefore} after={totalSlideAfter} pct={imp.foot_sliding_reduction_pct} />

      <div style={{ marginTop: "var(--space-5)" }}>
        <div style={{ fontSize: 12.5, color: "var(--white-1)", marginBottom: 4 }}>Confidence timeline</div>
        <Sparkline values={confidenceSeries} />
      </div>

      {before.notes.length > 0 && (
        <div style={{ marginTop: "var(--space-4)", fontSize: 12, color: "var(--white-2)" }}>
          {before.notes.map((n, i) => <p key={i} style={{ margin: "4px 0" }}>{n}</p>)}
        </div>
      )}
    </div>
  );
}
