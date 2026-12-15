import type { ProcessingSettings, SmoothingMethod } from "../services/types";

interface Props {
  settings: ProcessingSettings;
  onChange: (s: ProcessingSettings) => void;
  onReprocess: () => void;
  busy: boolean;
}

const FILTER_LABELS: Record<SmoothingMethod, string> = {
  none: "None (raw)",
  moving_average: "Moving average",
  savgol: "Savitzky–Golay",
  one_euro: "One-Euro",
  butterworth: "Butterworth low-pass",
};

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "6px 0" }}>
      <span style={{ color: "var(--white-1)", fontSize: 13 }}>{label}</span>
      {children}
    </div>
  );
}

export function ProcessingPanel({ settings, onChange, onReprocess, busy }: Props) {
  const set = <K extends keyof ProcessingSettings>(key: K, value: ProcessingSettings[K]) =>
    onChange({ ...settings, [key]: value });

  return (
    <div>
      <h3 style={{ fontSize: 14, marginBottom: "var(--space-3)" }}>Motion processing</h3>

      <Row label="Smoothing filter">
        <select value={settings.smoothing_method} onChange={(e) => set("smoothing_method", e.target.value as SmoothingMethod)}>
          {Object.entries(FILTER_LABELS).map(([v, l]) => <option key={v} value={v}>{l}</option>)}
        </select>
      </Row>

      {settings.smoothing_method === "one_euro" && (
        <>
          <Row label="Min cutoff">
            <input type="range" min={0.1} max={5} step={0.1} value={settings.one_euro_min_cutoff}
                   onChange={(e) => set("one_euro_min_cutoff", Number(e.target.value))} />
          </Row>
          <Row label="Beta (speed coefficient)">
            <input type="range" min={0} max={2} step={0.05} value={settings.one_euro_beta}
                   onChange={(e) => set("one_euro_beta", Number(e.target.value))} />
          </Row>
        </>
      )}
      {settings.smoothing_method === "butterworth" && (
        <Row label="Cutoff (Hz)">
          <input type="range" min={1} max={15} step={0.5} value={settings.butterworth_cutoff_hz}
                 onChange={(e) => set("butterworth_cutoff_hz", Number(e.target.value))} />
        </Row>
      )}

      <div style={{ height: 1, background: "var(--line-0)", margin: "var(--space-3) 0" }} />

      <Row label="Foot lock (contact IK)">
        <input type="checkbox" checked={settings.apply_foot_lock}
               onChange={(e) => set("apply_foot_lock", e.target.checked)} />
      </Row>
      <Row label="Joint constraint flags">
        <input type="checkbox" checked={settings.apply_joint_constraints}
               onChange={(e) => set("apply_joint_constraints", e.target.checked)} />
      </Row>
      <Row label="Max interpolation gap">
        <input type="range" min={1} max={20} value={settings.max_interpolation_gap_frames}
               onChange={(e) => set("max_interpolation_gap_frames", Number(e.target.value))} />
      </Row>

      <button className="primary" style={{ width: "100%", marginTop: "var(--space-4)" }}
              onClick={onReprocess} disabled={busy}>
        {busy ? "Processing…" : "Reprocess with these settings"}
      </button>
    </div>
  );
}
