import { exportUrl } from "../services/api";

interface Props {
  jobId: string | null;
}

const FORMATS: { key: Parameters<typeof exportUrl>[1]; label: string; desc: string }[] = [
  { key: "glb", label: "GLB", desc: "Animated character (skeleton + skin + keyframes)" },
  { key: "bvh", label: "BVH", desc: "Skeleton animation for Blender / Motion Builder" },
  { key: "npz", label: "NPZ", desc: "Raw positions, rotations, confidences (NumPy)" },
  { key: "report_md", label: "Report (.md)", desc: "Human-readable motion analysis" },
  { key: "report_json", label: "Report (.json)", desc: "Machine-readable motion analysis" },
];

export function ExportPanel({ jobId }: Props) {
  return (
    <div>
      <h3 style={{ fontSize: 14, marginBottom: "var(--space-3)" }}>Export</h3>
      <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-2)" }}>
        {FORMATS.map(({ key, label, desc }) => (
          <a
            key={key}
            href={jobId ? exportUrl(jobId, key) : undefined}
            style={{
              display: "flex", justifyContent: "space-between", alignItems: "center",
              padding: "10px 12px", border: "1px solid var(--line-0)", borderRadius: "var(--radius-sm)",
              textDecoration: "none", color: jobId ? "var(--white-0)" : "var(--white-2)",
              pointerEvents: jobId ? "auto" : "none", cursor: jobId ? "pointer" : "default",
            }}
            download
          >
            <span>
              <span className="mono" style={{ fontWeight: 600 }}>{label}</span>
              <div style={{ fontSize: 11.5, color: "var(--white-2)", marginTop: 2 }}>{desc}</div>
            </span>
          </a>
        ))}
      </div>
    </div>
  );
}
