"""Section 6.F / Section 9.F: the transparent, human-readable motion analysis report -
JSON (machine-readable) and Markdown (human-readable), both from the same DiagnosticsReport /
BeforeAfterDiagnostics Pydantic models, so the two can never drift out of sync with each other."""
from __future__ import annotations
import json
from pathlib import Path
from core.models import BeforeAfterDiagnostics


def export_report_json(path: str | Path, report: BeforeAfterDiagnostics) -> None:
    Path(path).write_text(report.model_dump_json(indent=2))


def export_report_markdown(path: str | Path, report: BeforeAfterDiagnostics, source_video: str) -> None:
    b, a, imp = report.before, report.after, report.improvement_summary
    lines = [
        f"# PosePilot Motion Analysis Report",
        f"",
        f"Source video: `{source_video}`",
        f"Frames analysed: {b.frame_count} ({b.duration_sec:.2f}s)",
        f"",
        f"## Before -> After",
        f"",
        f"| Metric | Before | After | Change |",
        f"|---|---|---|---|",
        f"| Jitter score | {b.jitter_score:.5f} | {a.jitter_score:.5f} | {imp['jitter_reduction_pct']:+.1f}% |",
        f"| Discontinuity count | {b.discontinuity_count} | {a.discontinuity_count} | {imp['discontinuity_reduction_pct']:+.1f}% |",
        f"| Constraint violations | {len(b.constraint_violations)} | {len(a.constraint_violations)} | {imp['constraint_violation_reduction_pct']:+.1f}% |",
        f"| Total foot sliding | {sum(b.foot_sliding_mm_equiv.values()):.5f} | {sum(a.foot_sliding_mm_equiv.values()):.5f} | {imp['foot_sliding_reduction_pct']:+.1f}% |",
        f"| Mean bone-length CV | {imp['mean_bone_length_cv_before']*100:.2f}% | {imp['mean_bone_length_cv_after']*100:.2f}% | - |",
        f"| Mean landmark confidence | {b.mean_confidence:.3f} | {a.mean_confidence:.3f} | - |",
        f"",
        f"*Positive % change = improvement (less jitter / fewer violations / less sliding).*",
        f"*These are measured values for this clip only - not universal quality percentages (see LIMITATIONS.md).*",
    ]
    if b.notes:
        lines += ["", "## Notes", *[f"- {n}" for n in b.notes]]
    Path(path).write_text("\n".join(lines) + "\n")
