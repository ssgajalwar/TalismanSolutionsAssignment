"""Render a SOAPDocument as human-readable Markdown (the format shown in the assignment brief)."""

from __future__ import annotations

from .schema import SOAPDocument
from .validators import ValidationReport

_SECTIONS = [("subjective", "Subjective"), ("objective", "Objective"), ("assessment", "Assessment"), ("plan", "Plan")]


def to_markdown(doc: SOAPDocument, report: ValidationReport | None = None, title: str = "SOAP Note") -> str:
    lines = [f"# {title}", ""]
    multi = len(doc.encounters) > 1
    for i, enc in enumerate(doc.encounters, 1):
        if multi:
            lines += [f"## Encounter {i}: {enc.patient_summary}", ""]
        else:
            lines += [f"**Patient:** {enc.patient_summary}", ""]
        h = "###" if multi else "##"
        for key, label in _SECTIONS:
            items = getattr(enc, key)
            lines.append(f"{h} {label}")
            lines += [f"- {it.text}" for it in items] if items else ["- _Not documented._"]
            lines.append("")
    if report is not None:
        s = report.to_dict()["summary"]
        if s["judge_used"]:
            judge_state = "on"
        elif s["judge_error"]:
            judge_state = f"off (failed: {s['judge_error']})"  # exception type + fixed text, never content
        elif s["judge_skipped_reason"]:
            judge_state = f"off ({s['judge_skipped_reason']})"
        else:
            judge_state = "off"
        lines += [
            "---",
            "### Validation",
            f"- Objective items checked for patient-reported content: {s['objective_items_checked']} "
            f"(LLM judge {judge_state})",
            f"- Moved Objective to Subjective: {s['moved_to_subjective']}",
            f"- Flagged for clinician review: {s['flagged_for_review']}",
            f"- Items whose source quote was not found in the transcript: {s['ungrounded_items']}",
        ]
        for d in report.moved:
            lines.append(f'  - moved: "{d.text}" (rules: {", ".join(d.rule_hits) or "none"}; judge: {d.judge_label})')
        for d in report.flagged:
            lines.append(f'  - review: "{d.text}" (rules: {", ".join(d.rule_hits)}; judge: {d.judge_reason})')
        for g in report.ungrounded_items:
            lines.append(f'  - ungrounded ({g.section}, score {g.score}): "{g.text}"')
        lines.append("")
    return "\n".join(lines)
