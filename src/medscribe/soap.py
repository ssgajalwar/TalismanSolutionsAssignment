"""Part B orchestration: transcript -> validated SOAPDocument (+ Markdown + audit report)."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from . import __version__
from .config import Settings, get_settings
from .errors import InputError, SchemaError
from .llm import LLMClient
from .logging_setup import elapsed_ms
from .prompts import prompt_sha256, soap_messages
from .provenance import Provenance, utc_now_iso
from .render import to_markdown
from .schema import Encounter, SOAPDocument, strict_json_schema
from .validators import ValidationReport, validate

log = logging.getLogger(__name__)

CHARS_PER_TOKEN = 3.5  # conservative: English clinical text averages ~4 chars/token
COMPLETION_RESERVE = 4096  # tokens kept free for the model's answer (llm.chat_json default max_tokens)

# Dictation openers that signal a new encounter. Keep this list small; a cue only matters at a sentence start.
ENCOUNTER_CUES = ("next patient", "patient number", "new patient", "moving on to", "this is dr")
_CUE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=(?:" + "|".join(ENCOUNTER_CUES) + r")\b)|\n\s*\n", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (no tokenizer dependency): ceil(chars / 3.5)."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def transcript_budget(settings: Settings) -> int:
    """Tokens available for transcript text per call: context window minus prompt overhead and completion reserve."""
    overhead = sum(estimate_tokens(m["content"]) for m in soap_messages(""))
    return max(settings.llm_context_tokens - overhead - COMPLETION_RESERVE, 1)


def _hard_split(text: str, budget: int) -> list[str]:
    """Last resort for a single sentence over budget: cut on word boundaries."""
    max_chars = max(int(budget * CHARS_PER_TOKEN), 1)
    out, cur = [], ""
    for word in text.split():
        if len(word) > max_chars:  # unbroken run of characters
            if cur:
                out.append(cur)
                cur = ""
            out.extend(word[i : i + max_chars] for i in range(0, len(word), max_chars))
        elif len(cur) + len(word) + (1 if cur else 0) > max_chars:
            out.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    if cur:
        out.append(cur)
    return out


def _pack(pieces: list[str], budget: int) -> list[str]:
    chunks, cur = [], ""
    for piece in pieces:
        joined = f"{cur} {piece}" if cur else piece
        if cur and estimate_tokens(joined) > budget:
            chunks.append(cur)
            cur = piece
        else:
            cur = joined
    if cur:
        chunks.append(cur)
    return chunks


def split_transcript(transcript: str, budget: int) -> list[str]:
    """Split into chunks of at most `budget` estimated tokens, deterministically (no LLM call).

    Encounter boundaries (paragraph breaks and ENCOUNTER_CUES) are preferred; consecutive encounters are packed
    together while they fit. An encounter over budget is packed by sentences, and a single sentence over budget
    is cut on word boundaries.
    """
    text = transcript.strip()
    if estimate_tokens(text) <= budget:
        return [text]
    pieces: list[str] = []
    for enc in (e.strip() for e in _CUE_SPLIT.split(text)):
        if not enc:
            continue
        if estimate_tokens(enc) <= budget:
            pieces.append(enc)
            continue
        sentences = [
            x
            for sent in _SENTENCE_SPLIT.split(enc)
            for x in ([sent] if estimate_tokens(sent) <= budget else _hard_split(sent, budget))
        ]
        pieces.extend(_pack(sentences, budget))
    return _pack(pieces, budget)


@dataclass
class SOAPResult:
    note: SOAPDocument  # validated + corrected note (final deliverable)
    raw_note: SOAPDocument  # note exactly as the LLM produced it (kept for audit)
    report: ValidationReport
    markdown: str
    llm_usage: dict[str, Any]
    provenance: Provenance

    def save(self, out_dir: str | Path, stem: str = "soap_note") -> dict[str, Path]:
        """Write the note, Markdown, validation report and raw LLM note.

        `<stem>.json` is the SOAPDocument (`{"encounters": [...]}`) plus a sibling top-level `provenance` key;
        `validation_report.json` also carries a top-level `provenance` key.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {
            "json": out / f"{stem}.json",
            "markdown": out / f"{stem}.md",
            "report": out / "validation_report.json",
            "raw": out / f"{stem}_llm_raw.json",
        }
        prov = self.provenance.model_dump()
        paths["json"].write_text(
            json.dumps({**self.note.model_dump(mode="json"), "provenance": prov}, indent=2), encoding="utf-8"
        )
        paths["markdown"].write_text(self.markdown, encoding="utf-8")
        paths["report"].write_text(
            json.dumps({**self.report.to_dict(), "llm_usage": self.llm_usage, "provenance": prov}, indent=2),
            encoding="utf-8",
        )
        paths["raw"].write_text(self.raw_note.model_dump_json(indent=2), encoding="utf-8")
        return paths


def generate_soap_document(
    transcript: str, llm: LLMClient, model: str | None = None, max_repairs: int = 1, request_id: str | None = None
) -> tuple[SOAPDocument, dict[str, Any]]:
    """Call the LLM and validate its output against the schema, retrying with the
    validation error fed back to the model if the output does not conform."""
    if not transcript or not transcript.strip():
        raise InputError("Transcript is empty.", code="empty_transcript")
    messages = soap_messages(transcript)
    schema = strict_json_schema(SOAPDocument)
    for attempt in range(max_repairs + 1):
        data, usage = llm.chat_json(
            messages, model=model, json_schema=schema, schema_name="soap_note", request_id=request_id
        )
        try:
            return SOAPDocument.model_validate(data), usage
        except ValidationError as e:
            # e.errors() entries echo input values (PHI): log/raise only counts and field paths.
            paths = sorted({".".join(str(p) for p in err["loc"]) for err in e.errors()})
            summary = f"{e.error_count()} validation error(s) at: {', '.join(paths)}"
            log.warning(
                "SOAP output failed schema validation attempt=%d request_id=%s %s", attempt + 1, request_id, summary
            )
            if attempt == max_repairs:
                raise SchemaError(f"LLM output did not match the SOAP schema: {summary}") from None
            messages = [
                *messages,
                {"role": "assistant", "content": json.dumps(data)},
                {
                    "role": "user",
                    "content": f"That JSON does not match the required schema:\n{e}\n"
                    "Return the corrected JSON object only.",
                },
            ]
    raise AssertionError("unreachable")


def _add_usage(total: dict[str, Any], usage: dict[str, Any]) -> dict[str, Any]:
    for key in ("prompt_tokens", "completion_tokens"):
        if usage.get(key) is not None:
            total[key] = (total.get(key) or 0) + usage[key]
    return total


def generate_soap_chunked(
    transcript: str, llm: LLMClient, settings: Settings, request_id: str | None = None
) -> tuple[SOAPDocument, dict[str, Any]]:
    """Generate a SOAP document, splitting by encounter when the transcript exceeds the context budget.
    One chunk (the normal case) is a single `generate_soap_document` call."""
    if not transcript or not transcript.strip():
        raise InputError("Transcript is empty.", code="empty_transcript")
    budget = transcript_budget(settings)
    chunks = split_transcript(transcript, budget)
    if len(chunks) > settings.max_chunks:
        raise InputError(
            f"Transcript too long: ~{estimate_tokens(transcript)} tokens needs {len(chunks)} chunks "
            f"(budget {budget} tokens per chunk, max_chunks={settings.max_chunks}).",
            code="transcript_too_long",
        )
    if len(chunks) == 1:
        return generate_soap_document(chunks[0], llm, model=settings.llm_model, request_id=request_id)
    log.info("Transcript split into %d chunks request_id=%s", len(chunks), request_id)
    encounters: list[Encounter] = []
    usage: dict[str, Any] = {}
    for chunk in chunks:
        doc, u = generate_soap_document(chunk, llm, model=settings.llm_model, request_id=request_id)
        encounters.extend(doc.encounters)
        usage = _add_usage(usage, u)
        usage.setdefault("model", u.get("model"))
    return SOAPDocument(encounters=encounters), usage


def transcript_to_soap(
    transcript: str,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    use_judge: bool | None = None,
    request_id: str | None = None,
    transcript_meta: dict[str, Any] | None = None,
) -> SOAPResult:
    """`use_judge=None` defers to `settings.use_judge`; an explicit bool wins.
    `transcript_meta` optionally carries ASR provenance (see `Transcript.asr_provenance()`)."""
    started_at = utc_now_iso()
    settings = settings or get_settings()
    skipped_reason = None
    if use_judge is None:
        use_judge = settings.use_judge
        skipped_reason = None if use_judge else "disabled_by_config"
    elif not use_judge:
        skipped_reason = "disabled_by_request"
    llm = llm or LLMClient(settings)
    started = time.perf_counter()
    raw_doc, usage = generate_soap_chunked(transcript, llm, settings, request_id=request_id)
    log.info(
        "stage llm_generate done",
        extra={
            "stage": "llm_generate",
            "duration_ms": elapsed_ms(started),
            "model": usage.get("model"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        },
    )
    started = time.perf_counter()
    fixed, report = validate(raw_doc, transcript, llm=llm if use_judge else None, judge_model=settings.judge_model)
    log.info("stage validate done", extra={"stage": "validate", "duration_ms": elapsed_ms(started)})
    report.judge_skipped_reason = skipped_reason
    asr = transcript_meta or {}
    provenance = Provenance(
        asr_backend=asr.get("asr_backend"),
        asr_model=asr.get("asr_model"),
        asr_library_version=asr.get("asr_library_version"),
        audio_sha256=asr.get("audio_sha256"),
        asr_backend_fallback=asr.get("asr_backend_fallback"),
        llm_model_requested=settings.llm_model,
        llm_model_returned=usage.get("model"),
        judge_model=settings.judge_model if use_judge else None,
        prompt_sha256=prompt_sha256(),
        package_version=__version__,
        started_at=started_at,
        finished_at=utc_now_iso(),
    )
    return SOAPResult(
        note=fixed,
        raw_note=raw_doc,
        report=report,
        markdown=to_markdown(fixed, report),
        llm_usage=usage,
        provenance=provenance,
    )
