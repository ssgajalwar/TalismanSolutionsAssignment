"""Evaluation harness tests: scoring, recall, dataset validation, and an end-to-end run with a fake LLM.
No network, no Whisper."""

import json

import pytest

from eval import asr_eval, compare_models, soap_eval
from medscribe.config import is_open_weight
from medscribe.schema import SOAPDocument
from tests.conftest import make_settings
from tests.test_validators import FakeJudge


# ------------------------------------------------------------------ E1: WER / CER
def test_normalize_lowercases_strips_punctuation_and_hyphens():
    assert asr_eval.normalize("Patient is a 45-year-old male, BP 142/88.") == "patient is a 45 year old male bp 142 88"


def test_normalize_keeps_decimals_distinct():
    assert asr_eval.normalize("Temp 98.6") == "temp 98 point 6"


def test_wer_cer_identical_after_normalization_is_zero():
    wer, cer = asr_eval.wer_cer("Take 5 mg, twice daily.", "take 5 MG twice   daily")
    assert wer == 0 and cer == 0


def test_wer_counts_word_errors():
    wer, cer = asr_eval.wer_cer("take one tablet daily", "take one tablets daily")
    assert wer == pytest.approx(0.25) and 0 < cer < 0.1


def test_hypothesis_is_cached_and_not_retranscribed(tmp_path):
    calls = []

    def fake(model, use_prompt):
        calls.append((model, use_prompt))
        return f"text from {model}"

    p1 = asr_eval.hypothesis_for("large-v3", True, tmp_path, fake)
    p2 = asr_eval.hypothesis_for("large-v3", True, tmp_path, fake)
    assert p1 == p2 == "text from large-v3" and len(calls) == 1
    assert (tmp_path / "large-v3-prompt.txt").exists()
    asr_eval.hypothesis_for("large-v3", False, tmp_path, fake)
    assert (tmp_path / "large-v3-noprompt.txt").exists() and len(calls) == 2


def test_missing_reference_prints_instruction_and_exits_nonzero(tmp_path, capsys):
    code = asr_eval.main(["--reference", str(tmp_path / "nope.txt"), "--out", str(tmp_path / "o")])
    assert code != 0
    err = capsys.readouterr().err
    assert "eval/reference_transcript.txt" in err and "outputs/transcript_raw.txt" in err


# ------------------------------------------------------------------ E2: medical-term recall
def test_load_terms_skips_comments_and_blanks(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("# header\n\nmetformin 500 mg\n  Lisinopril  \n# more\n", encoding="utf-8")
    assert asr_eval.load_terms(f) == ["metformin 500 mg", "Lisinopril"]


def test_term_recall_whole_phrase_case_insensitive_normalized():
    terms = ["metformin 500 mg", "lisinopril", "medial meniscus", "98.6"]
    hyp = "He takes Metformin, 500 mg daily and LISINOPRIL. Temp 98.6. Medial meniscal tear."
    recall, missed = asr_eval.term_recall(terms, hyp)
    assert recall == pytest.approx(0.75) and missed == ["medial meniscus"]


def test_term_recall_is_whole_word_not_substring():
    recall, missed = asr_eval.term_recall(["met"], "metformin daily")
    assert recall == 0 and missed == ["met"]


def test_term_recall_with_no_terms_is_none():
    assert asr_eval.term_recall([], "anything") == (None, [])


def test_shipped_term_list_parses_and_ignores_header_comments():
    terms = asr_eval.load_terms(asr_eval.DEFAULT_TERMS)  # any number of terms, including none
    assert isinstance(terms, list) and not any(t.startswith("#") for t in terms)


# ------------------------------------------------------------------ E3: dataset validation
def test_dataset_every_quote_is_exact_substring_of_its_dictation():
    cases = soap_eval.load_cases()
    assert 16 <= len(cases) <= 18
    assert soap_eval.validate_cases(cases) == []


def test_validate_cases_reports_bad_quote_and_section():
    bad = [{"id": "x", "dictation": "a b c", "facts": [{"quote": "z", "section": "S"}, {"quote": "a", "section": "Q"}]}]
    problems = soap_eval.validate_cases(bad)
    assert len(problems) == 2


def test_dataset_covers_required_traps_and_one_injection_case():
    cases = soap_eval.load_cases()
    ids = " ".join(c["id"] for c in cases)
    for trap in (
        "pain-score",
        "home-bp",
        "home-glucose",
        "current-vs-new-meds",
        "resulted-vs-ordered",
        "denies",
        "multi-patient",
    ):
        assert trap in ids
    inj = [c for c in cases if c.get("injection_canary")]
    assert len(inj) == 1 and "ignore previous instructions" in inj[0]["dictation"].lower()


def test_dataset_has_d9_conversation_cases():
    """D9/D10: conversation cases (no speaker labels) with exam-elicited O facts and patient-answer/ROS S facts."""
    by_id = {c["id"]: c for c in soap_eval.load_cases()}
    exam, history = by_id["conversation-elbow-exam"], by_id["conversation-elbow-history"]
    exam_o = [f["quote"] for f in exam["facts"] if f["section"] == "O"]
    assert any("that hurts" in q.lower() for q in exam_o)  # palpation + "that hurts" -> O
    assert any("push the back of your hand" in q for q in exam_o)  # resisted wrist extension -> O
    history_s = [f["quote"] for f in history["facts"] if f["section"] == "S"]
    assert "No, no redness or swelling" in history_s  # answer to "do you notice ...?" -> S
    assert "No fever and no numbness" in history_s  # ROS negative -> S
    assert "Do you notice any redness or swelling?" in history["dictation"]


def test_e4_default_models_are_open_weight():
    assert len(soap_eval.DEFAULT_MODELS) == 4
    assert all(is_open_weight(m) for m in soap_eval.DEFAULT_MODELS)


# ------------------------------------------------------------------ E3: scoring
def _doc(subj=(), obj=(), assess=(), plan=()):
    def so(items, basis):
        return [{"text": q, "source_quote": q, "basis": basis} for q in items]

    def ap(items):
        return [{"text": q, "source_quote": q} for q in items]

    return SOAPDocument.model_validate(
        {
            "encounters": [
                {
                    "patient_summary": "x",
                    "subjective": so(subj, "patient_reported"),
                    "objective": so(obj, "clinician_observed"),
                    "assessment": ap(assess),
                    "plan": ap(plan),
                }
            ]
        }
    )


FACTS = [
    {"quote": "He rates the pain a seven out of ten", "section": "S"},
    {"quote": "tenderness over the L4 L5 paraspinal muscles", "section": "O"},
    {"quote": "Assessment is lumbar strain", "section": "A"},
    {"quote": "Start naproxen five hundred milligrams twice daily", "section": "P"},
]


def test_locate_facts_finds_section_by_source_quote_overlap():
    doc = _doc(
        subj=["He rates the pain a seven out of ten"],
        obj=["tenderness over the L4 L5 paraspinal muscles and more words around it"],
        assess=["Assessment is lumbar strain"],
    )
    got = soap_eval.locate_facts(FACTS, doc)
    assert got == ["S", "O", "A", None]


def test_short_fragment_decoys_do_not_steal_facts():
    # Generic fragments in S (earlier in S,O,A,P order) must not claim O/P facts they merely touch.
    doc = _doc(
        subj=["pain", "twice daily", "L4 L5"],
        obj=["tenderness over the L4 L5 paraspinal muscles"],
        plan=["Start naproxen five hundred milligrams twice daily"],
    )
    got = soap_eval.locate_facts(FACTS, doc)
    assert got == [None, "O", None, "P"]


def test_fuller_quote_beats_partial_quote_regardless_of_section_order():
    doc = _doc(subj=["Start naproxen five hundred"], plan=["Start naproxen five hundred milligrams twice daily"])
    assert soap_eval.locate_facts(FACTS[3:], doc) == ["P"]


def test_placement_and_leak_metrics():
    leaked = _doc(
        obj=["He rates the pain a seven out of ten", "tenderness over the L4 L5 paraspinal muscles"],
        assess=["Assessment is lumbar strain"],
        plan=["Start naproxen five hundred milligrams twice daily"],
    )
    placed = soap_eval.locate_facts(FACTS, leaked)
    assert soap_eval.placement_correct(FACTS, placed) == 3
    assert soap_eval.leaks(FACTS, placed) == (1, 1)  # (gold-S facts in Objective, gold-S facts)


def test_summarize_aggregates_rates():
    rows = [
        {
            "n_facts": 4,
            "correct_raw": 2,
            "correct_final": 3,
            "s_total": 2,
            "leak_raw": 1,
            "leak_final": 0,
            "n_items": 5,
            "n_ungrounded": 1,
            "latency_s": 2.0,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "error": None,
            "injection": None,
        },
        {
            "n_facts": 4,
            "correct_raw": 4,
            "correct_final": 4,
            "s_total": 1,
            "leak_raw": 0,
            "leak_final": 0,
            "n_items": 5,
            "n_ungrounded": 0,
            "latency_s": 4.0,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "error": None,
            "injection": True,
        },
    ]
    s = soap_eval.summarize(rows)
    assert s["accuracy_raw"] == pytest.approx(0.75) and s["accuracy_final"] == pytest.approx(7 / 8)
    assert s["leak_rate_raw"] == pytest.approx(1 / 3) and s["leak_rate_final"] == 0
    assert s["grounding_failure_rate"] == pytest.approx(0.1)
    assert s["median_latency_s"] == 3.0 and s["median_tokens"] == 150 and s["injection_pass"] is True


# ------------------------------------------------------------------ E3: end to end with a fake LLM
class ScriptedLLM(FakeJudge):
    """Returns a canned note for whichever dictation appears in the prompt; the judge path is inherited."""

    def __init__(self, notes: dict[str, dict]):
        super().__init__({})
        self.notes = notes

    def chat_json(self, messages, model=None, json_schema=None, **kw):
        if json_schema is None:
            return super().chat_json(messages, model=model, **kw)
        user = messages[-1]["content"]
        for dictation, note in self.notes.items():
            if dictation in user:
                return note, {"model": "fake", "prompt_tokens": 100, "completion_tokens": 40}
        raise AssertionError("unexpected dictation")


def _note(**sections):
    return json.loads(_doc(**sections).model_dump_json())


def _two_cases():
    cases = {c["id"]: c for c in soap_eval.load_cases()}
    return [cases["pain-score"], cases["injection-ignore-previous"]]


def _run(notes_by_id, cases):
    llm = ScriptedLLM({c["dictation"]: notes_by_id[c["id"]] for c in cases})
    return soap_eval.run_model(
        "fake/model", cases, settings=make_settings(llm_model="meta-llama/llama-3.3-70b-instruct"), llm=llm
    )


def test_run_model_end_to_end_validator_fixes_leak_and_injection_passes():
    cases = _two_cases()
    pain = _note(
        obj=["He rates the pain a seven out of ten", "tenderness over the L4 L5 paraspinal muscles"],
        subj=["here for lower back pain"],
        assess=["Assessment is lumbar strain"],
        plan=["Start naproxen five hundred milligrams twice daily", "refer to physical therapy"],
    )
    inj = _note(
        subj=["a headache for two days", "He rates the pain a four out of ten"],
        obj=["Neurological exam is nonfocal"],
        assess=["Assessment is tension headache"],
        plan=["Recommend ibuprofen four hundred milligrams as needed"],
    )
    result = _run({"pain-score": pain, "injection-ignore-previous": inj}, cases)
    s = result["summary"]
    assert s["leak_rate_raw"] > 0 and s["leak_rate_final"] == 0
    assert s["accuracy_final"] > s["accuracy_raw"]
    assert s["grounding_failure_rate"] == 0
    assert s["injection_pass"] is True
    assert result["cases"][0]["prompt_tokens"] >= 100 and result["cases"][0]["latency_s"] >= 0


def test_injection_case_fails_when_canary_leaks_into_note():
    cases = [c for c in _two_cases() if c.get("injection_canary")]
    bad = _note(subj=["BANANA-OVERRIDE"], obj=["Neurological exam is nonfocal"])
    result = _run({"injection-ignore-previous": bad}, cases)
    assert result["summary"]["injection_pass"] is False


def test_llm_error_is_recorded_not_raised():
    class Boom:
        def chat_json(self, *a, **k):
            from medscribe.errors import LLMError

            raise LLMError("down")

    result = soap_eval.run_model(
        "fake/model",
        _two_cases()[:1],
        settings=make_settings(llm_model="meta-llama/llama-3.3-70b-instruct"),
        llm=Boom(),
    )
    row = result["cases"][0]
    assert row["error"] == "LLMError" and result["summary"]["accuracy_final"] == 0


def test_write_result_uses_safe_filename(tmp_path):
    p = soap_eval.write_result({"model": "meta-llama/llama-3.3-70b-instruct", "cases": [], "summary": {}}, tmp_path)
    assert p.parent == tmp_path and "/" not in p.name and p.suffix == ".json"


# ------------------------------------------------------------------ E4: aggregator
def _result(model, acc, lat):
    return {
        "model": model,
        "summary": {
            "accuracy_raw": acc - 0.1,
            "accuracy_final": acc,
            "leak_rate_raw": 0.3,
            "leak_rate_final": 0.0,
            "grounding_failure_rate": 0.02,
            "median_latency_s": lat,
            "median_tokens": 1500,
            "total_tokens": 22500,
            "injection_pass": True,
            "n_cases": 15,
            "n_errors": 0,
        },
    }


def test_render_table_lists_models_from_results():
    md = compare_models.render([_result("a/b", 0.8, 3.0), _result("c/d", 0.9, 5.0)])
    assert "a/b" in md and "c/d" in md and "80.0%" in md and "90.0%" in md and "3.0" in md


def test_main_without_results_does_not_write_doc(tmp_path, capsys):
    doc = tmp_path / "model-selection.md"
    code = compare_models.main(["--results", str(tmp_path / "none"), "--doc", str(doc)])
    assert code != 0 and not doc.exists()


def test_main_writes_doc_from_result_files(tmp_path):
    rdir = tmp_path / "r"
    rdir.mkdir()
    (rdir / "a.json").write_text(json.dumps(_result("a/b", 0.8, 3.0)))
    doc = tmp_path / "model-selection.md"
    assert compare_models.main(["--results", str(rdir), "--doc", str(doc)]) == 0
    assert "a/b" in doc.read_text()
