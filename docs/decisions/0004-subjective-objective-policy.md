# 0004. Subjective/Objective decision policy

Status: accepted

## Context
LLMs often put patient-reported information ("pain 7 out of 10", "BP at home was 150/90") into Objective. Defining
sections by topic does not work; they must be defined by information source: S is what the patient reports, O is
what the clinician observed or measured. A single signal (the generator's own label, a rule, or a judge) is
wrong often enough that none should be trusted alone, and each decision must be auditable.

## Decision
Each Objective item is checked with three signals: the generator's `basis` label, deterministic regex rules
(`report_verb`, `patient_rated_scale`, `history_cue`, `home_measurement`), and an independent LLM judge (a separate,
short classification prompt, optional). Rules in `HIGH_PRECISION_RULES` are `patient_rated_scale` and
`home_measurement`.

The judge gets each item's statement, its source quote and **+/-2 sentences of transcript around the quote**
(located with the same token-window alignment as the grounding check, inside the neutralized `<quotes>` block).
Its prompt names two cases explicitly: a *finding elicited during the exam* (the clinician directs a maneuver and
the patient reports pain or no pain) is `clinician_observed`; the patient's *answer to a clinician question*
("do you notice any X?" - "no") is `patient_reported`.

When the judge ran (first match wins):

| Condition | Action |
|---|---|
| a high-precision rule fires | moved to Subjective |
| judge says patient_reported and (generator `basis` is patient_reported or a rule fires) | moved to Subjective |
| judge says patient_reported, nothing else agrees | kept, flagged for review |
| judge says clinician_observed, but generator `basis` or a rule says patient | kept, flagged for review |
| judge returned no verdict for the item and a rule fires | kept, flagged for review (`judge_reason` = "no verdict returned for this item") |
| judge returned no verdict, generator `basis` is patient_reported | moved to Subjective (the generator's own label) |
| nothing says patient | kept |

When the judge did not run (disabled, or the call failed): generator `basis` patient_reported, or any rule
firing, moves the item to Subjective (conservative fallback); otherwise it is kept.

**Why the judge alone does not move (D9).** On the real sample, a doctor-patient consultation about lateral
elbow pain, the earlier policy ("judge says patient_reported -> move") made the note worse: the judge saw only a
short quote, heard the patient saying "it hurts" and moved 5 of the 6 correctly placed exam findings (palpation
tenderness, pain on resisted wrist extension/flexion, negative pronation/supination) to Subjective, while keeping
"no redness, swelling or deformity", which was the patient's answer to a question. The judge now sees context, and
it must agree with a second signal before an item moves; its lone disagreement is surfaced for review instead.

The judge failing never fails the request: the rules-only policy applies and the report records `judge_error`
(exception type only). A judge turned off on purpose is reported as `judge_skipped_reason`
(`disabled_by_config` or `disabled_by_request`). Every decision, with the signals behind it, goes to
`validation_report.json`.

A separate grounding check compares each item's `source_quote` with the transcript (token-window fuzzy match, score
0-100). Quotes longer than 6 tokens need 85; shorter ones need 92; quotes under 3 tokens must match exactly.
Items below the bar are listed as possibly hallucinated; they are reported, not removed.

## Consequences
- Disagreement is made visible rather than resolved silently. With the judge on, no single signal except a
  high-precision rule moves an item; without it, the conservative fallback prefers moving an item to Subjective
  over leaving possibly patient-reported content in Objective.
- The validator only moves items out of Objective. A patient answer the generator put in Objective is moved only
  when two signals agree; the generator prompt itself (D10) is the main defence: it infers the speaker from
  question/answer structure and charts review-of-systems negatives as Subjective pertinent negatives.
- The rules are English regexes: they miss paraphrases and can fire on clinician wording ("patient states" in an
  exam line), which is why a low-precision hit alone is only flagged when the judge disagrees.
- The 92 bar for short quotes is tight: a faithful short quote with one ASR-differing token can be flagged
  (a false positive). The cost is review effort, the benefit is that invented short quotes do not pass.
- Placement accuracy of the whole mechanism is measured by `make eval-soap` (E3), which includes two conversation
  cases built from the sample's situation (D9/D10); no results are claimed yet.

## Observed behaviour on the sample dictation (large-v3-turbo, Llama 3.3 70B, prompt version 4)
- The judge is not stable on borderline items. Patient answers to "do you notice X?" about a visible exam finding
  stayed in Objective in one run (0 moved, 2 flagged) and moved to Subjective in another (2 moved, 7 flagged). Every
  move and flag is listed in `validation_report.json`; a clinician decides.
- Prompt versions 1 to 4 changed completeness, not the policy: version 2 dropped most history items, version 3
  restored them but merged separate answers (alcohol), version 4 asks for one item per fact.
