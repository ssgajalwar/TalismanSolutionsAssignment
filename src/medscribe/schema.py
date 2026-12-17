"""Part B: typed output contract for the SOAP note.

Every statement carries the transcript text it came from (`source_quote`). This lets us:
  1. verify the LLM did not invent findings (grounding check), and
  2. audit Subjective vs Objective placement (the bonus logic check).
Subjective/Objective items also carry the model's own `basis` label, which is a cheap first signal
for the validator.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Basis = Literal["patient_reported", "clinician_observed"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SOAPItem(_Strict):
    text: str = Field(description="Concise clinical statement written in charting style.")
    source_quote: str = Field(
        description="Exact, contiguous words copied from the transcript that support this statement."
    )


class SOItem(SOAPItem):
    basis: Basis = Field(
        description="patient_reported = what the patient says/feels/reports (including history and home measurements); "
        "clinician_observed = what the clinician examined, measured, or tested at this encounter."
    )


class Encounter(_Strict):
    patient_summary: str = Field(description="One-line identifier, e.g. '45yo male, right knee pain'.")
    subjective: list[SOItem]
    objective: list[SOItem]
    assessment: list[SOAPItem]
    plan: list[SOAPItem]


class SOAPDocument(_Strict):
    encounters: list[Encounter] = Field(description="One entry per distinct patient encounter in the dictation.")


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema adapted for OpenAI/OpenRouter `strict` structured outputs
    (every property required, no additional properties, no unsupported keywords)."""
    schema = model.model_json_schema()

    def fix(node: Any) -> Any:
        if isinstance(node, dict):
            node.pop("title", None)
            node.pop("default", None)
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"].keys())
                node["additionalProperties"] = False
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
        return node

    fixed: dict[str, Any] = fix(schema)
    return fixed
