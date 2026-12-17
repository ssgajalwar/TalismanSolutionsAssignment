from medscribe.prompts import PROMPT_VERSION, SOAP_SYSTEM_PROMPT


def test_prompt_requires_history_completeness():
    p = SOAP_SYSTEM_PROMPT.lower()
    terms = (
        "surgical",
        "allergies",
        "immunization",
        "family history",
        "review-of-systems",
        "never collapse",
        "never merge answers",
    )
    for term in terms:
        assert term in p


def test_prompt_version_bumped_for_completeness_rules():
    assert PROMPT_VERSION == "4"
