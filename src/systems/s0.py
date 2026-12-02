from __future__ import annotations


# Prompt text version, written to every output row. v0 = the first wording ("return only a short
# correction"); v1 = (A): a false-premise answer starts with "False premise:";
# v4 = explicitly explains the locked false-premise definition.
PROMPT_VERSION = "v1"

MINIMAL_ANSWER_RULE = (
    "Return only what the question asks for: a short name, number, list, or Yes/No. "
    "Do not add an explanation. If the question contains a false premise, start the answer "
    'with "False premise:" followed by a short correction.'
)


# (prompt v3): the v2 text plus a terminology note shared by every system (S0-S3), and for the
# grounded systems one sentence saying the evidence follows these conventions.
TERMS_NOTE = (
    'Terms: "confirmed", "official", "recognized" and "known" follow the authority for that kind of fact. '
    "Planet and dwarf-planet status, the official names and designations of moons and dwarf planets, and the "
    "official constellations follow the IAU (International Astronomical Union). Exoplanet counts, near-Earth "
    "object counts and hazard classifications follow NASA. Where no such authority had ruled at the time, the "
    'value that was historically established at that time counts. "As of" a date means what was confirmed or '
    "known by that date. "
)
# date conventions of the question (all systems, after TERMS_NOTE; same rules as src/temporal/target_date.py)
DATES_NOTE = (
    "Dates in a question: 'as of', 'by', 'until' or 'in' a day, month or year means up to its last day "
    "(as of 2015 = up to 31 December 2015); 'before' a period means up to the day before it starts; "
    "'after' a period starts on the day after it ends; 'since' a period starts on its first day; "
    "'in' or 'during' a decade or century means within it (the 17th century = 1601-1700). "
)
EVIDENCE_CONVENTION = "The evidence below was compiled following these conventions. "
FALSE_PREMISE_NOTE = (
    "False premise means the question presupposes an entity, attribute or event that does not exist, "
    "or asserts a claim that is false regardless of the attribute values of any real candidate. "
    "Reject that premise instead of supplying a value. An empty result among real candidates is not by "
    "itself a false premise, and a Yes/No question asking whether a claim is true is not by itself a "
    "false premise."
)


def _prompt_version(value: str) -> str:
    if value not in ("v1", "v2", "v3", "v4"):
        raise ValueError(f"unknown prompt version {value!r}; expected 'v1', 'v2', 'v3' or 'v4'")
    return value


def build_s0_prompt(question: str, prompt_version: str = PROMPT_VERSION) -> str:
    """Vanilla closed-book prompt: no evidence or retrieval context."""
    version = _prompt_version(prompt_version)
    prefix = "You answer questions about astronomy. " if version in ("v2", "v3", "v4") else ""
    if version in ("v3", "v4"):
        prefix += TERMS_NOTE + DATES_NOTE
    if version == "v4":
        prefix += FALSE_PREMISE_NOTE + " "
    return f"{prefix}{MINIMAL_ANSWER_RULE}\n\nQuestion: {question}\nAnswer:"


def build_grounded_prompt(question: str, evidence: str, prompt_version: str = PROMPT_VERSION) -> str:
    """Shared prompt for the grounded systems; absent/default version preserves v1 exactly."""
    version = _prompt_version(prompt_version)
    if version == "v1":
        instruction = (
            "Use only the evidence below. If it is insufficient, answer exactly "
            '"insufficient evidence". '
        )
    else:
        instruction = (
            "You answer questions about astronomy. Use only the evidence below and do not use outside knowledge. "
            "You may reason over the evidence: compare values, combine statements and read dates. A dated statement "
            "holds from its date until a later statement about the same thing replaces it; an undated statement does "
            'not change over time. Answer "insufficient evidence" only if the evidence does not allow an answer even '
            "with reasoning. "
        )
    if version in ("v3", "v4"):
        instruction = instruction.replace("You answer questions about astronomy. ",
                                          "You answer questions about astronomy. " + TERMS_NOTE + DATES_NOTE
                                          + EVIDENCE_CONVENTION, 1)
    if version == "v4":
        instruction += FALSE_PREMISE_NOTE + " "
    return (f"{instruction}{MINIMAL_ANSWER_RULE}\n\nEvidence:\n{evidence}\n\n"
            f"Question: {question}\nAnswer:")
