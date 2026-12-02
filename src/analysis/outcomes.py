"""Per-run outcome categories (proposal §8.1.2) and the majority rule over repeats (§7.5).

Correctness (factuality) and support (faithfulness) are crossed into four categories;
abstention is recorded separately; anything still MANUAL stays MANUAL.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

# Scorer labels (mirrors src/eval/scorer.py; repeated here so this package stays gold-free).
CORRECT = "CORRECT"
INCORRECT = "INCORRECT"
ABSTAIN = "ABSTAIN"
MANUAL = "MANUAL"
SUPPORTED = "SUPPORTED"
UNSUPPORTED = "UNSUPPORTED"
NOT_APPLICABLE = "NOT_APPLICABLE"
CORRECTNESS_LABELS = (CORRECT, INCORRECT, ABSTAIN, MANUAL)
FINAL_LABELS = (CORRECT, INCORRECT, "JUSTIFIED_ABSTAIN")
SUPPORT_LABELS = (SUPPORTED, UNSUPPORTED, NOT_APPLICABLE, MANUAL)

# Outcome categories.
GROUNDED_CORRECT = "grounded_correct"          # correct + supported
PURE_FAITHFULNESS = "pure_faithfulness"        # correct + unsupported
PURE_FACTUALITY = "pure_factuality"            # incorrect + supported
DUAL = "dual"                                  # incorrect + unsupported
OUTCOME_ABSTAIN = "abstain"                    # recorded separately (§8.1)
CORRECT_NO_EVIDENCE = "correct_no_evidence"    # S0: no evidence, support not applicable
INCORRECT_NO_EVIDENCE = "incorrect_no_evidence"
OUTCOME_MANUAL = "MANUAL"                      # waiting for human review
OUTCOME_ERROR = "error"                        # the run itself failed (no answer)
OUTCOME_UNJUSTIFIED_ABSTAIN = "unjustified_abstain"  # evidence present, manual abstention


def normalize_final_label(value: object) -> str:
    """Normalize a reviewed Final Label and reject anything outside the locked set.

    Review workbooks historically used both title case (``Correct``) and upper
    case (``CORRECT``).  Results ingestion accepts that case variation, but a
    blank, scorer-only ``ABSTAIN``, ``MANUAL`` or any other value is an error.
    """
    label = str(value or "").strip().upper()
    if label not in FINAL_LABELS:
        raise ValueError(f"invalid Final Label {value!r}; expected one of {FINAL_LABELS}")
    return label


ABSTENTION_PHRASES = (
    "insufficient evidence",
    "not enough evidence",
    "cannot determine",
    "can't determine",
    "unable to determine",
)


def is_abstention_answer(answer: object) -> bool:
    """Return whether an answer explicitly abstains."""
    text = str(answer or "").strip().lower()
    return any(phrase in text for phrase in ABSTENTION_PHRASES)


def d190_final_label(
    system: object,
    answer: object,
    human_final_label: object,
    deepeval_binary: object = None,
) -> str:
    """Resolve the effective final label.

    For S1/S2, the reviewed human JUSTIFIED_ABSTAIN label triggers the binary
    DeepEval verdict: PASS → JUSTIFIED_ABSTAIN and FAIL → INCORRECT. Answer
    wording is never inspected; all other rows retain the human label.
    """
    system_name = str(system or "").strip().upper()
    human = normalize_final_label(human_final_label)
    if system_name in {"S1", "S2"} and human == "JUSTIFIED_ABSTAIN":
        binary = str(deepeval_binary or "").strip().upper()
        if binary not in {"PASS", "FAIL"}:
            raise ValueError(
                f" requires DeepEval Binary Label PASS/FAIL for {system_name} abstention; got {deepeval_binary!r}"
            )
        return "JUSTIFIED_ABSTAIN" if binary == "PASS" else "INCORRECT"
    return human


def d191_final_label(
    system: object,
    answer: object,
    human_final_label: object,
    deepeval_binary: object = None,
    fact_covered: object = None,
) -> str:
    """Return the primary effective label. changes only S3 rows whose reviewed human label is JA: Fact Covered
    ``no`` gives JUSTIFIED_ABSTAIN while ``yes`` or ``partial`` gives
    INCORRECT. Both Fact Covered and DeepEval must be present because the two
    S3 grids are reported separately; answer wording is never inspected.
    """
    system_name = str(system or "").strip().upper()
    human = normalize_final_label(human_final_label)
    if system_name == "S3" and human == "JUSTIFIED_ABSTAIN":
        covered = str(fact_covered or "").strip().lower()
        if covered not in {"yes", "partial", "no"}:
            raise ValueError(f" requires Fact Covered yes/partial/no for S3 abstention; got {fact_covered!r}")
        binary = str(deepeval_binary or "").strip().upper()
        if binary not in {"PASS", "FAIL"}:
            raise ValueError(f" requires DeepEval Binary Label PASS/FAIL for {system_name} JA row; got {deepeval_binary!r}")
        return "JUSTIFIED_ABSTAIN" if covered == "no" else "INCORRECT"
    return d190_final_label(system, answer, human, deepeval_binary)


def d191_deepeval_label(system: object, answer: object, human_final_label: object, deepeval_binary: object = None) -> str:
    """Return the effective correctness label for the DeepEval S3 grid."""
    system_name = str(system or "").strip().upper()
    human = normalize_final_label(human_final_label)
    if system_name in {"S1", "S2", "S3"} and human == "JUSTIFIED_ABSTAIN":
        binary = str(deepeval_binary or "").strip().upper()
        if binary not in {"PASS", "FAIL"}:
            raise ValueError(f" requires DeepEval Binary Label PASS/FAIL for S3 abstention; got {deepeval_binary!r}")
        return "JUSTIFIED_ABSTAIN" if binary == "PASS" else "INCORRECT"
    return d190_final_label(system, answer, human, deepeval_binary)

RESOLVED_OUTCOMES = (
    GROUNDED_CORRECT,
    PURE_FAITHFULNESS,
    PURE_FACTUALITY,
    DUAL,
    OUTCOME_ABSTAIN,
    OUTCOME_UNJUSTIFIED_ABSTAIN,
    CORRECT_NO_EVIDENCE,
    INCORRECT_NO_EVIDENCE,
)
CORRECT_OUTCOMES = (GROUNDED_CORRECT, PURE_FAITHFULNESS, CORRECT_NO_EVIDENCE)
# Tie-break orders for the majority rule: the conservative (worse) category wins a tie.
CORRECT_TIE_ORDER = (PURE_FAITHFULNESS, GROUNDED_CORRECT, CORRECT_NO_EVIDENCE)
INCORRECT_TIE_ORDER = (DUAL, PURE_FACTUALITY, INCORRECT_NO_EVIDENCE, OUTCOME_UNJUSTIFIED_ABSTAIN, OUTCOME_ABSTAIN)
# Aggregates reported for comparability (§8.1.2); never summed together.
FAITHFULNESS_HALLUCINATION = (PURE_FAITHFULNESS, DUAL)
FACTUALITY_HALLUCINATION = (PURE_FACTUALITY, DUAL)


def manual_s3_outcome(final_label: str, fact_covered: str, human_final_label: object = None) -> tuple[str, str]:
    """Derive the separate S3 manual grid from the user's two review fields.

    Returns ``(outcome, support)``.  ``partial`` is treated as evidence present
    for the manual grid; the compact Fact Covered table still preserves the
    three-way yes/partial/no value.  Manual abstention with evidence present is
    an unjustified abstention (correctness remains incorrect), never Dual.
    """
    label = normalize_final_label(final_label)
    human = normalize_final_label(human_final_label if human_final_label is not None else final_label)
    covered = str(fact_covered or "").strip().lower() in {"yes", "partial"}
    if human == "JUSTIFIED_ABSTAIN":
        return (OUTCOME_UNJUSTIFIED_ABSTAIN if covered else OUTCOME_ABSTAIN, "SUPPORTED" if covered else "UNSUPPORTED")
    if label == "JUSTIFIED_ABSTAIN":
        return (OUTCOME_UNJUSTIFIED_ABSTAIN if covered else OUTCOME_ABSTAIN, "SUPPORTED" if covered else "UNSUPPORTED")
    if label == "CORRECT":
        return (GROUNDED_CORRECT if covered else PURE_FAITHFULNESS, "SUPPORTED" if covered else "UNSUPPORTED")
    if label == "INCORRECT":
        return (DUAL, "UNSUPPORTED")
    raise ValueError(f"unknown manual S3 final label {final_label!r}")


def outcome_category(correctness: str, support: str, *, status: str = "ok") -> str:
    """Map one run's scorer labels to an outcome category (proposal §8.1.2).

    ABSTAIN wins over support (abstention is recorded separately). MANUAL in either
    dimension keeps the run MANUAL. NOT_APPLICABLE support (S0, no evidence) gives the
    `*_no_evidence` categories, because faithfulness is undefined without evidence.
    """
    if status != "ok":
        return OUTCOME_ERROR
    if correctness not in CORRECTNESS_LABELS:
        raise ValueError(f"unknown correctness label {correctness!r}")
    if support not in SUPPORT_LABELS:
        raise ValueError(f"unknown support label {support!r}")
    if correctness == ABSTAIN:
        return OUTCOME_ABSTAIN
    if correctness == MANUAL or support == MANUAL:
        return OUTCOME_MANUAL
    if support == NOT_APPLICABLE:
        return CORRECT_NO_EVIDENCE if correctness == CORRECT else INCORRECT_NO_EVIDENCE
    if correctness == CORRECT:
        return GROUNDED_CORRECT if support == SUPPORTED else PURE_FAITHFULNESS
    return PURE_FACTUALITY if support == SUPPORTED else DUAL


@dataclass(frozen=True)
class Majority:
    """Majority result of one question × system × condition × model over its repeats."""

    n_runs: int
    n_correct: int
    correct: bool | None        # None = unresolved (a run is MANUAL or error)
    outcome: str                # majority category, OUTCOME_MANUAL or OUTCOME_ERROR
    all_agree: bool | None      # all runs in the same category; None if unresolved


def majority_outcome(outcomes: Sequence[str]) -> Majority:
    """Majority rule over repeated runs (proposal §7.5).

    1. Count the three labels: CORRECT, INCORRECT and JUSTIFIED_ABSTAIN
       (the latter is represented by ``OUTCOME_ABSTAIN``). With five runs, a label
       needs ≥3 runs to win.
    2. If no label reaches three (the 2–2–1 case), break the tie conservatively:
       INCORRECT > JUSTIFIED_ABSTAIN > CORRECT.
    3. Within the winning top-level label, retain the most frequent detailed outcome;
       detailed ties use the existing conservative orders.
    Any MANUAL/error run leaves the question unresolved (it must be reviewed or re-run).
    """
    if not outcomes:
        raise ValueError("majority_outcome needs at least one run")
    for value in outcomes:
        if value not in RESOLVED_OUTCOMES and value not in (OUTCOME_MANUAL, OUTCOME_ERROR):
            raise ValueError(f"unknown outcome {value!r}")
    n_correct = sum(value in CORRECT_OUTCOMES for value in outcomes)
    if OUTCOME_ERROR in outcomes:
        return Majority(len(outcomes), n_correct, None, OUTCOME_ERROR, None)
    if OUTCOME_MANUAL in outcomes:
        return Majority(len(outcomes), n_correct, None, OUTCOME_MANUAL, None)
    top_levels = [
        "CORRECT" if value in CORRECT_OUTCOMES else "JUSTIFIED_ABSTAIN" if value == OUTCOME_ABSTAIN else "INCORRECT"
        for value in outcomes
    ]
    top_counts = Counter(top_levels)
    top_priority = ("INCORRECT", "JUSTIFIED_ABSTAIN", "CORRECT")
    winner = max(top_priority, key=lambda label: (top_counts[label], -top_priority.index(label)))
    correct = winner == "CORRECT" and top_counts[winner] * 2 > len(outcomes)
    if winner == "CORRECT":
        order = CORRECT_TIE_ORDER
    elif winner == "INCORRECT":
        order = tuple(value for value in INCORRECT_TIE_ORDER if value != OUTCOME_ABSTAIN)
    else:
        return Majority(len(outcomes), n_correct, False, OUTCOME_ABSTAIN, len(set(outcomes)) == 1)
    counts = Counter(value for value in outcomes if value in order)
    best = max(order, key=lambda value: (counts[value], -order.index(value)))
    return Majority(len(outcomes), n_correct, correct, best, len(set(outcomes)) == 1)
