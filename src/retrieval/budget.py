"""Per-question evidence budget.

budget(q) = min(base + per_entity × (n − 1), cap) words, n = max(1, number of entities in the
shared question analysis). The question text is the only source (no gold, aliases or question
id). The same budget applies to every system and every T-condition: S1/S2 fill up to it, S3 uses
it as an upper cap only.

Closed registry classes: candidate count replaces entity count only for configured closed
classes. Otherwise n is the analysed named-entity count after registry/series expansion, excluding
reference entities, with a minimum of one. An absent `closed_classes` key preserves's
old all-category candidate behaviour; an explicit empty list closes no class.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Protocol, Sequence

from src.config import load_config
from src.retrieval.entities import EntitySettings, KnownName, default_entity_context, question_entities


BudgetNSource = Literal["closed_class_candidates", "question_entities"]


class AnalysedQuestion(Protocol):
    """QuestionAnalysis surface needed by the shared budget decision."""

    category: str | None
    candidates: Sequence[str]
    evidence_names: Sequence[str]
    named_entities: Sequence[str]


@dataclass(frozen=True)
class AnalysedBudget:
    words: int
    n: int
    n_source: BudgetNSource


def _words_for_n(settings: Mapping[str, Any], n: int) -> int:
    base, per_entity, cap = int(settings["base"]), int(settings["per_entity"]), int(settings["cap"])
    return min(base + per_entity * (max(1, n) - 1), cap)


def budget_for_analysis(
    analysis: AnalysedQuestion, settings: Mapping[str, Any] | None = None,
) -> AnalysedBudget:
    """Return the one shared budget decision used by runners and preflights.

    With `closed_classes` absent, every category keeps the previous candidate-based rule. With
    the key present, only the analysed category named in that list uses registry candidates.
    Outside that path, `named_entities` is the analysed entity list after registry/numbered-series
    expansion with configured/comparison reference entities already removed.
    """
    if settings is None:
        settings = load_config()["retrieval"]["budget"]
    configured = settings.get("closed_classes")
    closed = None if configured is None else {str(value) for value in configured}
    use_candidates = bool(analysis.category and analysis.candidates) and (
        closed is None or analysis.category in closed
    )
    if use_candidates:
        # The absent-key path deliberately preserves's candidate+comparison-reference n.
        count = len(analysis.evidence_names) if closed is None else len(analysis.candidates)
        source: BudgetNSource = "closed_class_candidates"
    else:
        keys = getattr(analysis, "named_entity_keys", None)
        count = len(keys) if keys else len(analysis.named_entities)  # aliases count once
        source = "question_entities"
    n = max(1, count)
    return AnalysedBudget(_words_for_n(settings, n), n, source)


def evidence_budget(
    question_text: str, settings: Mapping[str, Any] | None = None, n_candidates: int | None = None,
    *, entity_settings: EntitySettings | None = None, is_known: KnownName | None = None,
) -> int:
    """Word budget for one question. `settings` = `retrieval.budget` from config.yaml
    (`base`, `per_entity`, `cap`); loaded from config.yaml when omitted. `n_candidates` (> 0) =
    registry candidates of a category question, used instead of the entity count.
    `entity_settings` / `is_known` go to the shared extractor (default config.yaml)."""
    if settings is None:
        settings = load_config()["retrieval"]["budget"]
    if n_candidates is not None and n_candidates < 0:
        raise ValueError("n_candidates must be >= 0")
    if not n_candidates and entity_settings is None and is_known is None:
        entity_settings, is_known = default_entity_context()
    count = n_candidates if n_candidates else len(question_entities(question_text, entity_settings, is_known))
    n = max(1, count)
    return _words_for_n(settings, n)
