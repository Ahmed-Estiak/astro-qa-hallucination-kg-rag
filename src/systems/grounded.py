"""Shared evidence formatter and prompt for the grounded systems S1/S2/S3 (proposal §6.7).

One formatter for every grounded system: the evidence sent to the model is exactly
`src.evidence.evidence_text(items)` — RAG items are the chunk-store `text` (with the
`title > section:` prefix), KG items are `Fact.line`. Both kinds are joined the same way, so
RAG chunks and KG fact lines have an identical layout (no tags on one side only). Items are not
numbered and carry no extra id text: numbers or ids added to the prompt would not be in the
re-read evidence (sha256 check) and could be matched as answer values by the scorer.

The prompt is `build_grounded_prompt` from `src.systems.s0` (one template for S1/S2/S3).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.evidence import evidence_record, evidence_text
from src.systems.s0 import build_grounded_prompt

GROUNDED_SYSTEMS = ("s1", "s2", "s3")
# S2/S3 run under T0/T1/T2 (§6.8.4). S1: `none` (budget_fill, proposal §5.2) or, with
# `retrieval.selection: top_k`, also T0/T1/T2 with date rules only (`none` = T0).
SYSTEM_TCONDS = {"s1": ("none", "T0", "T1", "T2"), "s2": ("T0", "T1", "T2"), "s3": ("T0", "T1", "T2")}

_WORD = re.compile(r"\w", re.UNICODE)


@dataclass(frozen=True)
class EvidenceItem:
    """One evidence unit: a chunk (`text` = chunk-store text) or a KG fact (`text` = fact line).
    `n_words` is what counts against the budget."""

    id: str
    text: str
    n_words: int


@dataclass(frozen=True)
class Selection:
    """Evidence chosen for one question by one system under one T-condition."""

    items: list[EvidenceItem]
    budget_words: int
    audit: dict[str, Any] = field(default_factory=dict)

    @property
    def budget_used(self) -> int:
        return sum(item.n_words for item in self.items)


def line_words(text: str) -> int:
    """Words of a KG fact line: whitespace tokens with at least one letter or digit (the `|`
    separators are not words). RAG chunks use the chunk store's `n_words` instead."""
    return sum(1 for token in text.split() if _WORD.search(token))


def take_within_budget(items: Sequence[EvidenceItem], budget_words: int) -> list[EvidenceItem]:
    """Whole items in order until the next one would exceed the budget (stop rule)."""
    taken: list[EvidenceItem] = []
    used = 0
    for item in items:
        if used + item.n_words > budget_words:
            break
        used += item.n_words
        taken.append(item)
    return taken


def format_evidence(items: Sequence[EvidenceItem]) -> str:
    """The evidence text sent to the model."""
    return evidence_text(items)


def build_prompt(question: str, items: Sequence[EvidenceItem], prompt_version: str = "v1") -> str:
    """The one grounded prompt: evidence-only, abstain allowed, minimal answer."""
    return build_grounded_prompt(question, format_evidence(items), prompt_version)


def record_of(items: Sequence[EvidenceItem]) -> dict[str, Any]:
    """`{"ids", "sha256"}` of the evidence sent; never the text."""
    return evidence_record(items)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
