"""Unweighted Reciprocal Rank Fusion (proposal §6.3, k = 60)."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence


@dataclass(frozen=True)
class FusedItem:
    """One fused result: RRF score and the 1-based rank in each component list (None = absent)."""

    chunk_id: str
    score: float
    component_ranks: dict[str, int | None]


def rrf_fuse(ranked_lists: Mapping[str, Sequence[str]], k: int = 60) -> list[FusedItem]:
    """Fuse ranked id lists with score(d) = sum over lists of 1 / (k + rank_d), rank 1-based.

    Unweighted. Scores are summed as exact fractions so that equal rank patterns give
    exactly equal scores; ties are broken by chunk_id ascending, so the order is deterministic.
    An id repeated inside one list counts only at its first (best) rank.
    """
    if k < 0:
        raise ValueError("RRF k must be >= 0")
    names = sorted(ranked_lists)
    ranks: dict[str, dict[str, int | None]] = {}
    for name in names:
        for position, chunk_id in enumerate(ranked_lists[name], start=1):
            entry = ranks.setdefault(chunk_id, {n: None for n in names})
            if entry[name] is None:
                entry[name] = position
    exact: dict[str, Fraction] = {
        chunk_id: sum((Fraction(1, k + r) for r in entry.values() if r is not None), Fraction(0))
        for chunk_id, entry in ranks.items()
    }
    order = sorted(exact, key=lambda chunk_id: (-exact[chunk_id], chunk_id))
    return [FusedItem(chunk_id, float(exact[chunk_id]), dict(ranks[chunk_id])) for chunk_id in order]
