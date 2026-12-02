"""T0/T1/T2 re-ranking of a retrieved candidate pool (proposal §6.8.4).

The caller (S2) retrieves a broader pool with `src.retrieval`, sets per chunk whether the
target entity and the predicate appear (rule-based, no LLM call, §6.8.3) and passes the chunk
metadata from the chunk store: `effective_date` (modified_date, else pub_date) and
`date_mentions` (in-chunk dates from the body). Then:

- **score** = entity_weight·entity + predicate_weight·predicate + temporal term
  - T0: no temporal term;
  - T1: t1_recency_weight · 0.5^(age / t1_half_life_days), age = reference_date − effective_date
    (newer = higher, independent of the target date; a date after the reference date counts as
    age 0); undated documents get no boost;
  - T2 follows the direction of the question's target (`TargetDate.range`):
    `as_of` → t2_proximity_weight · 0.5^(gap / t2_half_life_days) for the closest in-chunk date at
    or before the end (later dates never add anything); `after` → the same for the closest date at
    or after the start (earlier dates never add anything); `within` → the full weight when an
    in-chunk date lies inside [start, end]. A plain `date` target means `as_of` that date.
    Undated chunks get nothing, so T2 never favours the wrong side of the target.
- **entity requirement** (all three, so they differ only in temporal handling): only chunks with
  the target entity are ranked; they are taken by score (ties → original pool order) as whole
  chunks until the next one would exceed the word budget (rule).
- **fill**: if every entity chunk fits and budget is left, the remaining chunks follow in the
  original pool order, without temporal adjustment, with the same budget rule.

**Round-robin**: when the caller passes `groups` (one label per question entity or
registry candidate; `Candidate.groups` = the labels a chunk mentions), the ranked chunks are taken
in rounds — each group's best not-yet-taken chunk in turn, `rounds` times — then the rest of the
ranked list, then the fill chunks. In this mode a chunk that does not fit is skipped and selection
continues with the next one (skip-and-continue), so one long chunk cannot block the others.

Source reliability is never used. Weights and half-lives come from `temporal:` in
config.yaml and are tuned on dev-tune only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable, Mapping, Sequence

from src.temporal.target_date import TargetDate, reference_date

CONDITIONS = ("T0", "T1", "T2")


@dataclass(frozen=True)
class Candidate:
    """One pool chunk in original (retrieval) order. `date_mentions` items are chunk-store dicts
    `{"date": "YYYY-MM-DD", "precision": "year|month|day"}` or plain ISO strings."""

    chunk_id: str
    n_words: int
    has_entity: bool
    has_predicate: bool
    effective_date: str = ""
    date_mentions: Sequence[Mapping[str, str] | str] = field(default=())
    groups: tuple[str, ...] = ()


@dataclass(frozen=True)
class Selected:
    """One chosen chunk. `rank` = 1-based evidence position; `source` = `ranked`, `fill` or, in
    round-robin mode, `round:<n>:<group>`."""

    chunk_id: str
    rank: int
    pool_rank: int
    score: float
    temporal_score: float
    n_words: int
    source: str


@dataclass(frozen=True)
class RerankSettings:
    """The `temporal:` block of config.yaml."""

    reference_date: date
    entity_weight: float
    predicate_weight: float
    t1_recency_weight: float
    t1_half_life_days: float
    t2_proximity_weight: float
    t2_half_life_days: float
    t2_mention_anchor: str

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "RerankSettings":
        t = config["temporal"] if "temporal" in config else config
        settings = cls(
            reference_date=reference_date(t),
            entity_weight=float(t["entity_weight"]),
            predicate_weight=float(t["predicate_weight"]),
            t1_recency_weight=float(t["t1_recency_weight"]),
            t1_half_life_days=float(t["t1_half_life_days"]),
            t2_proximity_weight=float(t["t2_proximity_weight"]),
            t2_half_life_days=float(t["t2_half_life_days"]),
            t2_mention_anchor=str(t["t2_mention_anchor"]),
        )
        if settings.t1_half_life_days <= 0 or settings.t2_half_life_days <= 0:
            raise ValueError("temporal half-lives must be > 0")
        if settings.t2_mention_anchor not in ("start", "end"):
            raise ValueError(f"temporal.t2_mention_anchor must be 'start' or 'end', got {settings.t2_mention_anchor!r}")
        return settings


def _parse_day(text: str) -> date | None:
    """ISO `YYYY-MM-DD` (or a longer timestamp) → date; empty or unparseable → None."""
    try:
        return date.fromisoformat(str(text)[:10]) if text else None
    except ValueError:
        return None


def _period_end(start: date, precision: str) -> date:
    if precision == "year":
        return date(start.year, 12, 31)
    if precision == "month":
        nxt = date(start.year + (start.month == 12), start.month % 12 + 1, 1)
        return date.fromordinal(nxt.toordinal() - 1)
    return start


def mention_dates(mentions: Iterable[Mapping[str, str] | str], anchor: str) -> list[date]:
    """Comparable dates of in-chunk mentions. The chunk store gives each partial date as the first
    day of its period plus a precision; `anchor="end"` moves it to the last day of the period."""
    out: list[date] = []
    for mention in mentions:
        text, precision = (mention, "day") if isinstance(mention, str) else (mention.get("date", ""), mention.get("precision", "day"))
        start = _parse_day(text)
        if start is not None:
            out.append(_period_end(start, precision) if anchor == "end" else start)
    return out


def recency_score(candidate: Candidate, settings: RerankSettings) -> float:
    """T1 term: newer effective_date → higher; undated → 0."""
    day = _parse_day(candidate.effective_date)
    if day is None:
        return 0.0
    age = max(0, (settings.reference_date - day).days)
    return settings.t1_recency_weight * 0.5 ** (age / settings.t1_half_life_days)


def range_of(target: date | TargetDate) -> tuple[date, date, str]:
    """`(start, end, direction)` of a T2 target; a plain date = `as_of` that date."""
    if isinstance(target, TargetDate):
        return target.range
    return target, target, "as_of"


def proximity_score(candidate: Candidate, target: date | TargetDate, settings: RerankSettings) -> float:
    """T2 term by direction: `as_of` closest date ≤ end, `after` closest date ≥ start (closer =
    more), `within` full weight for a date inside [start, end]; the wrong side and undated → 0."""
    start, end, direction = range_of(target)
    dates = mention_dates(candidate.date_mentions, settings.t2_mention_anchor)
    if direction == "within":
        return settings.t2_proximity_weight if any(start <= d <= end for d in dates) else 0.0
    if direction == "after":
        gaps = [(d - start).days for d in dates if d >= start]
    else:
        gaps = [(end - d).days for d in dates if d <= end]
    if not gaps:
        return 0.0
    return settings.t2_proximity_weight * 0.5 ** (min(gaps) / settings.t2_half_life_days)


def temporal_score(candidate: Candidate, condition: str, target: date | TargetDate | None,
                   settings: RerankSettings) -> float:
    if condition == "T0":
        return 0.0
    if condition == "T1":
        return recency_score(candidate, settings)
    if target is None:
        raise ValueError("T2 needs a target date (resolve_target_date)")
    return proximity_score(candidate, target, settings)


def rerank(
    pool: Sequence[Candidate],
    condition: str,
    *,
    budget_words: int,
    settings: RerankSettings,
    target_date: date | TargetDate | None = None,
    groups: Sequence[str] | None = None,
    rounds: int = 1,
) -> list[Selected]:
    """Select evidence from `pool` (original retrieval order) under `condition` (T0/T1/T2) within
    `budget_words` (budget(q); body words, whole chunks only). `target_date` = a `TargetDate`
    (direction-aware T2) or a plain date (`as_of`). `groups` switches on round-robin
    (see module docstring) with `rounds` passes."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown temporal condition {condition!r}; expected one of {CONDITIONS}")
    if condition == "T2" and target_date is None:
        raise ValueError("T2 needs a target date (resolve_target_date)")
    if budget_words < 0:
        raise ValueError("budget_words must be >= 0")
    if rounds < 0:
        raise ValueError("rounds must be >= 0")
    ids =[c.chunk_id for c in pool]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate chunk_id in the candidate pool")

    ranked, rest = [], []
    for pool_rank, cand in enumerate(pool, 1):
        presence = settings.entity_weight * cand.has_entity + settings.predicate_weight * cand.has_predicate
        if cand.has_entity:
            t_score = temporal_score(cand, condition, target_date, settings)
            ranked.append((presence + t_score, t_score, pool_rank, cand))
        else:  # fill chunks: original order, no temporal adjustment
            rest.append((presence, 0.0, pool_rank, cand))
    ranked.sort(key=lambda s: (-s[0], s[2]))

    chosen: list[Selected] = []
    taken: set[str] = set()
    used = 0

    def add(item: tuple[float, float, int, Candidate], source: str) -> bool:
        """Take one chunk if it fits; return whether it was taken."""
        nonlocal used
        score, t_score, pool_rank, cand = item
        if cand.chunk_id in taken or used + cand.n_words > budget_words:
            return False
        used += cand.n_words
        taken.add(cand.chunk_id)
        chosen.append(Selected(cand.chunk_id, len(chosen) + 1, pool_rank, round(score, 6),
                               round(t_score, 6), cand.n_words, source))
        return True

    def take(items: list[tuple[float, float, int, Candidate]], source: str) -> bool:
        """Append in order; return False at the first chunk that does not fit (stop rule)."""
        for item in items:
            if not add(item, source):
                return False
        return True

    if groups is None:
        if take(ranked, "ranked"):
            take(rest, "fill")
        return chosen

    # Round-robin: each group's best chunk in turn, skip-and-continue.
    queues = {g: [item for item in ranked if g in item[3].groups] for g in groups}
    for round_no in range(1, rounds + 1):
        for g in groups:
            queue = queues[g]
            while queue:
                item = queue.pop(0)
                if item[3].chunk_id in taken:
                    continue
                if add(item, f"round:{round_no}:{g}"):
                    break
    for item in ranked:
        add(item, "ranked")
    for item in rest:
        add(item, "fill")
    return chosen


def group_counts(selected: Sequence[Selected], pool: Sequence[Candidate], groups: Sequence[str]) -> dict[str, int]:
    """Per group: how many selected chunks mention it (log)."""
    by_id = {c.chunk_id: c for c in pool}
    return {g: sum(g in by_id[s.chunk_id].groups for s in selected) for g in groups}
