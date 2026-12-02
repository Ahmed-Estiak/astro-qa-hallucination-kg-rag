"""Temporal selection of KG facts for S3 (proposal §6.8.3, §6.8.4; hand-over in WORKLOG).

Each record has one `valid_from`; its implied end is the next record of the same
entity-attribute, and the latest record is valid to present (§6.8.3). This holds when a value
reverts (A → B → A), because the window comes from the record's position, not its value.

- T0: the full dated history, unchanged (no temporal handling);
- T1: per entity-attribute the latest record, regardless of the target date (recency);
- T2: per entity-attribute the records for the question's range `(start, end, direction)`
  (same range as S1/S2 re-ranking):
  `as_of` → the latest record with valid_from ≤ end (valid at target);
  `after` → the records with valid_from ≥ start, earliest first (the record in force at
  start is NOT added; `kg.t2_after_include_start_state: true` restores the / rule —
  the state at start first unless a record starts exactly at start);
  `within` → the record in force at start plus the records with start ≤ valid_from ≤ end.
  A plain `date` target means `as_of` that date.

Option (`kg.t2_record_cross_holder`): under T2 an attribute in `cross_holder` (the
`kg.record_attributes`) is one group across ALL holders instead of one per entity, so `as_of`
keeps the single record with the latest valid_from ≤ target (target) and `after` keeps
every holder's records with valid_from ≥ start. T0/T1 stay per entity-attribute.

A single undated record (a static fact) is kept in every condition. The as-of pick is
`src.kg.query.select_as_of`, so S3 and this overlay share one rule.
"""
from __future__ import annotations

from datetime import date
from typing import Collection, Iterable

from src.kg.query import Fact, group_key, select_as_of
from src.kg.schema import anchor_date
from src.temporal.rerank import CONDITIONS
from src.temporal.target_date import TargetDate


def facts_valid_at(
    facts: Iterable[Fact], target_date: date, anchor: str = "start", cross_holder: Collection[str] = ()
) -> list[Fact]:
    """Per (entity, attribute) — per attribute for `cross_holder` — the record with the latest
    valid_from ≤ `target_date`. `anchor` = `kg.valid_from_anchor` (where a year/month valid_from
    sits in its period)."""
    return select_as_of(facts, target_date, anchor, cross_holder)


def latest_facts(facts: Iterable[Fact], anchor: str = "start") -> list[Fact]:
    """Per (entity, attribute): the record with the latest valid_from (T1)."""
    return select_as_of(facts, date.max, anchor)


def facts_in_range(
    facts: Iterable[Fact],
    target: TargetDate,
    anchor: str = "start",
    after_include_start_state: bool = False,
    cross_holder: Collection[str] = (),
) -> list[Fact]:
    """T2 records for a `(start, end, direction)` range (see module docstring). Order: input
    order of the groups ((entity, attribute), or attribute for `cross_holder`), chronological
    inside a group. Undated static facts are kept in every direction."""
    facts = list(facts)
    start, end, direction = target.range
    if direction == "as_of":
        return facts_valid_at(facts, end, anchor, cross_holder)
    at_start = {group_key(f, cross_holder): f for f in facts_valid_at(facts, start, anchor, cross_holder)}
    upper = date.max if direction == "after" else end
    groups: dict[tuple[str, str], list[Fact]] = {}
    for fact in facts:
        key = group_key(fact, cross_holder)
        groups.setdefault(key, [])
        point = anchor_date(fact.valid_from, anchor)
        if point is not None and start <= point <= upper:
            groups[key].append(fact)
    chosen: list[Fact] = []
    for key, inside in groups.items():
        inside.sort(key=lambda f: anchor_date(f.valid_from, anchor))
        state = at_start.get(key)
        if state is not None and state not in inside:
            undated = anchor_date(state.valid_from, anchor) is None
            starts_at_start = any(anchor_date(f.valid_from, anchor) == start for f in inside)
            if direction == "within" or undated or (after_include_start_state and not starts_at_start):
                chosen.append(state)
        chosen.extend(inside)
    return chosen


def select_kg_facts(
    facts: Iterable[Fact],
    condition: str,
    target_date: date | TargetDate | None = None,
    anchor: str = "start",
    after_include_start_state: bool = False,
    cross_holder: Collection[str] = (),
) -> list[Fact]:
    """KG evidence for one T-condition (see module docstring). For T2, `target_date` is the
    question's `TargetDate` (range) or a plain date (= as of that date);
    `after_include_start_state` = `kg.t2_after_include_start_state`; `cross_holder` = the
    attributes selected across all holders under T2 (ignored by T0/T1)."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown temporal condition {condition!r}; expected one of {CONDITIONS}")
    facts = list(facts)
    if condition == "T0":
        return facts
    if condition == "T1":
        return latest_facts(facts, anchor)
    if target_date is None:
        raise ValueError("T2 needs a target date (resolve_target_date)")
    if isinstance(target_date, TargetDate):
        return facts_in_range(facts, target_date, anchor, after_include_start_state, cross_holder)
    return facts_valid_at(facts, target_date, anchor, cross_holder)
