"""T2 rules v1.1 for S1/S2: claim-bound closed-interval dates on the v1 structure.

Opt-in with `temporal.t2_rules: v1_1`; only T2 with an explicit target reads it. Everything
else stays v1 (`src.retrieval.topk`): retrieval, the S1 dated/undated split, the S2 round-robin entity
part with its dated slots and ladder, the normal-slot order key and the word cap. v1.1 changes only
which units count as dated / reserve and how the reserve is used:

- **Dates** are read from the marker-free body by the v2 parser (`src.temporal.mentions`) as closed
  intervals `[start, end]` (day, month, year, ...); the stored `date_mentions` are not used.
- **Class** of one mention (`classify_mention`): `as_of T` fit `mention_end <= T_end` (inclusive),
  straddle `start <= T_end < end`, wrong `start > T_end`; `after` / `within` as.
  "as of Aug 2013" ends 2013-08-31, so a mention "Aug 2013" fits; "as of 15 Aug 2013" ends 2013-08-15,
  so "Aug 2013" straddles.
- **Claim binding**: a mention counts only when it is linked to the question's claim. Linked
  `same_sentence`: its sentence names a question entity and has the predicate. Linked `adjacent`: its
  sentence together with one directly neighbouring sentence (i-1 or i+1) names the entity and has the
  predicate. Anything else (a date elsewhere in the chunk) is `unlinked` and is ignored: it never
  promotes, demotes or reserves a unit. Question mode (no entities) needs only the predicate; a
  question without predicate terms needs only the entity (the caller marks every sentence as having
  the predicate, `s2.py` / `s1.py`).
- **Relation** of a unit (`date_relation`): `FIT` if any linked mention fits, else `STRADDLE` if any
  linked mention straddles, else `WRONG` if any linked mention is wrong, else `UNDATED` (no linked
  mention). `date_link_strength` = the strength behind the relation (`same_sentence` / `adjacent`), or
  `unlinked` (in-text dates, none linked) / `none` (no in-text date). `claim_temporal_priority` (lower =
  better): 1 FIT same sentence, 2 FIT adjacent, 3 STRADDLE, 4 UNDATED, 5 WRONG.
- **v1 mapping**: FIT = v1 *dated* (dated slots, dated tiers; ordered by priority, then the v1 dated
  key: rank, or the gap when `t2_proximity_order` is on: as_of `T_end - end`, after `start - L`,
  within 0). STRADDLE = kept, not dated. WRONG = reserve. UNDATED = the v1 page-date rule (publication,
  else modified; never an excluded domain): wrong-side page date → reserve, else kept; the page date
  never dates. For an S2 entity's dated slots the mention must be linked to *that* entity.
- **No forced wrong-side fill**: the final reserve fill takes only reserve units whose relation is not
  WRONG (page-date reserve); WRONG units are never used to reach `k_total`, so the evidence may be shorter.
- **Counterevidence** (`temporal.t2_v1_1_counterevidence`, default off): for first/earliest/record
  questions (`counterevidence_question`) with an `as_of` / `within` target, when no unit of the pool
  has a FIT relation, at most one WRONG unit is added: the one whose earliest linked later mention
  (start > T_end) is earliest (ties: rank). It is appended when there is room, else it replaces the
  last unit; source `counterevidence`. Retrieval gives evidence only, never a verdict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Sequence

from src.temporal.mentions import FIT, STRADDLE, WRONG, classify_mention

UNDATED = "undated"
SAME, ADJACENT, UNLINKED, NONE = "same_sentence", "adjacent", "unlinked", "none"
PRIORITY = {(FIT, SAME): 1, (FIT, ADJACENT): 2, STRADDLE: 3, UNDATED: 4, WRONG: 5}
RECORD_ROUTES = ("meta", "class", "phrase")
_FIRST = re.compile(r"\b(?:first|earliest)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ClaimInfo:
    """Claim-bound date facts of one unit for one target (and one entity set)."""

    relation: str          # fit | straddle | wrong | undated
    strength: str          # same_sentence | adjacent | unlinked | none
    priority: int          # claim_temporal_priority
    gap: int = 0           # proximity of the closest linked fit mention
    later: date | None = None  # earliest linked wrong mention after T_end (counterevidence)

    def audit(self) -> dict[str, Any]:
        return {"date_relation": self.relation.upper(), "date_link_strength": self.strength,
                "claim_temporal_priority": self.priority}


def link(i: int, names: Sequence[frozenset[str]], preds: Sequence[bool], need: frozenset[str] | None) -> str | None:
    """Link strength of a mention in sentence `i`; `need` = entities to look for (None = question mode)."""
    n = len(names)

    def e(j: int) -> bool:
        return need is None or (0 <= j < n and bool(names[j] & need))

    def p(j: int) -> bool:
        return 0 <= j < len(preds) and preds[j]

    if e(i) and p(i):
        return SAME
    for j in (i - 1, i + 1):
        if 0 <= j < n and (e(i) or e(j)) and (p(i) or p(j)):
            return ADJACENT
    return None


def claim_info(unit: Any, target: tuple[date, date, str], need: frozenset[str] | None) -> ClaimInfo:
    """`ClaimInfo` of a unit with v2 text dates (`Unit.v2`); see the module docstring."""
    t_start, t_end, direction = target
    text = unit.v2
    mentions = text.mentions if text else ()
    linked: dict[str, list[tuple[str, Any]]] = {FIT: [], STRADDLE: [], WRONG: []}
    for m in mentions:
        strength = link(m.sentence, text.sentence_names, text.sentence_predicate, need)
        if strength is not None:
            linked[classify_mention(m.start, m.end, target)].append((strength, m))
    later = min((m.start for _, m in linked[WRONG] if m.start > t_end), default=None)
    for relation in (FIT, STRADDLE, WRONG):
        if linked[relation]:
            strength = SAME if any(s == SAME for s, _ in linked[relation]) else ADJACENT
            gap = 0
            if relation == FIT:
                gaps = [(t_end - m.end).days if direction == "as_of" else (m.start - t_start).days
                        if direction == "after" else 0 for _, m in linked[FIT]]
                gap = min(gaps)
            priority = PRIORITY[(FIT, strength)] if relation == FIT else PRIORITY[relation]
            return ClaimInfo(relation, strength, priority, gap, later)
    return ClaimInfo(UNDATED, UNLINKED if mentions else NONE, PRIORITY[UNDATED], 0, None)


def counterevidence_question(question: str, analysis: Any = None) -> bool:
    """First/earliest/record questions: a `first`/`earliest` word, or a record route."""
    if analysis is not None and getattr(analysis, "record_route", None) in RECORD_ROUTES:
        return True
    return bool(_FIRST.search(question))


def counterevidence(units: Sequence[Any], infos: dict[str, ClaimInfo], target: tuple[date, date, str]) -> Any | None:
    """The one earliest-later WRONG unit, or None when a FIT unit exists or the direction is `after`."""
    if target[2] == "after" or any(infos[u.chunk_id].relation == FIT for u in units):
        return None
    later = [u for u in units if infos[u.chunk_id].relation == WRONG and infos[u.chunk_id].later is not None]
    return min(later, key=lambda u: (infos[u.chunk_id].later, u.rank, u.chunk_id), default=None)
