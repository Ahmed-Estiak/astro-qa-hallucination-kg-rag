"""S2 selection under T2 rules v2 (`temporal.t2_rules: v2`, T2 with an explicit target only).

Called by `src.retrieval.topk.s2_select`; S1 and S3 never come here. Each unit carries a
`TextDates` (`Unit.v2`, built by the S2 selector from the marker-free body with
`text_dates`): its v2 date mentions (`src.temporal.mentions`) and, per sentence, which question
entities and whether the predicate appear (same matchers as the chunk-level flags).

**Chunk tier**, best wins; E = entity names (entity slots: the picking entity; normal
slots: any question entity; question mode: none), P = predicate:
1 a sentence with a fit mention + E + P · 2 a sentence with a fit mention + (E or P) · 3 a fit
mention + E and P in the chunk · 4 a fit mention + (E or P) · 5 page fit + E and P · 6 page fit +
(E or P) · 7 no in-text mention and no page date + (E or P) · 8 fit mention or page fit, neither E
nor P · 9 the rest kept. **Reserve**: every in-text mention straddle or wrong, or no in-text mention
and a wrong/straddle page; `as_of` with page fit is never reserve. Straddle group = in-text mentions
all straddle, or no in-text mention and a straddle page. Switches: `t2_straddle: keep` places
straddle units after tier 6 (with E or P) or with tier 8 (without); `t2_filter_within: false` keeps
everything for `within` targets, straddle then wrong after tier 9. Ties: rank of the pool picked
from; `t2_proximity_order` orders tiers 1–4 by the gap of the closest fit mention first.

**Selection**: entity slots (block / round-robin, own pools as): the first
`s2_time_slots_per_entity` picks take own-name units of tiers 1–7 (and kept straddle), else the
ladder (own name + P → own name → no-name + P → no-name) by tier then rank, which also serves the
later picks (`s2_third_slot_undated`: later picks first from units without in-text mention). Normal
slots by `t2_normal_slots`: `t2` (v2 tiers on the kept question pool), `t0` (the T0 order on the
whole question pool) or `half` (ceil(m/2) by t2, the rest by t0). Then the entity pools' leftovers, then the reserve (straddle group first, each group in rank order).

**Dated only** (`t2_dated_only`): every pick needs a time signal, classes in order A in-text fit
(tiers 1, 2, 3, 4, fit without E/P), B page fit (5, 6, without E/P), C straddle (E and P, E or P,
neither), rank order inside; entity slots use own-name units of the entity's pool only. Empty slots
are filled with the entity pools' remaining A–C units (A, B, C; rank), then undated units (question
pool first), then the wrong-side reserve.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Mapping, Sequence

from src.retrieval.topk import TextDates, TopKSettings, Unit, _day, excluded_domain
from src.temporal.mentions import FIT, STRADDLE, WRONG, classify_mention, classify_page, page_dates, scan_mentions, \
    sentences
from src.temporal.rerank import range_of
from src.temporal.target_date import TargetDate


def text_dates(body: str, names_in: Callable[[str], frozenset[str]], has_predicate: Callable[[str], bool],
               year_min: int, year_max: int) -> TextDates:
    """v2 mentions of a marker-free body plus the per-sentence entity/predicate flags."""
    mentions, excluded = scan_mentions(body, year_min, year_max)
    parts = sentences(body)
    return TextDates(tuple(mentions), excluded, tuple(names_in(s) for s in parts),
                     tuple(has_predicate(s) for s in parts))


@dataclass(frozen=True)
class DateInfo:
    """Target-dependent date facts of one unit (independent of E/P and of the pool)."""

    has_mention: bool
    fit_sentences: frozenset[int]
    text_class: str | None
    page_class: str | None
    reserve: bool
    straddle: bool
    undated: bool
    gap: int


def date_info(unit: Unit, target: tuple[date, date, str], settings: TopKSettings) -> DateInfo:
    t_start, t_end, direction = target
    mentions = unit.v2.mentions if unit.v2 else ()
    classes = [classify_mention(m.start, m.end, target) for m in mentions]
    fits = [m for m, c in zip(mentions, classes) if c == FIT]
    text_class = None if not mentions else FIT if fits else STRADDLE if all(c == STRADDLE for c in classes) else WRONG
    page, pub = (None, None) if excluded_domain(unit.url, settings.page_date_exclude_domains) else \
        page_dates(_day(unit.pub_date), _day(unit.modified_date), _day(unit.verified_date))
    page_class = classify_page(page, pub, target)
    if mentions:
        reserve = text_class != FIT
    else:
        reserve = page_class in (WRONG, STRADDLE)
    if direction == "as_of" and page_class == FIT:
        reserve = False  # as_of with page fit is never reserve
    straddle = text_class == STRADDLE if mentions else page_class == STRADDLE
    gaps = [(t_end - m.end).days if direction == "as_of" else (m.start - t_start).days if direction == "after" else 0
            for m in fits]
    return DateInfo(bool(mentions), frozenset(m.sentence for m in fits), text_class, page_class, reserve,
                    straddle, not mentions and page is None, min(gaps) if gaps else 0)


TIER_LABELS = {10: "1", 20: "2", 30: "3", 40: "4", 50: "5", 60: "6", 65: "straddle", 70: "7", 80: "8", 90: "9",
               100: "straddle", 110: "wrong"}


def select_v2(
    units: Sequence[Unit],
    entities: Sequence[str],
    n: int,
    settings: TopKSettings,
    target: TargetDate | date,
    entity_pools: Mapping[str, Sequence[Unit]] | None = None,
) -> tuple[list[tuple[Unit, str]], dict[str, Any]]:
    """S2-T2 under v2 (module docstring). Same arguments and result shape as `s2_select`."""
    rng = range_of(target)
    direction = rng[2]
    question = sorted(units, key=lambda u: u.rank)
    separate = entity_pools is not None
    own = {e: sorted(entity_pools[e], key=lambda u: u.rank) for e in entity_pools} if entity_pools is not None else {}
    all_units = {u.chunk_id: u for pool in (question, *own.values()) for u in pool}
    info = {cid: date_info(u, rng, settings) for cid, u in all_units.items()}
    by_entity = bool(entities)
    order = sorted(dict.fromkeys(entities), key=lambda e: (e.casefold(), e))

    def flags(u: Unit, entity: str | None) -> tuple[bool, bool, Callable[[int], bool], Callable[[int], bool]]:
        """(E in chunk, P in chunk, E in sentence i, P in sentence i)."""
        td = u.v2
        names = td.sentence_names if td else ()
        preds = td.sentence_predicate if td else ()
        if not by_entity:
            e_chunk, e_sent = False, (lambda i: False)
        elif entity is None:
            e_chunk, e_sent = bool(u.names), (lambda i: i < len(names) and bool(names[i]))
        else:
            e_chunk, e_sent = entity in u.names, (lambda i: i < len(names) and entity in names[i])
        return e_chunk, u.has_predicate, e_sent, (lambda i: i < len(preds) and preds[i])

    def tier(u: Unit, entity: str | None) -> int:
        """Chunk tier 1–9 (reserve status aside)."""
        d = info[u.chunk_id]
        e, p, e_s, p_s = flags(u, entity)
        fit_text, page_fit = bool(d.fit_sentences), d.page_class == FIT
        if any(e_s(i) and p_s(i) for i in d.fit_sentences):
            return 1
        if any(e_s(i) or p_s(i) for i in d.fit_sentences):
            return 2
        if fit_text and e and p:
            return 3
        if fit_text and (e or p):
            return 4
        if page_fit and e and p:
            return 5
        if page_fit and (e or p):
            return 6
        if not d.has_mention and d.page_class is None and (e or p):
            return 7
        if fit_text or page_fit:
            return 8
        return 9

    def code(u: Unit, entity: str | None) -> int | None:
        """Sort code of a kept unit (tier × 10, straddle 65/80, within-off 100/110); None = reserve."""
        d = info[u.chunk_id]
        if not d.reserve:
            return tier(u, entity) * 10
        if direction == "within" and not settings.t2_filter_within:
            return 100 if d.straddle else 110
        if d.straddle and settings.t2_straddle == "keep":
            e, p, _, _ = flags(u, entity)
            return 65 if e or p else 80
        return None

    def key(entity: str | None) -> Callable[[Unit], tuple[int, int, int]]:
        def k(u: Unit) -> tuple[int, int, int]:
            c = code(u, entity)
            c = 999 if c is None else c
            prox = info[u.chunk_id].gap if settings.t2_proximity_order and c <= 40 else 0
            return c, prox, u.rank
        return k

    def dated_class(u: Unit, entity: str | None) -> tuple[int, int] | None:
        """Dated-only class (A 0, B 1, C 2) and its inner order; None = no time signal."""
        d = info[u.chunk_id]
        e, p, _, _ = flags(u, entity)
        if d.fit_sentences:
            t = tier(u, entity)
            return 0, (t - 1 if t <= 4 else 4)
        if d.page_class == FIT and not d.reserve:
            t = tier(u, entity)
            return 1, (0 if t == 5 else 1 if t == 6 else 2)
        if d.straddle:
            return 2, (0 if e and p else 1 if e or p else 2)
        return None

    chosen: list[tuple[Unit, str]] = []
    taken: set[str] = set()
    labels: list[str] = []

    def take(u: Unit, source: str, label: str) -> None:
        chosen.append((u, source))
        taken.add(u.chunk_id)
        labels.append(label)

    def left(pool: Sequence[Unit]) -> list[Unit]:
        return [u for u in pool if u.chunk_id not in taken]

    def pool_of(entity: str) -> list[Unit]:
        return own[entity] if separate else question

    entity_part = min(settings.k_per_entity * max(1, n), settings.k_entity_max, settings.k_total) if by_entity else 0
    per_entity = {e: 0 for e in order}
    own_name = {e: 0 for e in order}
    dated_picks = {e: 0 for e in order}

    def pick(entity: str) -> tuple[Unit, bool, str] | None:
        remaining = left(pool_of(entity))
        if settings.t2_dated_only:
            classed = [(dated_class(u, entity), u) for u in remaining if entity in u.names]
            classed = [(c, u) for c, u in classed if c is not None]
            if not classed:
                return None
            c, u = min(classed, key=lambda cu: (cu[0], cu[1].rank))
            return u, True, "ABC"[c[0]]
        k = key(entity)
        kept = [u for u in remaining if code(u, entity) is not None]

        def ladder(cands: list[Unit]) -> Unit | None:
            for group in ([u for u in cands if entity in u.names and u.has_predicate],
                          [u for u in cands if entity in u.names],
                          [u for u in cands if not u.names and u.has_predicate],
                          [u for u in cands if not u.names]):
                if group:
                    return min(group, key=k)
            return None

        if per_entity[entity] < settings.s2_time_slots_per_entity:
            timed = [u for u in kept if entity in u.names and (code(u, entity) or 999) <= 70]
            if timed:
                u = min(timed, key=k)
                return u, True, TIER_LABELS[code(u, entity) or 0]
        elif settings.s2_third_slot_undated:
            found = ladder([u for u in kept if not info[u.chunk_id].has_mention])
            if found is not None:
                return found, False, TIER_LABELS[code(found, entity) or 0]
        found = ladder(kept)
        return (found, False, TIER_LABELS[code(found, entity) or 0]) if found is not None else None

    def entity_take(entity: str) -> bool:
        found = pick(entity)
        if found is None:
            return False
        u, timed, label = found
        take(u, f"entity:{entity}" + (":dated" if timed else ""), label)
        per_entity[entity] += 1
        own_name[entity] += entity in u.names
        dated_picks[entity] += timed
        return True

    passes = 0
    if by_entity and settings.s2_entity_order == "block":
        passes = 1 if order and entity_part else 0
        for entity in order:
            while len(chosen) < entity_part and per_entity[entity] < settings.k_per_entity:
                if not entity_take(entity):
                    break
    while by_entity and settings.s2_entity_order == "round_robin" and len(chosen) < entity_part \
            and passes < settings.k_per_entity:
        passes += 1
        progress = False
        for entity in order:
            if len(chosen) >= entity_part:
                break
            progress = entity_take(entity) or progress
        if not progress:
            break

    def t0_key(u: Unit) -> tuple[int, int]:
        e = bool(u.names) if by_entity else True
        p = u.has_predicate
        return (0 if e and p else 1 if e else 2 if p else 3), u.rank

    entity_taken = len(chosen)
    m = settings.k_total - entity_taken
    split = {"t2": 0, "t0": 0}
    fills = {"dated": 0, "undated": 0}
    if settings.t2_dated_only:
        classed = [(dated_class(u, None), u) for u in left(question)]
        for c, u in sorted([cu for cu in classed if cu[0] is not None], key=lambda cu: (cu[0], cu[1].rank))[:m]:
            take(u, "normal", "ABC"[c[0]])
        split["t2"] = len(chosen) - entity_taken
        for letter in range(3):  # (1) the entity pools' remaining A–C units
            for entity in order:
                for u in left(pool_of(entity)):
                    c = dated_class(u, None)
                    if len(chosen) < settings.k_total and c is not None and c[0] == letter:
                        take(u, "fill:dated", "ABC"[letter])
                        fills["dated"] += 1
        for pool in (question, *(own[e] for e in order if separate)):  # (2) undated units by rank
            for u in left(pool):
                if len(chosen) < settings.k_total and info[u.chunk_id].undated:
                    take(u, "fill:undated", "undated")
                    fills["undated"] += 1
    else:
        t2_count = m if settings.t2_normal_slots == "t2" else math.ceil(m / 2) if settings.t2_normal_slots == "half" else 0
        if t2_count:
            kept = [u for u in left(question) if code(u, None) is not None]
            for u in sorted(kept, key=key(None))[:t2_count]:
                take(u, "normal", TIER_LABELS[code(u, None) or 0])
        split["t2"] = len(chosen) - entity_taken
        if settings.t2_normal_slots != "t2":
            for u in sorted(left(question), key=t0_key)[: settings.k_total - len(chosen)]:
                c = code(u, None)
                take(u, "normal:t0", "t0:" + (TIER_LABELS[c] if c is not None else "reserve"))
            split["t0"] = len(chosen) - entity_taken - split["t2"]
        for entity in order if separate else ():  # the entity pools' leftovers (own rank)
            for u in left(own[entity]):
                if len(chosen) < settings.k_total and code(u, None) is not None:
                    take(u, "normal", TIER_LABELS[code(u, None) or 0])
    normal = len(chosen) - entity_taken

    def held_back(u: Unit) -> bool:
        """In the reserve: not placed by `code` (dated only: every v2 reserve unit)."""
        return info[u.chunk_id].reserve if settings.t2_dated_only else code(u, None) is None

    held = [u for pool in (question, *(own[e] for e in order if separate)) for u in pool if held_back(u)]
    held = list({u.chunk_id: u for u in held}.values())
    straddle_ids = {u.chunk_id for u in held if info[u.chunk_id].straddle}
    reserve_order = [u for u in held if u.chunk_id in straddle_ids] + [u for u in held if u.chunk_id not in straddle_ids]
    reserve_fills = 0
    for u in reserve_order:
        if len(chosen) < settings.k_total and u.chunk_id not in taken:
            take(u, "reserve", "straddle" if u.chunk_id in straddle_ids else "wrong")
            reserve_fills += 1

    tier_counts: dict[str, int] = {}
    for label in labels:
        tier_counts[label] = tier_counts.get(label, 0) + 1
    td = [u.v2 for u in all_units.values() if u.v2 is not None]
    audit: dict[str, Any] = {
        "selection_mode": "entity" if by_entity else "question",
        "k_total": settings.k_total,
        "entity_part": entity_part,
        "entity_passes": passes,
        "units_per_entity": per_entity,
        "own_name_units": own_name,
        "s2_entity_pools": settings.s2_entity_pools if by_entity else None,
        "s2_entity_order": settings.s2_entity_order if by_entity else None,
        "dated_picks": sum(dated_picks.values()),
        "dated_picks_per_entity": dated_picks,
        "normal_slots": normal,
        "reserve_fills": reserve_fills,
        "t2_rules": "v2",
        "t2_switches": {"t2_straddle": settings.t2_straddle, "t2_filter_within": settings.t2_filter_within,
                        "s2_third_slot_undated": settings.s2_third_slot_undated,
                        "t2_normal_slots": settings.t2_normal_slots, "t2_dated_only": settings.t2_dated_only,
                        "t2_proximity_order": settings.t2_proximity_order},
        "t2_tier_counts": tier_counts,
        "t2_kept": len(all_units) - len(held),
        "t2_reserve": len(held),
        "t2_reserve_split": {"straddle": len(straddle_ids), "wrong": len(held) - len(straddle_ids)},
        "t2_mentions_v2": sum(len(t.mentions) for t in td),
        "t2_excluded_years": sum(t.excluded_years for t in td),
        "normal_split": split,
    }
    if settings.t2_dated_only:
        audit["dated_only_fills"] = fills
    return chosen, audit
