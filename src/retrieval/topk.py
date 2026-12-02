"""Top-K evidence selection for S1 and S2 (`retrieval.selection: top_k`).

Pure functions over retrieved units (chunks; no neighbour merge), so the rules can be tested
without an index. The callers (`src.systems.s1`, `src.systems.s2`) build the units from the chunk
store and the retriever's ranking; nothing here reads gold or question ids.

- **Units** keep their retrieval rank (1 = best). Entity/predicate terms are matched by the caller
  on the chunk `body` without `[Title: …]`/`[Section: …]` markers and never on the prefix.
- **T2 filter** (S1 and S2, `temporal.t2_filter`): a unit with an in-text date that fits the target
  range (`as_of` ≤ end, `after` ≥ start, `within` inside) is kept and counts as **dated**; a
  unit whose in-text dates all lie on the wrong side goes to the **reserve** (original rank order,
  never deleted); dates on both sides of a `within` period → kept, not dated. A unit without in-text
  dates uses its **page date** (publication, else modified; never `page_date_exclude_domains`) only
  to decide keep/reserve — the page date never makes a unit dated. No date at all → kept.
- **Dated order**: retrieval rank, or closeness of the in-text date to the target when
  `temporal.t2_proximity_order` is on (ties by rank).
- **T1**: stages by page date — (a) publication date, newest first; (b) only a modified /
  verified date, Wikipedia revision dates included, newest first; (c) no page date, retrieval
  order; ties by rank. A publication date of an excluded domain is not used (its revision date
  still counts in (b)).
- **Explicit dates only**: under T2 the filter, the S1 dated cap and the S2 dated picks
  apply only when the target `source` is `explicit`; a reference-date target (no date phrase)
  selects exactly as T0. `t2_applied` and the target source are logged.
- **S1**: `k_total` units of the question pool. T0 (`none`) = top by rank; T1 = the stages; T2 = the
  filter, then up to `s1_t2_dated_max` dated + the rest undated (a short side is filled from the
  other, then from the reserve).
- **S2**: entity mode = round-robin entity part min(k_per_entity·n, k_entity_max) + normal slots by
  the order key, then the reserve; question mode = the order key only, under T2 (predicate +
  dated) → (predicate) → rest (a dated unit without the predicate is "rest"). See `s2_select`.
- **S2 entity pools**: `s2_entity_pools` `merged` (per-entity queries + the question
  query merged by RRF into one pool), `none` (ablation: the question query only; the entity part still
  picks by names in the body) or `separate` (each entity picks from its own query's pool, own rank;
  normal slots from the question pool, then the entity pools' leftovers). `s2_entity_order`
  `round_robin` (one pick per entity per pass) or `block` (an entity takes all its picks before the
  next one, alphabetical).
- **T2 rules v2** (`temporal.t2_rules: v2`, S2-T2 with an explicit target only): dates read
  from the body as periods, sentence tiers, page-date classes and the v2 switches; see
  `src.retrieval.topk_v2`. `v1` (default) = everything above, unchanged. S1 never uses v2.
- **v1 component switches** (`temporal.v1_*`, S2-T2 with an explicit target and `t2_rules: v1`
  only; S1 and S3 never read them). Each adds exactly one component to v1; all off = v1 above,
  byte for byte (the switched code paths run only when a switch is on):
  `v1_parser_v2` dates from `extract_mentions_v2` on the marker-free body (`Unit.v2`) instead of the
  stored `date_mentions`, compared as v1 (the `t2_mention_anchor` day of the period, single date);
  `v1_straddle_reserve` per-mention period classes: any fit → kept and dated (gap as v2),
  else reserve, straddle group (all mentions straddle) first; the periods are the stored mentions
  (date + precision) unless `v1_parser_v2` also is on; the page-date rule of undated units stays v1
  (such reserve units count as the wrong group);
  `v1_page_modified_first` page date = modified, else verified, else publication (v1: publication,
  else modified), same single-date comparison, excluded domains still have none;
  `v1_page_override` `as_of`: a unit whose page date (v1 order, or modified-first if that switch is on)
  is ≤ the target end is never reserve (kept, not dated);
  `v1_tiers` the v2 tier order 1–9 orders the entity picks (dated slots and inside each
  ladder group) and the normal slots; dated/keep/reserve stay as decided above: tiers 1–4 need a v1
  dated unit, tiers 1–2 use the sentences of the v2 mentions that fit by the active comparison, page
  fit = the active page date fitting as a single date, tier 7 = no active in-text mention and no page
  date; `t2_proximity_order` orders tiers 1–4 by the gap;
  `v1_normal_half` normal slots: ceil(m/2) by the active T2 normal order (v1 key, or tiers), the rest by
  the T0 order on the whole question pool (kept and reserve), as `t2_normal_slots: half`;
  `v1_filter_within_off` `within` targets: no reserve; the units that would be reserve are kept but
  come last inside each entity-ladder group (never in the dated slots) and after the other kept units
  of the question pool in the normal slots, before the entity pools' leftovers (as v2 within-off;
  straddle first when `v1_straddle_reserve` is on, then rank). The switches compose: dates (parser) → classes (straddle) → page date (modified-first)
  → override → within-off decide kept/dated; tiers and half then only change the order. Audit
  `t2_v1_switches` (active names; absent = none), with `t2_reserve_split` / `normal_split` when used.
  A `v1_*` switch together with `t2_rules: v2`, an unknown `v1_*` key or a non-bool value raises.
- **T2 rules v1.1** (`temporal.t2_rules: v1_1`, S1 and S2, T2 with an explicit target only):
  the v1 structure above with claim-bound interval dates instead of the stored mentions: a unit is
  dated only by a date mention in a sentence (or a directly adjacent sentence pair) that names the
  question entity and has the predicate, compared as a closed interval (`as_of`: `end <= T_end`);
  WRONG units are reserve but never fill the evidence; optional single counterevidence unit
  (`t2_v1_1_counterevidence`). Audit `t2_claim_units` (per selected unit `date_relation`,
  `date_link_strength`, `claim_temporal_priority`), `t2_relation_counts`, `t2_wrong_withheld`,
  `t2_counterevidence`. See `src.retrieval.topk_v1_1`. `v1` stays the default, byte for byte.
- **Wrong-side withhold** (`temporal.t2_withhold_wrong_side`, default off; S1 and S2, T2
  with an explicit target, `t2_rules: v1` with no switch and `t2_filter` on): the "no wrong-side
  fill" policy alone on v1. Dates, keep/dated/reserve and every pick are v1 (`time_info`); only the
  reserve fill skips **wrong-side** units = units with in-text dates (stored `date_mentions`) that v1
  sends to the reserve (`as_of`: all after the end; `after`: all before the start; `within`: all
  outside on one side). Units reserved by the page-date rule still fill, so the evidence can hold
  fewer than `k_total` units. No claim/entity binding, no counterevidence. Audit (only when on)
  `t2_withhold_wrong_side: true`, `t2_wrong_withheld` (wrong-side units not in the evidence).
- **Word cap** (S1, S2, S3): the lowest-placed units are dropped while the evidence exceeds
  `retrieval.word_cap`; `word_cap_hit` is logged.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Mapping, Sequence, TypeVar
from urllib.parse import urlsplit

from src.retrieval.topk_v1_1 import UNDATED, ClaimInfo, claim_info, counterevidence
from src.temporal.mentions import FIT, STRADDLE, WRONG, classify_mention, page_dates
from src.temporal.rerank import _parse_day, _period_end, mention_dates, range_of
from src.temporal.target_date import TargetDate

SELECTIONS = ("budget_fill", "top_k")
ENTITY_QUERIES = ("entity_predicate", "question_entity")
ENTITY_POOLS = ("merged", "none", "separate")
ENTITY_ORDERS = ("round_robin", "block")
T2_RULES = ("v1", "v2", "v1_1")
T2_STRADDLE = ("reserve", "keep")
T2_NORMAL_SLOTS = ("t2", "t0", "half")
V1_SWITCHES = ("v1_parser_v2", "v1_straddle_reserve", "v1_page_modified_first", "v1_page_override",
               "v1_tiers", "v1_normal_half", "v1_filter_within_off")  # `temporal.` keys
_MARKER = re.compile(r"\[(?:Title|Section):[^\]]*\]")

T = TypeVar("T")


@dataclass(frozen=True)
class TopKSettings:
    """`retrieval:` / `temporal:` / `corpus:` keys of the top-K selection."""

    k_total: int = 40
    k_entity_max: int = 30
    k_per_entity: int = 3
    entity_mode_max_entities: int = 13
    s2_entity_query: str = "entity_predicate"
    s2_entity_pools: str = "merged"
    s2_entity_order: str = "round_robin"
    pool_size: int = 100
    word_cap: int = 15000
    # Opt-in RAG record-claim validation; false preserves the normal T2 selector.
    record_claim_validation: bool = False
    t2_filter: bool = True
    t2_proximity_order: bool = False
    s1_t2_dated_max: int = 30
    s2_time_slots_per_entity: int = 2
    page_date_exclude_domains: tuple[str, ...] = ("wikipedia.org",)
    mention_anchor: str = "start"
    # T2 rules v2 for S2 and its switches; the defaults = v1 (today).
    t2_rules: str = "v1"
    t2_straddle: str = "reserve"
    t2_filter_within: bool = True
    s2_third_slot_undated: bool = False
    t2_normal_slots: str = "t2"
    t2_dated_only: bool = False
    t2_year_min: int = 1601
    t2_year_max: int = 2050
    # Single components on top of v1 (S2-T2 only); all off = v1.
    v1_parser_v2: bool = False
    v1_straddle_reserve: bool = False
    v1_page_modified_first: bool = False
    v1_page_override: bool = False
    v1_tiers: bool = False
    v1_normal_half: bool = False
    v1_filter_within_off: bool = False
    # T2 rules v1.1 (S1 and S2, `t2_rules: v1_1` only): one earliest-later counterevidence unit.
    t2_v1_1_counterevidence: bool = False
    # V1 + the "no wrong-side reserve fill" policy only (S1 and S2).
    t2_withhold_wrong_side: bool = False
    # V1 + claim-bound date binding only (or composed with `t2_withhold_wrong_side`).
    t2_claim_binding: bool = False

    @property
    def v1_switches(self) -> tuple[str, ...]:
        """Names of the active v1 switches (config order)."""
        return tuple(name for name in V1_SWITCHES if getattr(self, name))

    def __post_init__(self) -> None:
        if not isinstance(self.t2_v1_1_counterevidence, bool):
            raise ValueError("temporal.t2_v1_1_counterevidence must be true or false")
        if not isinstance(self.t2_withhold_wrong_side, bool):
            raise ValueError("temporal.t2_withhold_wrong_side must be true or false")
        if not isinstance(self.t2_claim_binding, bool):
            raise ValueError("temporal.t2_claim_binding must be true or false")
        if self.t2_claim_binding:
            if self.t2_rules != "v1":
                raise ValueError("temporal.t2_claim_binding needs temporal.t2_rules: v1")
            if self.v1_switches:
                raise ValueError(f"temporal.t2_claim_binding cannot be combined with temporal.{self.v1_switches[0]}")
            if not self.t2_filter:
                raise ValueError("temporal.t2_claim_binding needs temporal.t2_filter: true")
        if self.t2_withhold_wrong_side:
            if self.t2_rules != "v1":
                raise ValueError("temporal.t2_withhold_wrong_side needs temporal.t2_rules: v1")
            if self.v1_switches:
                raise ValueError(f"temporal.t2_withhold_wrong_side cannot be combined with temporal."
                                 f"{self.v1_switches[0]}")
            if not self.t2_filter:
                raise ValueError("temporal.t2_withhold_wrong_side needs temporal.t2_filter: true")
        for name in V1_SWITCHES:
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"temporal.{name} must be true or false, got {getattr(self, name)!r}")
        if self.v1_switches and self.t2_rules != "v1":
            raise ValueError(f"temporal.{self.v1_switches[0]} needs temporal.t2_rules: v1")
        for name, value, allowed in (("temporal.t2_rules", self.t2_rules, T2_RULES),
                                     ("temporal.t2_straddle", self.t2_straddle, T2_STRADDLE),
                                     ("temporal.t2_normal_slots", self.t2_normal_slots, T2_NORMAL_SLOTS)):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        if self.t2_dated_only and (self.s2_third_slot_undated or self.t2_normal_slots != "t2"):
            raise ValueError("temporal.t2_dated_only is invalid together with retrieval.s2_third_slot_undated "
                             "or temporal.t2_normal_slots other than 't2'")
        if self.t2_year_min > self.t2_year_max:
            raise ValueError("temporal.t2_year_min must be <= t2_year_max")
        if self.s2_entity_query not in ENTITY_QUERIES:
            raise ValueError(f"retrieval.s2_entity_query must be one of {ENTITY_QUERIES}, got {self.s2_entity_query!r}")
        if self.s2_entity_pools not in ENTITY_POOLS:
            raise ValueError(f"retrieval.s2_entity_pools must be one of {ENTITY_POOLS}, got {self.s2_entity_pools!r}")
        if self.s2_entity_order not in ENTITY_ORDERS:
            raise ValueError(f"retrieval.s2_entity_order must be one of {ENTITY_ORDERS}, got {self.s2_entity_order!r}")
        if min(self.k_total, self.pool_size, self.word_cap) <= 0 or min(
            self.k_entity_max, self.k_per_entity, self.s1_t2_dated_max, self.s2_time_slots_per_entity
        ) < 0:
            raise ValueError("invalid top-K settings")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "TopKSettings":
        r, t, c = config["retrieval"], config["temporal"], config.get("corpus", {})
        return cls(
            k_total=int(r["k_total"]),
            k_entity_max=int(r["k_entity_max"]),
            k_per_entity=int(r["k_per_entity"]),
            entity_mode_max_entities=int(r["entity_mode_max_entities"]),
            s2_entity_query=str(r["s2_entity_query"]),
            s2_entity_pools=str(r.get("s2_entity_pools", "merged")),
            s2_entity_order=str(r.get("s2_entity_order", "round_robin")),
            pool_size=int(r["pool_size"]),
            word_cap=int(r["word_cap"]),
            record_claim_validation=bool(r.get("t2_record_claim_validation", False)),
            t2_filter=bool(t["t2_filter"]),
            t2_proximity_order=bool(t["t2_proximity_order"]),
            s1_t2_dated_max=int(t["s1_t2_dated_max"]),
            s2_time_slots_per_entity=int(t["s2_time_slots_per_entity"]),
            page_date_exclude_domains=tuple(str(d) for d in c.get("page_date_exclude_domains", ())),
            mention_anchor=str(t.get("t2_mention_anchor", "start")),
            t2_rules=str(t.get("t2_rules", "v1")),
            t2_straddle=str(t.get("t2_straddle", "reserve")),
            t2_filter_within=bool(t.get("t2_filter_within", True)),
            s2_third_slot_undated=bool(r.get("s2_third_slot_undated", False)),
            t2_normal_slots=str(t.get("t2_normal_slots", "t2")),
            t2_dated_only=bool(t.get("t2_dated_only", False)),
            t2_year_min=int(t.get("t2_year_min", 1601)),
            t2_year_max=int(t.get("t2_year_max", 2050)),
            **v1_switches_of(t),
            t2_v1_1_counterevidence=t.get("t2_v1_1_counterevidence", False),
            t2_withhold_wrong_side=t.get("t2_withhold_wrong_side", False),
            t2_claim_binding=t.get("t2_claim_binding", False),
        )


def v1_switches_of(temporal: Mapping[str, Any]) -> dict[str, bool]:
    """`temporal.v1_*` keys: absent = false; an unknown `v1_*` key or a non-bool value raises."""
    unknown = sorted(k for k in temporal if str(k).startswith("v1_") and k not in V1_SWITCHES)
    if unknown:
        raise ValueError(f"unknown temporal switch(es) {unknown}; allowed {V1_SWITCHES}")
    values = {name: temporal.get(name, False) for name in V1_SWITCHES}
    for name, value in values.items():
        if not isinstance(value, bool):
            raise ValueError(f"temporal.{name} must be true or false, got {value!r}")
    return values


def selection_of(config: Mapping[str, Any]) -> str:
    """`retrieval.selection` (absent = `budget_fill`, the earlier behaviour)."""
    selection = str(config["retrieval"].get("selection", "budget_fill"))
    if selection not in SELECTIONS:
        raise ValueError(f"retrieval.selection must be one of {SELECTIONS}, got {selection!r}")
    return selection


@dataclass(frozen=True)
class TextDates:
    """T2 v2 text facts of one unit: v2 date mentions (`src.temporal.mentions.Mention`), the
    number of excluded bare-year candidates, and per sentence the entities named / the predicate."""

    mentions: tuple[Any, ...] = ()
    excluded_years: int = 0
    sentence_names: tuple[frozenset[str], ...] = ()
    sentence_predicate: tuple[bool, ...] = ()


@dataclass(frozen=True)
class Unit:
    """One retrieved chunk. `names` = which of the question's entities its body names. `v2` and
    `verified_date` are set only under `temporal.t2_rules: v2`."""

    chunk_id: str
    rank: int
    n_words: int
    has_predicate: bool = False
    names: frozenset[str] = frozenset()
    date_mentions: tuple[Any, ...] = ()
    pub_date: str = ""
    modified_date: str = ""
    url: str = ""
    verified_date: str = ""
    v2: TextDates | None = None


def entity_mode(n_entities: int, n: int, settings: TopKSettings) -> bool:
    """S2 entity mode for 1..`entity_mode_max_entities` named entities/candidates (and budget n within
    that limit); otherwise question mode."""
    limit = settings.entity_mode_max_entities
    return 1 <= n_entities <= limit and n <= limit


def match_body(record: Mapping[str, Any], text: str, prefix: str) -> str:
    """The text entity/predicate terms are tested on: the `body` without markers; older stores
    without `body` → the text minus its `prefix: ` (layout)."""
    body = record.get("body")
    if body is None:
        marker = f"{prefix}: " if prefix else ""
        body = text[len(marker):] if marker and text.startswith(marker) else text
    return _MARKER.sub(" ", str(body))


def _day(text: str) -> date | None:
    try:
        return date.fromisoformat(str(text)[:10]) if text else None
    except ValueError:
        return None


def excluded_domain(url: str, domains: Sequence[str]) -> bool:
    host = (urlsplit(url).hostname or "").casefold()
    return any(host == d.casefold() or host.endswith("." + d.casefold()) for d in domains)


def filter_page_date(unit: Unit, domains: Sequence[str]) -> date | None:
    """Page date for the T2 filter: publication, else modified; never an excluded domain."""
    if excluded_domain(unit.url, domains):
        return None
    return _day(unit.pub_date) or _day(unit.modified_date)


def t1_key(unit: Unit, domains: Sequence[str]) -> tuple[int, int, int]:
    """ stage key: (a) publication date, (b) only modified (Wikipedia revisions included),
    (c) none; newest first inside (a)/(b), then retrieval rank."""
    published = None if excluded_domain(unit.url, domains) else _day(unit.pub_date)
    if published:
        return (0, -published.toordinal(), unit.rank)
    modified = _day(unit.modified_date)
    if modified:
        return (1, -modified.toordinal(), unit.rank)
    return (2, 0, unit.rank)


@dataclass(frozen=True)
class TimeInfo:
    kept: bool
    dated: bool
    gap: int = 0  # days from the closest fitting in-text date to the target (proximity order)
    straddle: bool = False  # `v1_straddle_reserve`: every in-text mention straddles the target


def time_info(unit: Unit, target: TargetDate | date, settings: TopKSettings) -> TimeInfo:
    """Keep/reserve and dated for one unit (module docstring)."""
    start, end, direction = range_of(target)
    dates = mention_dates(unit.date_mentions, settings.mention_anchor)
    if dates:
        if direction == "within":
            inside = [d for d in dates if start <= d <= end]
            if inside:
                return TimeInfo(True, True, 0)
            both = any(d < start for d in dates) and any(d > end for d in dates)
            return TimeInfo(both, False)
        gaps = [(d - start).days for d in dates if d >= start] if direction == "after" \
            else [(end - d).days for d in dates if d <= end]
        return TimeInfo(True, True, min(gaps)) if gaps else TimeInfo(False, False)
    page = filter_page_date(unit, settings.page_date_exclude_domains)
    if page is None:
        return TimeInfo(True, False)
    fits = start <= page <= end if direction == "within" else page >= start if direction == "after" else page <= end
    return TimeInfo(fits, False)


def wrong_side(unit: Unit, target: TargetDate | date, settings: TopKSettings) -> bool:
    """The unit has in-text dates and v1 (`time_info`) sends it to the reserve."""
    return bool(mention_dates(unit.date_mentions, settings.mention_anchor)) and not time_info(unit, target, settings).kept


def mention_periods(unit: Unit, settings: TopKSettings) -> list[tuple[date, date]]:
    """`[start, end]` of the unit's in-text mentions: v2 mentions with `v1_parser_v2`, else the
    stored `date_mentions` (first day + precision → end of the period)."""
    if settings.v1_parser_v2:
        return [(m.start, m.end) for m in (unit.v2.mentions if unit.v2 else ())]
    periods = []
    for mention in unit.date_mentions:
        text, precision = (mention, "day") if isinstance(mention, str) else (mention.get("date", ""), mention.get("precision", "day"))
        start = _parse_day(text)
        if start is not None:
            periods.append((start, _period_end(start, precision)))
    return periods


def v1_page_date(unit: Unit, settings: TopKSettings) -> date | None:
    """Page date of the v1 rules: publication, else modified; `v1_page_modified_first`:
    modified, else verified, else publication. Excluded domains: none."""
    if not settings.v1_page_modified_first:
        return filter_page_date(unit, settings.page_date_exclude_domains)
    if excluded_domain(unit.url, settings.page_date_exclude_domains):
        return None
    return page_dates(_day(unit.pub_date), _day(unit.modified_date), _day(unit.verified_date))[0]


def _single_fit(day: date, start: date, end: date, direction: str) -> bool:
    return start <= day <= end if direction == "within" else day >= start if direction == "after" else day <= end


def switched_time_info(unit: Unit, target: TargetDate | date, settings: TopKSettings) -> TimeInfo:
    """`time_info` with the date switches (module docstring); equal to `time_info` with all off."""
    rng = range_of(target)
    start, end, direction = rng
    periods = mention_periods(unit, settings)
    if periods and settings.v1_straddle_reserve:
        classes = [classify_mention(a, b, rng) for a, b in periods]
        fits = [(a, b) for (a, b), c in zip(periods, classes) if c == FIT]
        if fits:
            gaps = [(end - b).days if direction == "as_of" else (a - start).days if direction == "after" else 0
                    for a, b in fits]
            info = TimeInfo(True, True, min(gaps))
        else:
            info = TimeInfo(False, False, straddle=all(c == STRADDLE for c in classes))
    elif periods:
        dates = [a if settings.mention_anchor != "end" else b for a, b in periods]
        if direction == "within":
            inside = [d for d in dates if start <= d <= end]
            both = any(d < start for d in dates) and any(d > end for d in dates)
            info = TimeInfo(True, True, 0) if inside else TimeInfo(both, False)
        else:
            gaps = [(d - start).days for d in dates if d >= start] if direction == "after" \
                else [(end - d).days for d in dates if d <= end]
            info = TimeInfo(True, True, min(gaps)) if gaps else TimeInfo(False, False)
    else:
        page = v1_page_date(unit, settings)
        info = TimeInfo(True, False) if page is None else TimeInfo(_single_fit(page, start, end, direction), False)
    if not info.kept and settings.v1_page_override and direction == "as_of":
        page = v1_page_date(unit, settings)
        if page is not None and page <= end:
            info = TimeInfo(True, info.dated, info.gap)
    return info


def fit_sentences(unit: Unit, target: TargetDate | date, settings: TopKSettings) -> frozenset[int]:
    """`v1_tiers`: sentences of the unit's v2 mentions that fit by the active comparison (period
    class with `v1_straddle_reserve`, else the single anchor day)."""
    rng = range_of(target)
    out = set()
    for m in unit.v2.mentions if unit.v2 else ():
        if settings.v1_straddle_reserve:
            fits = classify_mention(m.start, m.end, rng) == FIT
        else:
            fits = _single_fit(m.start if settings.mention_anchor != "end" else m.end, *rng)
        if fits:
            out.add(m.sentence)
    return frozenset(out)


@dataclass
class TimeView:
    """T2 view of a pool: kept units (rank order), reserve (rank order), per-unit info."""

    kept: list[Unit]
    reserve: list[Unit]
    info: dict[str, TimeInfo] = field(default_factory=dict)
    late: set[str] = field(default_factory=set)  # within-off: kept, but placed after all others

    def dated(self, unit: Unit) -> bool:
        return self.info[unit.chunk_id].dated


def t2_view(units: Sequence[Unit], target: TargetDate | date, settings: TopKSettings,
            v1_switches: bool = False) -> TimeView:
    """Apply the T2 filter (or, with `t2_filter` off, keep everything but still mark dated units).
    `v1_switches` (S2 only): use `switched_time_info` and `v1_filter_within_off`."""
    if v1_switches and settings.v1_switches:
        info = {u.chunk_id: switched_time_info(u, target, settings) for u in units}
        if settings.t2_filter and settings.v1_filter_within_off and range_of(target)[2] == "within":
            return TimeView(list(units), [], info, {u.chunk_id for u in units if not info[u.chunk_id].kept})
    else:
        info = {u.chunk_id: time_info(u, target, settings) for u in units}
    if not settings.t2_filter:
        return TimeView(list(units), [], info)
    return TimeView([u for u in units if info[u.chunk_id].kept], [u for u in units if not info[u.chunk_id].kept], info)


def claim_view(units: Sequence[Unit], target: TargetDate | date, settings: TopKSettings,
               need: frozenset[str] | None) -> tuple[TimeView, dict[str, ClaimInfo]]:
    """`t2_rules: v1_1`: the T2 view from claim-bound interval dates (`src.retrieval.topk_v1_1`):
    FIT = kept and dated, STRADDLE = kept, WRONG = reserve, UNDATED = the v1 page-date rule."""
    rng = range_of(target)
    claims = {u.chunk_id: claim_info(u, rng, need) for u in units}
    info = {}
    for u in units:
        relation = claims[u.chunk_id].relation
        if relation == FIT:
            info[u.chunk_id] = TimeInfo(True, True, claims[u.chunk_id].gap)
        elif relation in (STRADDLE, WRONG):
            info[u.chunk_id] = TimeInfo(relation == STRADDLE, False)
        else:
            page = filter_page_date(u, settings.page_date_exclude_domains)
            info[u.chunk_id] = TimeInfo(page is None or _single_fit(page, *rng), False)
    if not settings.t2_filter:
        return TimeView(list(units), [], info), claims
    return TimeView([u for u in units if info[u.chunk_id].kept],
                    [u for u in units if not info[u.chunk_id].kept], info), claims


def _claim_key(claims: Mapping[str, ClaimInfo], settings: TopKSettings) -> Callable[[Unit], tuple[int, int, int]]:
    """dated order: claim priority (same sentence before adjacent), then the v1 dated key."""
    return lambda u: (claims[u.chunk_id].priority,
                      claims[u.chunk_id].gap if settings.t2_proximity_order else 0, u.rank)


def _place_counterevidence(chosen: list[T], unit: T, k: int) -> T | None:
    """Append the counterevidence unit, or replace the last one when full; returns the replaced item."""
    if len(chosen) < k:
        chosen.append(unit)
        return None
    replaced = chosen[-1]
    chosen[-1] = unit
    return replaced


def _claim_audit(chosen: Sequence[Unit], view: TimeView, claims: Mapping[str, ClaimInfo],
                 withheld: int, counter: Unit | None, replaced: Unit | None,
                 rules: str = "v1_1") -> dict[str, Any]:
    counts = {r.upper(): 0 for r in (FIT, STRADDLE, WRONG, UNDATED)}
    for u in chosen:
        counts[claims[u.chunk_id].relation.upper()] += 1
    return {"t2_rules": rules, "t2_relation_counts": counts, "t2_wrong_withheld": withheld,
            "t2_counterevidence": counter.chunk_id if counter is not None else None,
            "t2_counterevidence_replaced": replaced.chunk_id if replaced is not None else None,
            "t2_claim_units": {u.chunk_id: claims[u.chunk_id].audit() for u in chosen}}


def _dated_key(view: TimeView, settings: TopKSettings) -> Callable[[Unit], tuple[int, int]]:
    if settings.t2_proximity_order:
        return lambda u: (view.info[u.chunk_id].gap, u.rank)
    return lambda u: (0, u.rank)


def apply_word_cap(items: Sequence[T], cap: int, words: Callable[[T], int]) -> tuple[list[T], bool]:
    """Drop the lowest-placed items while the total exceeds `cap`."""
    kept = list(items)
    hit = False
    while kept and sum(words(i) for i in kept) > cap:
        kept.pop()
        hit = True
    return kept, hit


def t2_applies(target: TargetDate | date | None) -> bool:
    """T2 date rules only for an explicit date phrase (a plain `date` counts as explicit)."""
    return target is not None and getattr(target, "source", "explicit") == "explicit"


def _t2_audit(applied: bool, target: TargetDate | date | None) -> dict[str, Any]:
    return {"t2_applied": applied, "t2_target_source": getattr(target, "source", "explicit")}


def _ordered(units: Sequence[Unit], condition: str, settings: TopKSettings) -> list[Unit]:
    if condition == "T1":
        return sorted(units, key=lambda u: t1_key(u, settings.page_date_exclude_domains))
    return sorted(units, key=lambda u: u.rank)


def s1_select(
    units: Sequence[Unit], condition: str, settings: TopKSettings, target: TargetDate | date | None = None,
    entities: Sequence[str] = (), claim_question: bool = False,
) -> tuple[list[Unit], dict[str, Any]]:
    """S1 ((3)): `k_total` units from the question pool, date rules only.
    `entities` / `claim_question` are read only under `t2_rules: v1_1` (claim binding and the
    counterevidence switch); retrieval and the dated/undated split stay v1."""
    k = settings.k_total
    pool = sorted(units, key=lambda u: u.rank)
    if condition in ("none", "T0"):
        return pool[:k], {"source_counts": {"rank": min(k, len(pool))}}
    if condition == "T1":
        return _ordered(pool, "T1", settings)[:k], {"source_counts": {"t1_stages": min(k, len(pool))}}
    if condition != "T2":
        raise ValueError(f"unknown condition {condition!r}")
    if target is None:
        raise ValueError("T2 needs a target date")
    if not t2_applies(target):
        return pool[:k], {"source_counts": {"rank": min(k, len(pool))}, **_t2_audit(False, target)}
    claims: dict[str, ClaimInfo] = {}
    if settings.t2_rules == "v1_1" or settings.t2_claim_binding:
        view, claims = claim_view(pool, target, settings, frozenset(entities) or None)
        dated_key: Callable[[Unit], tuple[int, ...]] = _claim_key(claims, settings)
    else:
        view = t2_view(pool, target, settings)
        dated_key = _dated_key(view, settings)
    dated = sorted([u for u in view.kept if view.dated(u)], key=dated_key)
    undated = [u for u in view.kept if not view.dated(u)]
    take_dated = min(settings.s1_t2_dated_max, len(dated), k)
    take_undated = min(k - take_dated, len(undated))
    take_dated = min(len(dated), k - take_undated)  # a short undated side is filled with dated units
    chosen = dated[:take_dated] + undated[:take_undated]
    if not settings.t2_proximity_order:
        chosen.sort(key=lambda u: u.rank)  # the filter never changes the retrieval ranking
    if claims and (settings.t2_rules == "v1_1" or settings.t2_withhold_wrong_side):
        reserve = [u for u in view.reserve if claims[u.chunk_id].relation != WRONG][: k - len(chosen)]
    elif settings.t2_withhold_wrong_side:  # The same policy on v1 dates
        wrong = [u for u in view.reserve if wrong_side(u, target, settings)]
        reserve = [u for u in view.reserve if u not in wrong][: k - len(chosen)]
    else:
        reserve = view.reserve[: k - len(chosen)]
    audit = {
        "t2_kept": len(view.kept), "t2_reserve": len(view.reserve), "t2_dated_kept": len(dated),
        "dated_picks": take_dated, "undated_picks": take_undated, "reserve_fills": len(reserve),
        **_t2_audit(True, target),
    }
    if not claims:
        if settings.t2_withhold_wrong_side:
            audit.update({"t2_withhold_wrong_side": True, "t2_wrong_withheld": len(wrong)})
        return chosen + reserve, audit
    out = chosen + reserve
    counter = replaced = None
    if settings.t2_v1_1_counterevidence and claim_question:
        counter = counterevidence(pool, claims, range_of(target))
        if counter is not None and counter in out:
            counter = None  # already selected (filter off)
        if counter is not None:
            replaced = _place_counterevidence(out, counter, k)
    withheld = sum(claims[u.chunk_id].relation == WRONG and u not in out for u in pool)
    audit.update(_claim_audit(out, view, claims, withheld, counter, replaced,
                              "v1_1" if settings.t2_rules == "v1_1" else "v1_claim_binding"))
    if settings.t2_withhold_wrong_side:
        audit["t2_withhold_wrong_side"] = True
    return out, audit


def s2_select(
    units: Sequence[Unit],
    entities: Sequence[str],
    n: int,
    condition: str,
    settings: TopKSettings,
    target: TargetDate | date | None = None,
    entity_pools: Mapping[str, Sequence[Unit]] | None = None,
    claim_question: bool = False,
) -> tuple[list[tuple[Unit, str]], dict[str, Any]]:
    """S2. `entities` non-empty = entity mode (alphabetical, round-robin or block
    order), empty = question mode. Returns (unit, source) pairs in evidence order; source =
    `entity:<name>`, `entity:<name>:dated`, `normal` or `reserve`. T2 with a non-explicit target = T0. `entity_pools` (`s2_entity_pools: separate`, entity mode only): entity → that entity's
    own pool (own ranks); `units` is then the question pool. A unit is identified by its chunk id.
    `claim_question` is read only under `t2_rules: v1_1` (counterevidence switch)."""
    if condition not in ("T0", "T1", "T2"):
        raise ValueError(f"unknown condition {condition!r}")
    if condition == "T2" and target is None:
        raise ValueError("T2 needs a target date")
    if entity_pools is not None and not entities:
        raise ValueError("separate entity pools need entity mode")
    requested_t2 = condition == "T2"
    applied = requested_t2 and t2_applies(target)
    if requested_t2 and not applied:
        condition = "T0"
    if applied and settings.t2_rules == "v2":
        from src.retrieval.topk_v2 import select_v2

        assert target is not None
        chosen_v2, audit_v2 = select_v2(units, entities, n, settings, target, entity_pools)
        return chosen_v2, {**audit_v2, **_t2_audit(True, target)}
    temporal = applied
    switches = settings.v1_switches if temporal else ()  # Only S2-T2 with an explicit target
    tiers_on, half_on = "v1_tiers" in switches, "v1_normal_half" in switches
    claim = temporal and (settings.t2_rules == "v1_1" or settings.t2_claim_binding)
    withhold = temporal and settings.t2_withhold_wrong_side
    claims: dict[str, ClaimInfo] = {}
    need_all = frozenset(entities) or None

    def view_of(units_: Sequence[Unit]) -> tuple[TimeView, dict[str, int]]:
        """T2 view (or everything kept) and the score order (rank or T1 stages) of one pool."""
        ranked = sorted(units_, key=lambda u: u.rank)
        if claim:
            pool_view, pool_claims = claim_view(ranked, target, settings, need_all)
            claims.update(pool_claims)
        else:
            pool_view = t2_view(ranked, target, settings, v1_switches=True) if temporal else TimeView(list(ranked), [], {})
        return pool_view, {u.chunk_id: i for i, u in enumerate(_ordered(ranked, condition, settings))}

    view, stage = view_of(units)
    separate = entity_pools is not None
    own_views = {e: view_of(entity_pools[e]) for e in entity_pools} if entity_pools is not None else {}
    info = dict(view.info)
    late = set(view.late)
    for own_view, _ in own_views.values():
        info.update(own_view.info)
        late |= own_view.late
    all_view = TimeView([], [], info)
    dated_key: Callable[[Unit], tuple[int, ...]] = _dated_key(all_view, settings) if temporal else (lambda u: (0, u.rank))
    entity_claims: dict[tuple[str, str], ClaimInfo] = {}
    if claim:
        dated_key = _claim_key(claims, settings)

    def entity_claim(u: Unit, entity: str) -> ClaimInfo:
        """The claim facts of `u` bound to one entity (its dated slots)."""
        if (u.chunk_id, entity) not in entity_claims:
            entity_claims[(u.chunk_id, entity)] = claim_info(u, range_of(target), frozenset({entity}))
        return entity_claims[(u.chunk_id, entity)]

    chosen: list[tuple[Unit, str]] = []
    taken: set[str] = set()

    def take(unit: Unit, source: str) -> None:
        chosen.append((unit, source))
        taken.add(unit.chunk_id)

    def left(pool_units: Sequence[Unit]) -> list[Unit]:
        return [u for u in pool_units if u.chunk_id not in taken]

    by_entity = bool(entities)
    fit_sents: dict[str, frozenset[int]] = {}
    page_fit: dict[str, bool] = {}
    if tiers_on:
        assert target is not None
        t_start, t_end, t_dir = range_of(target)
        for own_view, _ in [(view, None), *own_views.values()]:
            for u in [*own_view.kept, *own_view.reserve]:
                fit_sents[u.chunk_id] = fit_sentences(u, target, settings)
                page = v1_page_date(u, settings)
                page_fit[u.chunk_id] = page is not None and _single_fit(page, t_start, t_end, t_dir)

    def v2_tier(u: Unit, entity: str | None) -> int:
        """`v1_tiers`: tier 1–9 on the v1 dated/keep decision (module docstring)."""
        names = u.v2.sentence_names if u.v2 else ()
        preds = u.v2.sentence_predicate if u.v2 else ()
        if not by_entity:
            e, e_s = False, (lambda i: False)
        elif entity is None:
            e, e_s = bool(u.names), (lambda i: i < len(names) and bool(names[i]))
        else:
            e, e_s = entity in u.names, (lambda i: i < len(names) and entity in names[i])
        p, p_s = u.has_predicate, (lambda i: i < len(preds) and preds[i])
        dated, pfit = info[u.chunk_id].dated, page_fit[u.chunk_id]
        sents = fit_sents[u.chunk_id] if dated else frozenset()
        if any(e_s(i) and p_s(i) for i in sents):
            return 1
        if any(e_s(i) or p_s(i) for i in sents):
            return 2
        if dated and e and p:
            return 3
        if dated and (e or p):
            return 4
        if pfit and e and p:
            return 5
        if pfit and (e or p):
            return 6
        if not mention_periods(u, settings) and v1_page_date(u, settings) is None and (e or p):
            return 7
        return 8 if dated or pfit else 9

    def tier_key(u: Unit, entity: str | None, score: int) -> tuple[int, int, int]:
        t = v2_tier(u, entity)
        gap = info[u.chunk_id].gap if settings.t2_proximity_order and t <= 4 else 0
        return t, gap, score

    def late_key(u: Unit) -> tuple[int, int]:
        return (0 if info[u.chunk_id].straddle else 1), u.rank
    entity_part = min(settings.k_per_entity * max(1, n), settings.k_entity_max, settings.k_total) if by_entity else 0
    order = sorted(dict.fromkeys(entities), key=lambda e: (e.casefold(), e))
    per_entity = {e: 0 for e in order}
    own_name = {e: 0 for e in order}
    dated_picks = {e: 0 for e in order}

    def pick(entity: str) -> tuple[Unit, bool] | None:
        # merged / none: the one pool; separate: only this entity's own pool, its own score order.
        pool_view, score = own_views[entity] if separate else (view, stage)
        remaining = left(pool_view.kept)
        own = [u for u in remaining if entity in u.names]
        if claim and dated_picks[entity] < settings.s2_time_slots_per_entity:
            fits = [u for u in own if entity_claim(u, entity).relation == FIT]
            key = _claim_key({u.chunk_id: entity_claim(u, entity) for u in fits}, settings)
            for group in ([u for u in fits if u.has_predicate], fits):
                if group:
                    return min(group, key=key), True
        elif temporal and dated_picks[entity] < settings.s2_time_slots_per_entity:
            if tiers_on:
                group = [u for u in own if all_view.dated(u)]
                if group:
                    return min(group, key=lambda u: (v2_tier(u, entity), *dated_key(u))), True
            for group in ([u for u in own if all_view.dated(u) and u.has_predicate],
                          [u for u in own if all_view.dated(u)]):
                if group:
                    return sorted(group, key=dated_key)[0], True
        ladder = (
            [u for u in own if u.has_predicate],
            own,
            [u for u in remaining if u.has_predicate and not u.names],
            [u for u in remaining if not u.names and not u.has_predicate],
        )
        for group in ladder:
            if group:
                if late or tiers_on:
                    # Within-off units last inside each ladder group; tiers order the others.
                    return min(group, key=lambda u: (1, *late_key(u)) if u.chunk_id in late else
                               (0, *(tier_key(u, entity, score[u.chunk_id]) if tiers_on else (score[u.chunk_id],)))), False
                return sorted(group, key=lambda u: score[u.chunk_id])[0], False
        return None

    def entity_take(entity: str) -> bool:
        found = pick(entity)
        if found is None:
            return False
        unit, is_dated = found
        take(unit, f"entity:{entity}" + (":dated" if is_dated else ""))
        per_entity[entity] += 1
        own_name[entity] += entity in unit.names
        dated_picks[entity] += is_dated
        return True

    passes = 0
    if by_entity and settings.s2_entity_order == "block":
        passes = 1 if order and entity_part else 0  # one pass: each entity takes all its picks in turn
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

    def named(u: Unit) -> bool:
        return bool(u.names) if by_entity else True  # question mode: entity terms = none

    def tier(u: Unit) -> int:
        e, p = named(u), u.has_predicate
        if temporal and not by_entity:
            # question mode never puts "dated only" above the predicate.
            return 0 if p and all_view.dated(u) else 1 if p else 2
        if temporal:
            d = all_view.dated(u)
            return 0 if e and p and d else 1 if e and d else 2 if e and p else 3 if e else 4 if p else 5
        return 0 if e and p else 1 if e else 2 if p else 3

    def dated_tier(t: int) -> bool:
        return t == 0 if not by_entity else t <= 1

    def normal_key(u: Unit) -> tuple[int, int, int]:
        if u.chunk_id in late:
            return (100, *late_key(u))
        if tiers_on:
            return tier_key(u, None, stage[u.chunk_id])
        t = tier(u)
        if temporal and dated_tier(t):
            return (t, *dated_key(u))
        return (t, 0, stage[u.chunk_id])

    def t0_key(u: Unit) -> tuple[int, int]:
        e, p = named(u), u.has_predicate
        return (0 if e and p else 1 if e else 2 if p else 3), u.rank

    entity_taken = len(chosen)
    room = settings.k_total - len(chosen)
    for unit in sorted(left(view.kept), key=normal_key)[: math.ceil(room / 2) if half_on else room]:
        take(unit, "normal")
    split = {"t2": len(chosen) - entity_taken, "t0": 0}
    if half_on:  # The rest by the T0 order on the whole question pool (kept and reserve)
        for unit in sorted(left([*view.kept, *view.reserve]), key=t0_key)[: settings.k_total - len(chosen)]:
            take(unit, "normal:t0")
        split["t0"] = len(chosen) - entity_taken - split["t2"]
    for entity in order if separate else ():
        # separate: still short → the entity pools' leftovers (alphabetical, own rank).
        for unit in left(own_views[entity][0].kept)[: settings.k_total - len(chosen)]:
            take(unit, "normal")
    normal = len(chosen) - entity_taken
    reserves = [view.reserve] + [own_views[e][0].reserve for e in order if separate]
    if "v1_straddle_reserve" in switches:  # straddle group first, pool order inside
        flat = list({u.chunk_id: u for pool_reserve in reserves for u in pool_reserve}.values())
        reserves = [[u for u in flat if info[u.chunk_id].straddle], [u for u in flat if not info[u.chunk_id].straddle]]
    reserve: list[Unit] = []
    for pool_reserve in reserves:
        for unit in pool_reserve:
            if claim and (settings.t2_rules == "v1_1" or withhold) and claims[unit.chunk_id].relation == WRONG:
                continue  # No forced fill with wrong-side evidence
            if withhold and wrong_side(unit, target, settings):
                continue  # The same policy on v1 dates
            if len(chosen) < settings.k_total and unit.chunk_id not in taken:
                take(unit, "reserve")
                reserve.append(unit)
    claim_extra: dict[str, Any] = {}
    if claim:
        pools = [view, *(ov for ov, _ in own_views.values())]
        every = list({u.chunk_id: u for v in pools for u in [*v.kept, *v.reserve]}.values())
        counter = replaced = None
        if settings.t2_v1_1_counterevidence and claim_question:
            counter = counterevidence(every, claims, range_of(target))
            if counter is not None and counter.chunk_id in taken:
                counter = None
            if counter is not None:
                placed = _place_counterevidence(chosen, (counter, "counterevidence"), settings.k_total)
                replaced = placed[0] if placed is not None else None
                taken.add(counter.chunk_id)
        wrong = {u.chunk_id for u in every if claims[u.chunk_id].relation == WRONG}
        withheld = len(wrong - {u.chunk_id for u, _ in chosen})
        claim_extra = _claim_audit([u for u, _ in chosen], all_view, claims, withheld, counter, replaced,
                                   "v1_1" if settings.t2_rules == "v1_1" else "v1_claim_binding")
    audit = {
        "selection_mode": "entity" if by_entity else "question",
        "k_total": settings.k_total,
        "entity_part": entity_part,
        "entity_passes": passes,
        "units_per_entity": per_entity,
        "own_name_units": own_name,
        "s2_entity_pools": settings.s2_entity_pools if by_entity else None,
        "s2_entity_order": settings.s2_entity_order if by_entity else None,
        "dated_picks": sum(dated_picks.values()),
        "dated_picks_per_entity": dated_picks if temporal else {},
        "normal_slots": normal,
        "reserve_fills": len(reserve),
    }
    if requested_t2:
        audit.update(_t2_audit(applied, target))
    if temporal:
        kept = {u.chunk_id for v in [view, *(ov for ov, _ in own_views.values())] for u in v.kept}
        held = {u.chunk_id for v in [view, *(ov for ov, _ in own_views.values())] for u in v.reserve}
        audit.update({"t2_kept": len(kept), "t2_reserve": len(held),
                      "t2_dated_kept": sum(info[c].dated for c in kept)})
    audit.update(claim_extra)
    if withhold:
        chosen_ids = {u.chunk_id for u, _ in chosen}
        held_units = {u.chunk_id: u for v in [view, *(ov for ov, _ in own_views.values())] for u in v.reserve}
        audit.update({"t2_withhold_wrong_side": True, "t2_wrong_withheld": sum(
            wrong_side(u, target, settings) for c, u in held_units.items() if c not in chosen_ids)})
    if switches:
        audit["t2_v1_switches"] = list(switches)
        if "v1_straddle_reserve" in switches:
            straddle = sum(info[c].straddle for c in held | late)
            audit["t2_reserve_split"] = {"straddle": straddle, "wrong": len(held | late) - straddle}
        if late:
            audit["t2_within_late"] = len(late)
        if half_on:
            audit["normal_split"] = split
    return chosen, audit
