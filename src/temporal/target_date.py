"""Target date and direction of a question (proposal §6.8.1).

Input is the question text only (no gold, no question id). The first date phrase gives a
`TargetDate` with the target `value` (used by the KG lookup, S3 T2) and the range
`(start, end, direction)` used by T2 re-ranking:

| Wording | value | direction | T2 favours |
|---|---|---|---|
| as of / by / by the end of / until / till / through / up to / at the end of / on <period> | last day | `as_of` | dated ≤ end |
| in <day / month / year> | last day | `as_of` | dated ≤ end |
| before / prior to <period> | day before the period | `as_of` | dated ≤ end |
| after <period> (and since, `temporal.since_inclusive` off) | day after the period | `after` | dated ≥ start |
| since <period> (`temporal.since_inclusive` on) | first day of the period | `after` | dated ≥ start |
| in <decade / century>, of / during <period> | last day | `within` | dated inside [start, end] |

("as of February 2023" = 2023-02-28, "before 1980" = 1979-12-31, "after 2010" / "since 2010" =
2011-01-01 per the label-definition table, "in the 17th century" = [1601-01-01, 1700-12-31].
With `temporal.since_inclusive` (amends the "since" row) "since 2020" =
2020-01-01 and "since March 2019" = 2019-03-01; "after" is unchanged.)
For `as_of`, start = end = value; for `after`, start = end = value; for `within` the range is the
period. No date phrase → the reference date (`temporal.reference_date`) as `as_of`, source
`reference`. A bare year without a preposition is not a target date; a bare year followed by a
unit word ("in 2000 km") is not a date. Several phrases that resolve to different dates
are flagged `ambiguous`; the first phrase is used. "between" and "early/late <year>"
are not parsed.

Option (switch `temporal.parse_following_between`, default off = the above): "following
<period>" = `after` (day after the period) and "between <A> and <B>" = `within [A.start, B.end]`
(rule `between_<precision of A>`). The parser is shared by S1, S2 and S3, so the switch changes all
three for such questions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Mapping

from src.corpus.build import DATE_UNIT_WORDS

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9,
    "sept": 9, "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
# Preposition → rule name. "in" is `end` for a day/month/year, `within` for a
# decade/century (label definitions, "Direction for T2").
PREPOSITIONS = {
    "as of": "end", "by the end of": "end", "by end of": "end", "by": "end", "in": "end",
    "until": "end", "till": "end", "through": "end",
    "up to": "end", "at the end of": "end", "on": "end",
    "before": "before", "prior to": "before",
    "after": "after", "since": "since",
    "during": "within", "of": "within",
}
DIRECTIONS = ("as_of", "after", "within")
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_PREP = "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in sorted(PREPOSITIONS, key=len, reverse=True))
_YEAR = r"(?P<{0}>[12]\d{{3}})"
_UNIT = "|".join(re.escape(w) for w in sorted(set(DATE_UNIT_WORDS), key=len, reverse=True))


def _date_pattern(suffix: str = "") -> str:
    """The date expression; `suffix` renames the groups so two dates fit in one pattern (between)."""
    s = suffix
    year = r"(?P<{0}" + s + r">[12]\d{{3}})"
    return (
        rf"(?:(?P<cn{s}>\d{{1,2}})(?:st|nd|rd|th)\s+century"                           # 17th century
        rf"|(?P<dy{s}>[12]\d{{2}}0)s"                                                     # 1990s
        rf"|(?P<iy{s}>[12]\d{{3}})-(?P<im{s}>\d{{2}})(?:-(?P<id{s}>\d{{2}}))?"          # 2023-02 / 2023-02-15
        rf"|(?P<d1{s}>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<m1{s}>{_MONTH})\.?,?\s+{year.format('y1')}"  # 15 February 2023
        rf"|(?P<m2{s}>{_MONTH})\.?\s+(?P<d2{s}>\d{{1,2}})(?:st|nd|rd|th)?,?\s+{year.format('y2')}"  # February 15, 2023
        rf"|(?P<m3{s}>{_MONTH})\.?,?\s+{year.format('y3')}"                               # February 2023
        rf"|{year.format('y4')}(?!\s+(?:{_UNIT})\b))"                                     # 2023 (not "2000 km")
    )


_DATE = _date_pattern()
_PHRASE = re.compile(rf"\b(?P<prep>{_PREP})\s+(?:the\s+)?{_DATE}(?![\d-])", re.IGNORECASE)
# (`temporal.parse_following_between`): "following <period>" and "between <A> and <B>".
_PREP_V2 = _PREP + r"|following"
_PHRASE_V2 = re.compile(rf"\b(?P<prep>{_PREP_V2})\s+(?:the\s+)?{_DATE}(?![\d-])", re.IGNORECASE)
_BETWEEN = re.compile(rf"\bbetween\s+(?:the\s+)?{_date_pattern('_a')}\s+and\s+(?:the\s+)?{_date_pattern('_b')}(?![\d-])",
                      re.IGNORECASE)


@dataclass(frozen=True)
class TargetDate:
    """Resolved target. `source` = `explicit` (a date phrase) or `reference`; `value` =
    target date; `(start, end, direction)` = range for T2 (see module docstring)."""

    value: date
    source: str
    phrase: str = ""
    rule: str = ""
    ambiguous: bool = False
    candidates: tuple[date, ...] = field(default=())
    start: date | None = None
    end: date | None = None
    direction: str = "as_of"

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise ValueError(f"unknown target direction {self.direction!r}; expected one of {DIRECTIONS}")
        if self.start is None:
            object.__setattr__(self, "start", self.value)
        if self.end is None:
            object.__setattr__(self, "end", self.value)

    @property
    def range(self) -> tuple[date, date, str]:
        """`(start, end, direction)`."""
        return self.start, self.end, self.direction


def _month_end(year: int, month: int) -> date:
    return date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)


def _period(match: re.Match[str], suffix: str = "") -> tuple[date, date, str]:
    """(first day, last day, precision) of the date expression in `match` (groups named with `suffix`)."""
    g = {name[: len(name) - len(suffix)] if suffix else name: value for name, value in match.groupdict().items()
         if not suffix or name.endswith(suffix)}
    if g["cn"]:  # the n-th century = years (n-1)·100+1 … n·100
        n = int(g["cn"])
        if n < 1:
            raise ValueError("century 0")
        return date(100 * (n - 1) + 1, 1, 1), date(100 * n, 12, 31), "century"
    if g["dy"]:
        year = int(g["dy"])
        return date(year, 1, 1), date(year + 9, 12, 31), "decade"
    if g["iy"]:
        year, month = int(g["iy"]), int(g["im"])
        if g["id"]:
            day = date(year, month, int(g["id"]))
            return day, day, "day"
        return date(year, month, 1), _month_end(year, month), "month"
    for d, m, y in (("d1", "m1", "y1"), ("d2", "m2", "y2")):
        if g[y]:
            day = date(int(g[y]), MONTHS[g[m].lower()], int(g[d]))
            return day, day, "day"
    if g["y3"]:
        year, month = int(g["y3"]), MONTHS[g["m3"].lower()]
        return date(year, month, 1), _month_end(year, month), "month"
    year = int(g["y4"])
    return date(year, 1, 1), date(year, 12, 31), "year"


def _resolve(match: re.Match[str], since_inclusive: bool = False) -> tuple[date, date, date, str, str]:
    """(value, start, end, direction, rule name) of one date phrase. `since_inclusive`
    (`temporal.since_inclusive`): "since" starts on the first day of the period."""
    first, last, precision = _period(match)
    prep = " ".join(match.group("prep").lower().split())
    rule = "after" if prep == "following" else PREPOSITIONS[prep]
    if rule == "since":
        if since_inclusive:
            return first, first, first, "after", f"since_{precision}"
        rule = "after"
    if rule == "end" and prep == "in" and precision in ("decade", "century"):
        rule = "within"
    if rule == "before":
        value = first - timedelta(days=1)
        return value, value, value, "as_of", f"before_{precision}"
    if rule == "after":
        value = last + timedelta(days=1)
        return value, value, value, "after", f"after_{precision}"
    if rule == "within":
        return last, first, last, "within", f"within_{precision}"
    return last, last, last, "as_of", "exact_day" if precision == "day" else f"end_of_{precision}"


def reference_date(settings: Mapping[str, Any]) -> date:
    """ reference date from `temporal.reference_date` (a date or an ISO string)."""
    value = settings["reference_date"]
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def resolve_target_date(question_text: str, settings: Mapping[str, Any]) -> TargetDate:
    """Target date for one question: the first date phrase, else the reference date.
    `settings` = the `temporal:` block of config.yaml."""
    since_inclusive = bool(settings.get("since_inclusive", False))
    found: list[tuple[int, tuple[date, date, date, str, str], str]] = []
    spans: list[tuple[int, int]] = []
    if settings.get("parse_following_between", False):
        for match in _BETWEEN.finditer(question_text):
            try:
                (first, _, p_a), (_, last, _) = _period(match, "_a"), _period(match, "_b")
            except ValueError:
                continue
            if first > last:
                continue
            spans.append(match.span())
            found.append((match.start(), (last, first, last, "within", f"between_{p_a}"), match.group(0)))
    pattern = _PHRASE_V2 if settings.get("parse_following_between", False) else _PHRASE
    for match in pattern.finditer(question_text):
        if any(a <= match.start() < b for a, b in spans):
            continue  # already read as part of a "between" phrase
        try:
            parts = _resolve(match, since_inclusive)
        except ValueError:  # impossible calendar date, e.g. "31 February 2023"
            continue
        found.append((match.start(), parts, match.group(0)))
    resolved = [(parts, phrase) for _, parts, phrase in sorted(found, key=lambda f: f[0])]
    if not resolved:
        return TargetDate(reference_date(settings), "reference", rule="d29_reference")
    (value, start, end, direction, rule), phrase = resolved[0]
    candidates = tuple(dict.fromkeys(parts[0] for parts, _ in resolved))
    return TargetDate(value, "explicit", phrase, rule, len(candidates) > 1, candidates,
                      start=start, end=end, direction=direction)


def target_range(question_text: str, settings: Mapping[str, Any]) -> tuple[date, date, str]:
    """`(start, end, direction)` of a question; see `resolve_target_date`."""
    return resolve_target_date(question_text, settings).range
