"""T2 rules v2: date mentions as periods, sentences, mention and page-date classes.

Used only by S2 under `temporal.t2_rules: v2`; the stored chunk `date_mentions` are not read or
changed (no corpus rebuild). The input is the chunk body without `[Title: …]` / `[Section: …]`
markers (`src.retrieval.topk.match_body`), the same text the entity and predicate terms are
matched on, so names, predicates and dates come from one text; the prefix is never read.

**Mentions** (`extract_mentions_v2`); each is a period `[start, end]` with a precision
and the index of its sentence. Forms, case-insensitive: ISO `2003-08-15` / `2003-08`;
`15 August 2003`, `15th August, 2003`; `August 15, 2003`, `Aug. 15 2003`; `August 2003`,
`August, 2003`, `Aug. 2003`, `Sept 2003`; a bare year; a decade `1860s` / `1860's` (10 years,
`XX00s` = 100 years); `17th century`; a year range `1787–1851` / `1610-1612` gives both years.
Bare years only inside `[t2_year_min, t2_year_max]` (config, 1601–2050). Generic exclusions of a
bare year (no catalogue lists): (a) followed by a unit word (`DATE_UNIT_WORDS`) or `%` / `°`;
(b) directly after an upper-case code of 1–6 letters/digits plus a space or hyphen (`NGC 1700`,
`HD 1835`, `TOI-1806`, `1E 1841`) — the English words `A` / `I` and the era markers `AD` / `CE`
are not codes; (c) part of a hyphen/plus identifier with digits on the other side (`1841-045`,
`+1655`), except a year range of two in-range years; (d) after `No.`, `#` or `=`. A year after `:`
is kept, also in table cells (fix at merge: `Discovered: 1610` is a real date).

**Sentences** (`sentence_spans`): a new line always ends a sentence; inside a line, `.` / `!` / `?`
followed by a space and an upper-case letter or `[` ends one, except after a common abbreviation
(`Aug.`, `Sept.`, `Dr.`, `St.`, `et al.`, `e.g.`, `i.e.`, `ca.`, `approx.`, `No.`, …) or a single
capital letter. A `|` table row is one sentence: no split between the first and the last `|` of a line.

**Mention class** (`classify_mention`), target from `range_of`:
`as_of T` fit `end <= T`, straddle `start <= T < end`, wrong `start > T`; `after L` fit
`start >= L`, straddle `start < L <= end`, wrong `end < L`; `within [S, E]` fit inside, wrong
outside, else straddle.

**Page date** (`page_dates`, `classify_page`): page = modified (or verified) date, else
publication date; pub = publication date, else page; Wikipedia / `page_date_exclude_domains` → none.
`as_of T`: fit `page <= T`, straddle `pub <= T < page`, wrong `pub > T`. `after L`: fit `page >= L`,
wrong `page < L`. `within [S, E]`: fit `S <= page <= E`, wrong `page < S or pub > E`, straddle
`pub <= E < page`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from src.corpus.build import DATE_UNIT_WORDS
from src.temporal.target_date import MONTHS

FIT, STRADDLE, WRONG = "fit", "straddle", "wrong"
YEAR_MIN, YEAR_MAX = 1601, 2050  # ; config `temporal.t2_year_min` / `t2_year_max`
ABBREVIATIONS = (
    "aug.", "sept.", "dr.", "st.", "et al.", "e.g.", "i.e.", "ca.", "approx.", "no.", "nos.", "mr.", "mrs.",
    "ms.", "prof.", "fig.", "figs.", "eq.", "ref.", "vol.", "vs.", "cf.", "jan.", "feb.", "mar.", "apr.",
    "jun.", "jul.", "sep.", "oct.", "nov.", "dec.",
)
NOT_CODES = frozenset({"A", "I", "AD", "CE"})  # English words / era markers, not catalogue codes

_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_UNIT = "|".join(re.escape(w) for w in sorted(set(DATE_UNIT_WORDS), key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th)"
_MENTION = re.compile(
    r"(?<![\w.])(?:"
    rf"(?P<cn>\d{{1,2}}){_ORD}\s+century"                                                   # 17th century
    r"|(?P<dy>[12]\d{2}0)(?:'|’)?s(?!\w)"                                                  # 1860s / 1860's
    r"|(?P<ra>\d{4})\s*[-–—]\s*(?P<rb>\d{4})(?![\w\-–+])"                                   # 1787–1851
    r"|(?P<iy>\d{4})-(?P<im>\d{2})(?:-(?P<id>\d{2}))?(?![\d\-])"                            # 2003-08(-15)
    rf"|(?P<d1>\d{{1,2}}){_ORD}?\s+(?P<m1>{_MONTH})\.?,?\s+(?P<y1>\d{{4}})(?!\d)"            # 15 August 2003
    rf"|(?P<m2>{_MONTH})\.?\s+(?P<d2>\d{{1,2}}){_ORD}?,?\s+(?P<y2>\d{{4}})(?!\d)"            # August 15, 2003
    rf"|(?P<m3>{_MONTH})\.?,?\s+(?P<y3>\d{{4}})(?!\d)"                                       # August 2003
    r"|(?P<y4>\d{4})(?![\w]|[.,]\d)"                                                        # bare year
    r")",
    re.IGNORECASE,
)
_UNIT_AFTER = re.compile(rf"\s*(?:%|°)|\s+(?:{_UNIT})(?![\w-])", re.IGNORECASE)
_CODE_BEFORE = re.compile(r"(?<![\w-])([A-Z0-9]{1,6})[ -]$")
_IDENT_BEFORE = re.compile(r"(?:\d[-–+]|\+)$")
_IDENT_AFTER = re.compile(r"[-–+]\d")
_MARK_BEFORE = re.compile(r"(?:\bNo\.?|#|=)\s*$")
_COLON_BEFORE = re.compile(r":\s?$")
_COLUMN_BEFORE = re.compile(r"\bColumn \d+:\s?$")
_SENTENCE_END = re.compile(r"[.!?](?=\s+[A-Z\[])")


@dataclass(frozen=True)
class Mention:
    """One date expression: its period `[start, end]`, precision and sentence index."""

    start: date
    end: date
    precision: str
    sentence: int


def _month_end(year: int, month: int) -> date:
    return date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """`(start, end)` character spans of the sentences of `text` (module docstring)."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for line in text.split("\n"):
        line_start, line_end = pos, pos + len(line)
        pos = line_end + 1
        first_bar, last_bar = line.find("|"), line.rfind("|")
        start = 0
        for match in _SENTENCE_END.finditer(line):
            cut = match.end()
            if first_bar != -1 and first_bar < cut <= last_bar:
                continue  # inside a table row
            head = line[start:cut].casefold()
            if any(head.endswith(a) and (len(head) == len(a) or not head[-len(a) - 1].isalnum())
                   for a in ABBREVIATIONS):
                continue
            if re.search(r"(?:^|[^\w])[A-Z]\.$", line[start:cut]):
                continue  # single capital letter + "." (an initial)
            spans.append((line_start + start, line_start + cut))
            start = cut
        if line[start:].strip() or start == 0:
            spans.append((line_start + start, line_end))
    return [s for s in spans if text[s[0]:s[1]].strip()] or [(0, len(text))]


def sentences(text: str) -> list[str]:
    """The sentence texts of `text`, in order."""
    return [text[a:b] for a, b in sentence_spans(text)]


def _table_cell(text: str, pos: int) -> bool:
    line_start = text.rfind("\n", 0, pos) + 1
    line_end = text.find("\n", pos)
    line = text[line_start: len(text) if line_end == -1 else line_end]
    return " | " in line or bool(_COLUMN_BEFORE.search(text[line_start:pos]))


def _bare_year_excluded(text: str, start: int, end: int) -> bool:
    """Generic exclusions (a)–(d) of a bare year at `text[start:end]` (module docstring)."""
    before, after = text[max(0, start - 12):start], text[end:end + 30]
    if _UNIT_AFTER.match(after):
        return True                                                           # (a) unit word, % or °
    code = _CODE_BEFORE.search(before)
    if code and re.search(r"[A-Z]", code.group(1)) and code.group(1) not in NOT_CODES:
        return True                                                           # (b) NGC 1700, TOI-1806
    if _IDENT_BEFORE.search(before) or _IDENT_AFTER.match(after):
        return True                                                           # (c) 1841-045, +1655
    if _MARK_BEFORE.search(before):
        return True                                                           # (d) No. 1848, #1848, =1848
    return False  # fix: no colon/table-cell exclusion, it dropped real dates ("Discovered: 1610" in tables)


def scan_mentions(body: str, year_min: int = YEAR_MIN, year_max: int = YEAR_MAX) -> tuple[list[Mention], int]:
    """(mentions, number of in-range bare-year candidates excluded by (a)–(d))."""
    spans = sentence_spans(body)

    def sentence_of(pos: int) -> int:
        for i, (a, b) in enumerate(spans):
            if a <= pos < b:
                return i
        return max(0, len(spans) - 1)

    found: list[Mention] = []
    excluded = 0
    for match in _MENTION.finditer(body):
        g = match.groupdict()
        s = sentence_of(match.start())
        try:
            if g["cn"]:
                n = int(g["cn"])
                if n < 1:
                    continue
                found.append(Mention(date(100 * (n - 1) + 1, 1, 1), date(100 * n, 12, 31), "century", s))
            elif g["dy"]:
                year = int(g["dy"])
                span = 100 if year % 100 == 0 else 10
                found.append(Mention(date(year, 1, 1), date(year + span - 1, 12, 31),
                                     "century" if span == 100 else "decade", s))
            elif g["ra"]:
                years = [int(g["ra"]), int(g["rb"])]
                if all(year_min <= y <= year_max for y in years):
                    found += [Mention(date(y, 1, 1), date(y, 12, 31), "year", s) for y in years]
                elif any(year_min <= y <= year_max for y in years):
                    excluded += 1                                             # (c) identifier, not a range
            elif g["iy"]:
                year, month = int(g["iy"]), int(g["im"])
                if g["id"]:
                    day = date(year, month, int(g["id"]))
                    found.append(Mention(day, day, "day", s))
                else:
                    found.append(Mention(date(year, month, 1), _month_end(year, month), "month", s))
            elif g["y1"] or g["y2"]:
                d, m, y = (g["d1"], g["m1"], g["y1"]) if g["y1"] else (g["d2"], g["m2"], g["y2"])
                day = date(int(y), MONTHS[m.casefold()], int(d))
                found.append(Mention(day, day, "day", s))
            elif g["y3"]:
                year, month = int(g["y3"]), MONTHS[g["m3"].casefold()]
                found.append(Mention(date(year, month, 1), _month_end(year, month), "month", s))
            else:
                year = int(g["y4"])
                if not year_min <= year <= year_max:
                    continue
                if _bare_year_excluded(body, match.start(), match.end()):
                    excluded += 1
                    continue
                found.append(Mention(date(year, 1, 1), date(year, 12, 31), "year", s))
        except ValueError:  # impossible calendar date (month 13, 31 February, …)
            continue
    return found, excluded


def extract_mentions_v2(body: str, year_min: int = YEAR_MIN, year_max: int = YEAR_MAX) -> list[Mention]:
    """Date mentions of a chunk body (markers already removed), in text order."""
    return scan_mentions(body, year_min, year_max)[0]


def classify_mention(start: date, end: date, target: tuple[date, date, str]) -> str:
    """`fit | straddle | wrong` of the period `[start, end]` for a `(start, end, direction)` target."""
    t_start, t_end, direction = target
    if direction == "as_of":
        return FIT if end <= t_end else STRADDLE if start <= t_end else WRONG
    if direction == "after":
        return FIT if start >= t_start else WRONG if end < t_start else STRADDLE
    if t_start <= start and end <= t_end:
        return FIT
    return WRONG if end < t_start or start > t_end else STRADDLE


def page_dates(pub_date: date | None, modified_date: date | None,
               verified_date: date | None = None) -> tuple[date | None, date | None]:
    """`(page, pub)`: page = modified (or verified) date, else publication; pub = publication, else page.
    The caller passes nothing for an excluded domain (Wikipedia)."""
    page = modified_date or verified_date or pub_date
    return page, pub_date or page


def classify_page(page: date | None, pub: date | None, target: tuple[date, date, str]) -> str | None:
    """`fit | straddle | wrong` of a page date (None = no page date)."""
    if page is None:
        return None
    pub = pub or page
    t_start, t_end, direction = target
    if direction == "as_of":
        return FIT if page <= t_end else STRADDLE if pub <= t_end else WRONG
    if direction == "after":
        return FIT if page >= t_start else WRONG
    if t_start <= page <= t_end:
        return FIT
    if page < t_start or pub > t_end:
        return WRONG
    return STRADDLE
