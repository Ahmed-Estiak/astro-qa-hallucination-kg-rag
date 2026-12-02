from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from typing import Any, Iterable, Mapping
from urllib.parse import unquote, urlsplit, urlunsplit


_JSONLD_TYPES = (
    "Article",
    "NewsArticle",
    "BlogPosting",
    "ScholarlyArticle",
    "Report",
    "WebPage",
)
_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
    # Common English abbreviations used in article/PDF text and visible date metadata.
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_PATTERN = "|".join(_MONTHS)
_VISIBLE_DATE = (
    rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{4}}/\d{{2}}/\d{{2}}|"
    rf"\d{{1,2}}\s+(?:{_MONTH_PATTERN})\.?\s+\d{{4}}|"
    rf"(?:{_MONTH_PATTERN})\.?\s+\d{{1,2}},?\s+\d{{4}}|"
    rf"(?:{_MONTH_PATTERN})\.?\s+\d{{4}}|\d{{4}})"
)
_UPDATED_RE = re.compile(
    rf"\b(?:last\s+updated|updated|last\s+modified|page\s+last\s+edited|revised)"
    rf"\s*(?::|on)?\s*(?P<date>{_VISIBLE_DATE})\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedDate:
    value: date
    precision: str


@dataclass(frozen=True)
class DateExtraction:
    pub_date: str = ""
    pub_precision: str = ""
    pub_method: str = "unknown"
    modified_date: str = ""
    mod_precision: str = ""
    mod_method: str = "unknown"
    date_conflict: str = "no"
    effective_date: str = ""
    effective_from: str = "none"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


class _MetadataParser(HTMLParser):
    _EXCLUDED = {"script", "style", "nav", "footer", "aside", "noscript", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: list[dict[str, str]] = []
        self.times: list[str] = []
        self.jsonld_blocks: list[str] = []
        self.visible_after_h1: list[str] = []
        self._stack: list[tuple[int, str, bool]] = []
        self._next_id = 0
        self._jsonld_depth: int | None = None
        self._jsonld_parts: list[str] = []
        self._h1_seen = False
        self._h1_parent_ids: set[int] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attributes = {str(key).lower(): str(value or "") for key, value in attrs}
        self._next_id += 1
        marker = " ".join((attributes.get("class", ""), attributes.get("id", ""))).lower()
        related = any(word in marker for word in ("related", "sidebar", "comment", "footer", "nav"))
        self._stack.append((self._next_id, tag, related))

        if tag == "meta":
            self.meta.append(attributes)
        if tag == "script" and attributes.get("type", "").lower().split(";")[0].strip() == "application/ld+json":
            self._jsonld_depth = len(self._stack)
            self._jsonld_parts = []
        if tag == "h1" and not self._h1_seen:
            self._h1_seen = True
            if len(self._stack) >= 2:
                self._h1_parent_ids.add(self._stack[-2][0])
        if tag == "time" and attributes.get("datetime") and self._time_allowed():
            self.times.append(attributes["datetime"])

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._jsonld_depth is not None and len(self._stack) == self._jsonld_depth and tag == "script":
            self.jsonld_blocks.append("".join(self._jsonld_parts).strip())
            self._jsonld_depth = None
            self._jsonld_parts = []
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][1] == tag:
                del self._stack[index:]
                break

    def handle_data(self, data: str) -> None:
        if self._jsonld_depth is not None:
            self._jsonld_parts.append(data)
            return
        if not self._h1_seen or len(" ".join(self.visible_after_h1)) >= 3000:
            return
        if self._excluded_context():
            return
        clean = " ".join(data.split())
        if clean:
            self.visible_after_h1.append(clean)

    def _excluded_context(self) -> bool:
        return any(tag in self._EXCLUDED or related for _, tag, related in self._stack)

    def _time_allowed(self) -> bool:
        if self._excluded_context():
            return False
        tags = {tag for _, tag, _ in self._stack}
        ids = {identifier for identifier, _, _ in self._stack}
        return bool(tags.intersection({"article", "header"}) or ids.intersection(self._h1_parent_ids))


def parse_date_candidate(value: object) -> ParsedDate | None:
    text = str(value or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", text):
        return None

    iso_text = text
    if iso_text.endswith(("Z", "z")):
        iso_text = iso_text[:-1] + "+00:00"
    if "T" in iso_text or re.search(r"\d{2}:\d{2}", iso_text):
        try:
            parsed_dt = datetime.fromisoformat(iso_text)
            if parsed_dt.tzinfo is not None:
                parsed_dt = parsed_dt.astimezone(timezone.utc)
            return ParsedDate(parsed_dt.date(), "day")
        except ValueError:
            pass

    match = re.fullmatch(r"(\d{4})[-/](\d{2})[-/](\d{2})", text)
    if match:
        return _safe_date(int(match[1]), int(match[2]), int(match[3]), "day")
    match = re.fullmatch(r"(\d{1,2})\s+([A-Za-z]+)\.?\s+(\d{4})", text)
    if match and match[2].rstrip(".").casefold() in _MONTHS:
        return _safe_date(int(match[3]), _MONTHS[match[2].rstrip(".").casefold()], int(match[1]), "day")
    match = re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})", text)
    if match and match[1].rstrip(".").casefold() in _MONTHS:
        return _safe_date(int(match[3]), _MONTHS[match[1].rstrip(".").casefold()], int(match[2]), "day")
    match = re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{4})", text)
    if match and match[1].rstrip(".").casefold() in _MONTHS:
        return _safe_date(int(match[2]), _MONTHS[match[1].rstrip(".").casefold()], 1, "month")
    match = re.fullmatch(r"(\d{4})-(\d{2})", text)
    if match:
        return _safe_date(int(match[1]), int(match[2]), 1, "month")
    if re.fullmatch(r"\d{4}", text):
        return _safe_date(int(text), 1, 1, "year")
    return None


def extract_dates(
    html: str,
    *,
    page_url: str,
    retrieved_at: str | datetime,
    wikipedia_revision_timestamp: str | None = None,
) -> DateExtraction:
    retrieved = _parse_retrieved_at(retrieved_at)
    parser = _MetadataParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        # Metadata parsed before malformed trailing markup remains usable.
        pass

    jsonld_nodes = _jsonld_nodes(parser.jsonld_blocks)
    pub_candidates: list[tuple[str, object]] = []
    chosen_pub, jsonld_conflict = _select_jsonld_date(jsonld_nodes, "datePublished", page_url)
    if chosen_pub is not None:
        pub_candidates.append(("jsonld_datePublished", chosen_pub))
    pub_candidates.extend(
        _meta_candidates(parser.meta, "property", ("article:published_time",), "meta_article_published_time")
    )
    pub_candidates.extend(
        _ordered_meta_candidates(
            parser.meta,
            "name",
            ("citation_publication_date", "citation_date", "citation_online_date"),
            "meta_citation",
        )
    )
    pub_candidates.extend(
        _ordered_meta_candidates(
            parser.meta,
            "name",
            ("dc.date.issued", "dc.date", "dcterms.created"),
            "meta_dc",
        )
    )
    pub_candidates.extend(("time_tag", value) for value in parser.times)
    pub_candidates.extend(_url_date_candidates(page_url, retrieved.year))

    pub = _first_valid(pub_candidates, retrieved.date())
    pub_date = pub[0].value.isoformat() if pub else ""
    pub_precision = pub[0].precision if pub else ""
    pub_method = pub[1] if pub else "unknown"

    mod_candidates: list[tuple[str, object]] = []
    chosen_mod, mod_jsonld_conflict = _select_jsonld_date(jsonld_nodes, "dateModified", page_url)
    if chosen_mod is not None:
        mod_candidates.append(("jsonld_dateModified", chosen_mod))
    mod_candidates.extend(
        _ordered_meta_candidates(
            parser.meta,
            "property",
            ("article:modified_time", "og:updated_time"),
            "meta_article_modified_time",
            per_key_methods={"og:updated_time": "meta_og_updated_time"},
        )
    )
    visible_text = " ".join(parser.visible_after_h1)[:3000]
    for match in _UPDATED_RE.finditer(visible_text):
        mod_candidates.append(("visible_updated_text", match.group("date")))
    if wikipedia_revision_timestamp:
        mod_candidates.append(("wikipedia_revision", wikipedia_revision_timestamp))

    modified = _first_valid(mod_candidates, retrieved.date())
    modified_date = modified[0].value.isoformat() if modified else ""
    mod_precision = modified[0].precision if modified else ""
    mod_method = modified[1] if modified else "unknown"
    if modified and pub and modified[0].value < pub[0].value:
        modified_date = ""
        mod_precision = ""
        mod_method = "dropped_before_pub"

    effective_date = modified_date or pub_date
    effective_from = "modified" if modified_date else ("pub" if pub_date else "none")
    return DateExtraction(
        pub_date=pub_date,
        pub_precision=pub_precision,
        pub_method=pub_method,
        modified_date=modified_date,
        mod_precision=mod_precision,
        mod_method=mod_method,
        date_conflict="yes" if jsonld_conflict or mod_jsonld_conflict else "no",
        effective_date=effective_date,
        effective_from=effective_from,
    )


def _safe_date(year: int, month: int, day: int, precision: str) -> ParsedDate | None:
    try:
        return ParsedDate(date(year, month, day), precision)
    except ValueError:
        return None


def _parse_retrieved_at(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        text = value.strip().replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _first_valid(
    candidates: Iterable[tuple[str, object]], retrieved_date: date
) -> tuple[ParsedDate, str] | None:
    for method, raw in candidates:
        parsed = parse_date_candidate(raw)
        if parsed and date(1900, 1, 1) <= parsed.value <= retrieved_date:
            return parsed, method
    return None


def _meta_candidates(
    meta: list[dict[str, str]], key: str, names: tuple[str, ...], method: str
) -> list[tuple[str, str]]:
    wanted = {name.casefold() for name in names}
    return [
        (method, item.get("content", ""))
        for item in meta
        if item.get(key, "").casefold() in wanted and item.get("content")
    ]


def _ordered_meta_candidates(
    meta: list[dict[str, str]],
    key: str,
    names: tuple[str, ...],
    default_method: str,
    *,
    per_key_methods: Mapping[str, str] | None = None,
) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    method_map = {name.casefold(): method for name, method in (per_key_methods or {}).items()}
    for name in names:
        folded = name.casefold()
        for item in meta:
            if item.get(key, "").casefold() == folded and item.get("content"):
                result.append((method_map.get(folded, default_method), item["content"]))
    return result


def _jsonld_nodes(blocks: Iterable[str]) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    for block in blocks:
        if not block:
            continue
        try:
            value = json.loads(block)
        except (json.JSONDecodeError, TypeError):
            continue
        nodes.extend(_walk_dicts(value))
    return nodes


def _walk_dicts(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(value, dict):
        found.append(value)
        for child in value.values():
            found.extend(_walk_dicts(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_walk_dicts(child))
    return found


def _select_jsonld_date(
    nodes: list[dict[str, Any]], field: str, page_url: str
) -> tuple[object | None, bool]:
    candidates: list[tuple[int, int, int, object]] = []
    normalized_values: set[tuple[str, str]] = set()
    for index, node in enumerate(nodes):
        if field not in node or node[field] in (None, ""):
            continue
        types = node.get("@type", [])
        if not isinstance(types, list):
            types = [types]
        type_names = [str(item).rsplit("/", 1)[-1] for item in types]
        ranks = [_JSONLD_TYPES.index(item) for item in type_names if item in _JSONLD_TYPES]
        type_rank = min(ranks) if ranks else len(_JSONLD_TYPES)
        url_rank = 0 if _node_matches_url(node, page_url) else 1
        candidates.append((type_rank, url_rank, index, node[field]))
        parsed = parse_date_candidate(node[field])
        if parsed is not None:
            normalized_values.add((parsed.value.isoformat(), parsed.precision))
    if not candidates:
        return None, False
    candidates.sort(key=lambda item: item[:3])
    return candidates[0][3], len(normalized_values) > 1


def _node_matches_url(node: Mapping[str, Any], page_url: str) -> bool:
    possibilities: list[str] = []
    for key in ("url", "@id"):
        if isinstance(node.get(key), str):
            possibilities.append(str(node[key]))
    main = node.get("mainEntityOfPage")
    if isinstance(main, str):
        possibilities.append(main)
    elif isinstance(main, Mapping):
        for key in ("@id", "url"):
            if isinstance(main.get(key), str):
                possibilities.append(str(main[key]))
    target = _canonical_page_url(page_url)
    return any(_canonical_page_url(value) == target for value in possibilities)


def _canonical_page_url(value: str) -> str:
    parts = urlsplit(value)
    host = parts.netloc.casefold().removeprefix("www.")
    path = unquote(parts.path).rstrip("/") or "/"
    return urlunsplit(("https", host, path, parts.query, ""))


def _url_date_candidates(url: str, retrieval_year: int) -> list[tuple[str, str]]:
    parts = urlsplit(url)
    path = unquote(parts.path)
    result: list[tuple[str, str]] = []
    for pattern in (
        r"/(19\d{2}|20\d{2})/(0[1-9]|1[0-2])/(0[1-9]|[12]\d|3[01])(?:/|$)",
        r"/(19\d{2}|20\d{2})/(0[1-9]|1[0-2])(?:/|$)",
        r"(?<!\d)(19\d{2}|20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?!\d)",
    ):
        match = re.search(pattern, path)
        if match and 1990 <= int(match[1]) <= retrieval_year:
            result.append(("url_pattern", "-".join(match.groups())))
            break

    new_arxiv = re.search(r"arxiv\.org/(?:abs|html|pdf)/(?P<yy>\d{2})(?P<mm>\d{2})\.\d+", url, re.IGNORECASE)
    if new_arxiv:
        result.append(("arxiv_id", f"20{new_arxiv['yy']}-{new_arxiv['mm']}"))
    old_arxiv = re.search(r"(?:abs/)?astro-ph/(?P<yy>\d{2})(?P<mm>\d{2})\d+", url, re.IGNORECASE)
    if old_arxiv:
        yy = int(old_arxiv["yy"])
        year = 1900 + yy if yy >= 90 else 2000 + yy
        result.append(("arxiv_id", f"{year:04d}-{old_arxiv['mm']}"))
    ads = re.search(r"/(?:abs|pdf)/(?P<year>18\d{2}|19\d{2}|20\d{2})[A-Za-z0-9.&]+", path)
    if ads:
        result.append(("ads_bibcode", ads["year"]))
    return result
