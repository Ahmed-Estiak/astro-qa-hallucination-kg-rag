from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import unquote, urlsplit

from .dates import extract_dates, parse_date_candidate
from .snapshot import load_reliability_table, resolve_reliability


MANIFEST_FIELDS = (
    "doc_id",
    "source_kind",
    "source_id",
    "url_ids",
    "sha256",
    "bytes",
    "n_pages",
    "n_chars",
    "n_words",
    "n_chunks",
    "scanned_suspect",
    "pub_date",
    "modified_date",
    "effective_date",
    "effective_from",
    "date_method",
    "reliability",
    "extraction_status",
    "extraction_note",
)
PROVENANCE_FIELDS = ("doc_id", "source_kind", "url_ids", "pdf_paths", "qids")
_BLOCK_TAGS = {
    "address",
    "article",
    "blockquote",
    "br",
    "dd",
    "div",
    "dl",
    "dt",
    "figcaption",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "hr",
    "li",
    "main",
    "p",
    "pre",
    "section",
}
_DROP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe"}
_DROP_MARKERS = (
    "cookie",
    "consent",
    "share",
    "social",
    "related",
    "comment",
    "advert",
    "newsletter",
    "mw-editsection",
    "reference",
    "reflist",
)
_WIKI_DROP_SECTIONS = {
    "references",
    "notes",
    "citations",
    "external links",
    "further reading",
    "see also",
    "bibliography",
}
_REFERENCE_HEADINGS = {"references", "bibliography", "works cited", "literature cited"}
_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
# a bare year directly followed by one of these unit words is a quantity, not a date
# ("2000 km", "1990 years").
DATE_UNIT_WORDS = (
    "km", "m", "cm", "mm", "kg", "g", "t", "tonnes", "tons", "K", "kelvin", "AU", "ly",
    "light-years", "light years", "light-year", "pc", "kpc", "Mpc", "Gpc", "parsecs", "km/s",
    "m/s", "mph", "s", "seconds", "min", "minutes", "h", "hours", "days", "years", "yr", "yrs",
    "kilometres", "kilometers", "metres", "meters", "kilograms", "miles", "degrees",
)
_UNIT_AFTER_YEAR = "|".join(re.escape(word) for word in sorted(set(DATE_UNIT_WORDS), key=len, reverse=True))
_DATE_MENTION_RE = re.compile(
    rf"(?<!\w)(?:\d{{4}}[-/]\d{{2}}[-/]\d{{2}}|\d{{1,2}}\s+(?:{_MONTHS})\.?\s+\d{{4}}|"
    rf"(?:{_MONTHS})\.?\s+\d{{1,2}},?\s+\d{{4}}|(?:{_MONTHS})\.?\s+\d{{4}}|"
    rf"(?:19|20)\d{{2}}(?!\s*(?:%|°)|\s+(?:{_UNIT_AFTER_YEAR})(?![\w-])))(?!\w)",
    re.IGNORECASE,
)


@dataclass
class Block:
    text: str
    section: str = ""
    page: int | None = None
    line_end: bool = False  # A table row or list line; its end counts as a sentence end


@dataclass
class Document:
    doc_id: str
    source_kind: str
    source_id: str
    sha256: str
    size_bytes: int
    blocks: list[Block]
    title: str = ""
    url_ids: list[str] = field(default_factory=list)
    pdf_paths: list[str] = field(default_factory=list)
    qids: list[str] = field(default_factory=list)
    url: str = ""
    retrieved_at: str = ""
    pub_date: str = ""
    modified_date: str = ""
    effective_date: str = ""
    effective_from: str = "none"
    date_method: str = "unknown"
    reliability: str = "unrated"
    n_pages: int = 1
    scanned_suspect: bool = False
    extraction_status: str = "ok"
    extraction_note: str = ""

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks if block.text)


class CleanHTMLParser(HTMLParser):
    def __init__(self, *, wikipedia: bool = False):
        super().__init__(convert_charrefs=True)
        self.wikipedia = wikipedia
        self.blocks: list[Block] = []
        self.section = ""
        self._stack: list[tuple[str, bool]] = []
        self._skip_depth = 0
        self._buffer: list[str] = []
        self._heading_tag = ""
        self._heading_parts: list[str] = []
        self._wiki_skip_level: int | None = None
        self._in_table = 0
        self._table_rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell_parts: list[str] | None = None
        self._table_has_header = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attributes = {str(k).lower(): str(v or "") for k, v in attrs}
        marker = " ".join((attributes.get("id", ""), attributes.get("class", ""))).casefold()
        dropped = tag in _DROP_TAGS or any(item in marker for item in _DROP_MARKERS)
        # Wikipedia citation/maintenance superscripts only; exponents (10<sup>27</sup>) are evidence.
        if self.wikipedia and tag == "sup" and any(item in marker for item in ("noprint", "template")):
            dropped = True
        parent_skipped = self._skip_depth > 0
        skipped = dropped or parent_skipped
        self._stack.append((tag, skipped))
        if skipped:
            self._skip_depth += 1
            return
        if tag in _BLOCK_TAGS:
            self._flush()
        if re.fullmatch(r"h[1-6]", tag):
            self._heading_tag = tag
            self._heading_parts = []
        if tag == "table":
            self._flush()
            self._in_table += 1
            if self._in_table == 1:
                self._table_rows = []
                self._table_has_header = False
        elif self._in_table and tag == "tr":
            self._row = []
        elif self._in_table and tag in {"th", "td"}:
            self._cell_parts = []
            if tag == "th" and not self._table_rows:
                self._table_has_header = True

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if not self._stack:
            return
        index = next((i for i in range(len(self._stack) - 1, -1, -1) if self._stack[i][0] == tag), -1)
        if index < 0:
            return
        closing = self._stack[index:]
        active = not any(skipped for _, skipped in closing)
        if active and self._in_table and tag in {"th", "td"} and self._cell_parts is not None:
            if self._row is not None:
                self._row.append(_normalize_text(" ".join(self._cell_parts)))
            self._cell_parts = None
        elif active and self._in_table and tag == "tr" and self._row is not None:
            if any(self._row):
                self._table_rows.append(self._row)
            self._row = None
        elif active and tag == "table":
            self._in_table -= 1
            if self._in_table == 0:
                for line in format_table_rows(self._table_rows, self._table_has_header):
                    if not self._wiki_skipping():
                        self.blocks.append(Block(line, self.section, line_end=True))
        elif active and re.fullmatch(r"h[1-6]", tag) and self._heading_tag == tag:
            heading = _normalize_text(" ".join(self._heading_parts))
            level = int(tag[1])
            if self.wikipedia:
                if heading.casefold() in _WIKI_DROP_SECTIONS:
                    self._wiki_skip_level = level
                elif self._wiki_skip_level is not None and level <= self._wiki_skip_level:
                    self._wiki_skip_level = None
            if heading and not self._wiki_skipping():
                self.section = heading
                self.blocks.append(Block(heading, heading))
            self._heading_tag = ""
            self._heading_parts = []
        elif active and tag in _BLOCK_TAGS:
            self._flush(line_end=tag == "li")
        for _, skipped in closing:
            if skipped:
                self._skip_depth -= 1
        del self._stack[index:]

    def handle_data(self, data: str) -> None:
        if self._skip_depth or self._wiki_skipping():
            return
        clean = _normalize_text(data)
        if not clean:
            return
        if self._heading_tag:
            self._heading_parts.append(clean)
        elif self._cell_parts is not None:
            self._cell_parts.append(clean)
        elif not self._in_table:
            self._buffer.append(clean)

    def close(self) -> None:
        super().close()
        self._flush()

    def _wiki_skipping(self) -> bool:
        return self.wikipedia and self._wiki_skip_level is not None

    def _flush(self, line_end: bool = False) -> None:
        text = _normalize_text(" ".join(self._buffer))
        self._buffer = []
        if text and not self._wiki_skipping():
            self.blocks.append(Block(text, self.section, line_end=line_end))


def _normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split())


def clean_html(html: str, *, wikipedia: bool = False) -> list[Block]:
    parser = CleanHTMLParser(wikipedia=wikipedia)
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        parser._flush()
    return [block for block in parser.blocks if block.text]


def document_title_from_html(html_text: str, url: str, blocks: Sequence[Block], *, wikipedia: bool) -> str:
    match = re.search(r"<title\b[^>]*>(.*?)</title>", html_text, re.IGNORECASE | re.DOTALL)
    if match:
        title = _normalize_text(re.sub(r"<[^>]+>", " ", unescape(match.group(1))))
        if title:
            return title
    if wikipedia:
        path_title = unquote(urlsplit(url).path.rstrip("/").split("/")[-1]).replace("_", " ")
        if path_title:
            return _normalize_text(path_title)
    return next((block.section for block in blocks if block.section), "")


def format_table_rows(rows: Sequence[Sequence[object]], has_header: bool = True) -> list[str]:
    cleaned = [[_normalize_text(str(cell or "")) for cell in row] for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    if not cleaned:
        return []
    width = max(len(row) for row in cleaned)
    if has_header and len(cleaned) > 1:
        headers = [cleaned[0][i] if i < len(cleaned[0]) and cleaned[0][i] else f"Column {i + 1}" for i in range(width)]
        data = cleaned[1:]
    else:
        headers = [f"Column {i + 1}" for i in range(width)]
        data = cleaned
    return [
        " | ".join(f"{headers[i]}: {row[i]}" for i in range(min(len(row), width)) if row[i])
        for row in data
        if any(row)
    ]


def remove_running_lines(pages: Sequence[Sequence[str]]) -> list[list[str]]:
    if not pages:
        return []
    occurrences: Counter[str] = Counter()
    for lines in pages:
        edge = {_normalize_text(line) for line in [*lines[:3], *lines[-3:]] if _normalize_text(line)}
        occurrences.update(edge)
    threshold = len(pages) / 2
    running = {line for line, count in occurrences.items() if count > threshold}
    return [[line for line in lines if _normalize_text(line) not in running] for lines in pages]


def is_scanned_suspect(total_chars: int, n_pages: int, threshold: int) -> bool:
    return total_chars / max(n_pages, 1) < threshold


def cut_reference_section(pages: Sequence[Sequence[str]]) -> list[list[str]]:
    result: list[list[str]] = []
    stopped = False
    for lines in pages:
        kept: list[str] = []
        if not stopped:
            for line in lines:
                heading = _normalize_text(line).strip(":").casefold()
                if heading in _REFERENCE_HEADINGS:
                    stopped = True
                    break
                kept.append(line)
        result.append(kept)
    return result


def _words_to_lines(words: Sequence[Mapping[str, Any]], excluded_bboxes: Sequence[Sequence[float]]) -> list[str]:
    kept = []
    for word in words:
        center_x = (float(word["x0"]) + float(word["x1"])) / 2
        center_y = (float(word["top"]) + float(word["bottom"])) / 2
        if any(x0 <= center_x <= x1 and top <= center_y <= bottom for x0, top, x1, bottom in excluded_bboxes):
            continue
        kept.append(word)
    groups: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
    for word in kept:
        groups[round(float(word["top"]), 1)].append(word)
    return [
        _normalize_text(" ".join(str(word["text"]) for word in sorted(groups[top], key=lambda item: float(item["x0"]))))
        for top in sorted(groups)
    ]


def extract_pdf_blocks(path: str | Path, *, scanned_threshold: int) -> tuple[list[Block], int, bool, str]:
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError("pdfplumber is required for PDF extraction") from exc
    page_lines: list[list[str]] = []
    page_tables: list[list[str]] = []
    notes: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            tables = page.find_tables()
            bboxes = [table.bbox for table in tables]
            lines = _words_to_lines(page.extract_words(use_text_flow=True), bboxes)
            table_lines: list[str] = []
            for table in tables:
                try:
                    table_lines.extend(format_table_rows(table.extract() or [], True))
                except Exception as exc:
                    notes.append(f"page {page_number} table extraction failed: {type(exc).__name__}")
            page_lines.append(lines)
            page_tables.append(table_lines)
    cleaned_pages = cut_reference_section(remove_running_lines(page_lines))
    blocks: list[Block] = []
    for page_number, lines in enumerate(cleaned_pages, start=1):
        section = ""
        table_lines = page_tables[page_number - 1]
        for index, line in enumerate([*lines, *table_lines]):
            text = _normalize_text(line)
            if not text:
                continue
            if _looks_like_heading(text):
                section = text
            blocks.append(Block(text, section, page_number, line_end=index >= len(lines)))
    n_pages = len(page_lines)
    total_chars = sum(len(block.text) for block in blocks)
    return blocks, n_pages, is_scanned_suspect(total_chars, n_pages, scanned_threshold), "; ".join(notes)


def _looks_like_heading(text: str) -> bool:
    words = text.split()
    if not 1 <= len(words) <= 12 or len(text) > 120:
        return False
    letters = [char for char in text if char.isalpha()]
    return bool(letters) and (text.isupper() or text.istitle())


def extract_date_mentions(text: str) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for match in _DATE_MENTION_RE.finditer(text):
        parsed = parse_date_candidate(match.group(0))
        if parsed is None:
            continue
        key = (parsed.value.isoformat(), parsed.precision)
        if key not in seen:
            found.append({"date": key[0], "precision": key[1]})
            seen.add(key)
    return found


def chunk_blocks(
    doc: Document, *, chunk_words: int, overlap_words: int, min_chunk_words: int, variant_id: str = "C300"
) -> list[dict[str, Any]]:
    if chunk_words <= 0 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("Invalid chunk/overlap settings")
    chunks: list[dict[str, Any]] = []
    by_page: dict[int | None, list[Block]] = defaultdict(list)
    for block in doc.blocks:
        by_page[block.page].append(block)
    ordered_pages = sorted(by_page, key=lambda value: (-1 if value is None else value))
    for page in ordered_pages:
        current: list[str] = []
        current_section = ""
        current_has_new_words = False

        def emit() -> None:
            nonlocal current, current_has_new_words
            if not current:
                return
            text = " ".join(current)
            chunks.append(_chunk_record(doc, page, current_section, text))
            current = current[-overlap_words:] if overlap_words else []
            current_has_new_words = False

        for block in by_page[page]:
            words = block.text.split()
            if not words:
                continue
            if not current_section:
                current_section = block.section
            if current and len(current) >= min_chunk_words and len(current) + len(words) > chunk_words:
                emit()
                current_section = block.section
            if block.section:
                current_section = block.section
            pending = words
            while pending:
                capacity = chunk_words - len(current)
                if capacity <= 0:
                    emit()
                    continue
                take = min(capacity, len(pending))
                current.extend(pending[:take])
                pending = pending[take:]
                current_has_new_words = True
                if pending:
                    emit()
        if current and current_has_new_words:
            text = " ".join(current)
            if chunks and len(current) < min_chunk_words and chunks[-1]["doc_id"] == doc.doc_id and chunks[-1]["page"] == page:
                prior_words = chunk_body_text(chunks[-1]).split()
                tail = current[overlap_words:] if overlap_words and current[:overlap_words] == prior_words[-overlap_words:] else current
                merged = prior_words + tail
                if len(merged) <= chunk_words:
                    chunks[-1] = _chunk_record(doc, page, chunks[-1]["section"], " ".join(merged))
                elif len(current) >= min_chunk_words:
                    chunks.append(_chunk_record(doc, page, current_section, text))
            elif len(current) >= min_chunk_words:
                chunks.append(_chunk_record(doc, page, current_section, text))
    for index, chunk in enumerate(chunks, start=1):
        chunk["chunk_id"] = f"{variant_id}-{doc.doc_id}-C{index:05d}"
    return chunks


def chunk_body_text(chunk: Mapping[str, Any]) -> str:
    text = str(chunk["text"])
    prefix = str(chunk.get("context_prefix", ""))
    marker = f"{prefix}: " if prefix else ""
    return text[len(marker) :] if marker and text.startswith(marker) else text


def _chunk_record(doc: Document, page: int | None, section: str, text: str) -> dict[str, Any]:
    context_prefix = " > ".join(part for part in (doc.title, section) if part)
    prefixed_text = f"{context_prefix}: {text}" if context_prefix else text
    return {
        "chunk_id": "",
        "doc_id": doc.doc_id,
        "source_kind": doc.source_kind,
        "source_ref": doc.source_id,
        "url": doc.url,
        "page": page,
        "section": section,
        "context_prefix": context_prefix,
        "n_words": len(text.split()),
        "pub_date": doc.pub_date,
        "modified_date": doc.modified_date,
        "effective_date": doc.effective_date,
        "effective_from": doc.effective_from,
        "date_method": doc.date_method,
        "reliability": doc.reliability,
        "date_mentions": extract_date_mentions(text),  # body only, not the prefix
        "text": prefixed_text,
    }


# ---------------------------------------------------------------------------
# sliding-window chunker (`corpus.chunker: sliding`)
# ---------------------------------------------------------------------------
_CLOSERS = "\"'”’)]}»"
_OPENERS = "\"'“‘([{«"


@dataclass(frozen=True)
class SlidingSettings:
    """Sliding-chunker settings; every field goes into `chunker_id` (chunk ids, cache, manifest)."""

    chunk_words: int = 100
    overlap_words: int = 20
    sentence_extend_max_words: int = 20
    min_document_words: int = 40
    prefix_title: bool = True
    prefix_section: bool = True
    non_sentence_abbreviations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.chunk_words <= 0 or self.overlap_words < 0 or self.sentence_extend_max_words < 0:
            raise ValueError("Invalid sliding chunker settings")

    @classmethod
    def from_config(cls, corpus: Mapping[str, Any], variant: Mapping[str, Any]) -> "SlidingSettings":
        return cls(
            chunk_words=int(variant["chunk_words"]),
            overlap_words=int(variant["chunk_overlap_words"]),
            sentence_extend_max_words=int(corpus["sentence_extend_max_words"]),
            min_document_words=int(corpus["min_document_words"]),
            prefix_title=bool(corpus["prefix_title"]),
            prefix_section=bool(corpus["prefix_section"]),
            non_sentence_abbreviations=tuple(str(item) for item in corpus.get("non_sentence_abbreviations", [])),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "chunker": "sliding",
            "chunk_words": self.chunk_words,
            "chunk_overlap_words": self.overlap_words,
            "sentence_extend_max_words": self.sentence_extend_max_words,
            "min_document_words": self.min_document_words,
            "prefix_title": self.prefix_title,
            "prefix_section": self.prefix_section,
            "non_sentence_abbreviations": list(self.non_sentence_abbreviations),
        }

    @property
    def chunker_id(self) -> str:
        """Short hash of all settings, so chunk variants never mix."""
        payload = json.dumps(self.describe(), sort_keys=True, ensure_ascii=False)
        return "S" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class _Token:
    text: str
    page: int | None
    section: str
    marker: bool = False        # part of a `[Title: …]` / `[Section: …]` marker
    marker_start: bool = False  # first word of a marker
    section_start: bool = False  # first word of a `[Section: …]` marker
    line_end: bool = False      # last word of a table row / list line


def _marker_tokens(label: str, name: str, page: int | None, section: str, *, is_section: bool) -> list[_Token]:
    words = f"[{label}: {name}]".split()
    return [
        _Token(word, page, section, marker=True, marker_start=index == 0, section_start=is_section and index == 0)
        for index, word in enumerate(words)
    ]


def document_stream(doc: Document) -> list[_Token]:
    """One continuous word stream per document: `[Title: …]` once at the start, then every
    block in order (PDF pages included, no per-page restart), with `[Section: …]` where a section starts.
    A heading block is replaced by its section marker; a PDF page without a heading keeps the section
    of the previous page."""
    tokens: list[_Token] = []
    first_page = next((block.page for block in doc.blocks if block.text.split()), None)
    if doc.title.split():
        tokens.extend(_marker_tokens("Title", " ".join(doc.title.split()), first_page, "", is_section=False))
    current = ""
    for block in doc.blocks:
        words = block.text.split()
        if not words:
            continue
        section = " ".join(block.section.split())
        heading = bool(section) and " ".join(words) == section
        if section and (heading or section != current):
            current = section
            tokens.extend(_marker_tokens("Section", section, block.page, current, is_section=True))
        if heading:
            continue
        last = len(words) - 1
        tokens.extend(
            _Token(word, block.page, current, line_end=block.line_end and index == last)
            for index, word in enumerate(words)
        )
    return tokens


def _is_abbreviation(tokens: Sequence[_Token], index: int, abbreviations: Sequence[Sequence[str]]) -> bool:
    for words in abbreviations:
        size = len(words)
        if size == 0 or index - size + 1 < 0:
            continue
        tail = [token.text.rstrip(_CLOSERS) for token in tokens[index - size + 1 : index + 1]]
        if tail == list(words):
            return True
    return False


def _is_boundary(tokens: Sequence[_Token], index: int, abbreviations: Sequence[Sequence[str]]) -> bool:
    """True when a chunk may end after `tokens[index]` (sentence end).

    Sentence end = `.`, `!` or `?` (optionally followed by a closing quote/bracket), then an upper-case
    letter, a digit or the end of the stream; a configured abbreviation (case-sensitive) is not a sentence end. The end of a
    table row or list line also counts, and so does the word right before a `[Section: …]` marker (a new
    section starts). A chunk never ends inside a marker."""
    token = tokens[index]
    if token.marker:
        return False
    following = tokens[index + 1] if index + 1 < len(tokens) else None
    if token.line_end or (following is not None and following.section_start):
        return True
    word = token.text.rstrip(_CLOSERS)
    if not word or word[-1] not in ".!?" or _is_abbreviation(tokens, index, abbreviations):
        return False
    if following is None or following.marker_start:
        return True
    first = following.text.lstrip(_OPENERS)[:1]
    return first.isupper() or first.isdigit()


def _snap_out_of_marker(tokens: Sequence[_Token], position: int) -> int:
    """Move a position that falls inside a marker to just after that marker."""
    while 0 < position < len(tokens) and tokens[position].marker and not tokens[position].marker_start:
        position += 1
    return position


def _chunk_end(
    tokens: Sequence[_Token], new_end: int, settings: SlidingSettings, abbreviations: Sequence[Sequence[str]]
) -> int:
    """After the N new words, finish the sentence with at most `sentence_extend_max_words` more words;
    no sentence end in reach → hard cut at that limit."""
    total = len(tokens)
    if new_end >= total or _is_boundary(tokens, new_end - 1, abbreviations):
        return min(new_end, total)
    limit = min(new_end + settings.sentence_extend_max_words, total)
    for index in range(new_end, limit):
        if _is_boundary(tokens, index, abbreviations):
            return index + 1
    if limit >= total:
        return total
    cut = limit
    if tokens[cut].marker and not tokens[cut].marker_start:
        start = cut
        while start > 0 and not tokens[start].marker_start:
            start -= 1
        cut = start if start >= new_end else _snap_out_of_marker(tokens, cut)
    return cut


def _date_mentions_from_body(tokens: Sequence[_Token]) -> list[dict[str, str]]:
    """dates from the body words only — never from markers or prefixes."""
    found: list[dict[str, str]] = []
    run: list[str] = []
    runs: list[str] = []
    for token in tokens:
        if token.marker:
            if run:
                runs.append(" ".join(run))
            run = []
        else:
            run.append(token.text)
    if run:
        runs.append(" ".join(run))
    for text in runs:
        for item in extract_date_mentions(text):
            if item not in found:
                found.append(item)
    return found


def chunk_sliding(doc: Document, settings: SlidingSettings, *, variant_id: str = "C100") -> list[dict[str, Any]]:
    """Sliding-window chunks: chunk = `overlap_words` from the previous chunk + N new
    words + sentence completion (first chunk: N new words, no overlap); the remainder is its own chunk;
    documents under `min_document_words` body words give no chunk. Title/section prefixes."""
    tokens = document_stream(doc)
    if sum(not token.marker for token in tokens) < settings.min_document_words:
        return []
    abbreviations = [tuple(item.split()) for item in settings.non_sentence_abbreviations]
    chunks: list[dict[str, Any]] = []
    previous_end = 0
    while previous_end < len(tokens):
        if chunks:
            start = _snap_out_of_marker(tokens, max(previous_end - settings.overlap_words, 0))
            start = min(start, previous_end)
        else:
            start = 0
        new_end = min(previous_end + settings.chunk_words, len(tokens))
        end = _chunk_end(tokens, new_end, settings, abbreviations)
        if end <= previous_end:
            end = new_end
        chunks.append(_sliding_record(doc, tokens, start, end, settings))
        previous_end = end
    chunker_id = settings.chunker_id
    for index, chunk in enumerate(chunks, start=1):
        chunk["chunk_id"] = f"{variant_id}-{chunker_id}-{doc.doc_id}-C{index:05d}"
    return chunks


def _sliding_record(
    doc: Document, tokens: Sequence[_Token], start: int, end: int, settings: SlidingSettings
) -> dict[str, Any]:
    window = tokens[start:end]
    first = window[0]
    section = first.section
    starts_at_heading = first.section_start
    parts: list[str] = []
    if settings.prefix_title and doc.title.strip() and start > 0:  # chunk 1 already holds `[Title: …]`
        parts.append(" ".join(doc.title.split()))
    if settings.prefix_section and section and not starts_at_heading:
        parts.append(section)
    prefix = " > ".join(parts)
    body = " ".join(token.text for token in window)
    index_text = f"{prefix}: {body}" if prefix else body
    pages = [token.page for token in window if token.page is not None]
    return {
        "chunk_id": "",
        "chunker_id": settings.chunker_id,
        "doc_id": doc.doc_id,
        "source_kind": doc.source_kind,
        "source_ref": doc.source_id,
        "url": doc.url,
        "page": pages[0] if pages else None,
        "start_page": pages[0] if pages else None,
        "end_page": pages[-1] if pages else None,
        "start_word": start,
        "end_word": end,
        "section": section,
        "context_prefix": prefix,
        "prefix": prefix,
        "n_words": len(window),  # body words incl. markers, prefix not counted
        "pub_date": doc.pub_date,
        "modified_date": doc.modified_date,
        "effective_date": doc.effective_date,
        "effective_from": doc.effective_from,
        "date_method": doc.date_method,
        "reliability": doc.reliability,
        "date_mentions": _date_mentions_from_body(window),
        "body": body,
        "index_text": index_text,
        "evidence_text": index_text,  # may add the page date here only
        "text": index_text,  # compatibility: loaders/evidence read `text`
    }


def chunk_document(
    doc: Document, corpus: Mapping[str, Any], variant: Mapping[str, Any], *, variant_id: str
) -> list[dict[str, Any]]:
    """Chunk one document with the configured `corpus.chunker` (`sliding` = sliding-window chunker, `blocks` = block chunker)."""
    chunker = str(corpus.get("chunker", "blocks"))
    if chunker == "sliding":
        return chunk_sliding(doc, SlidingSettings.from_config(corpus, variant), variant_id=variant_id)
    if chunker == "blocks":
        return chunk_blocks(
            doc,
            chunk_words=int(variant["chunk_words"]),
            overlap_words=int(variant["chunk_overlap_words"]),
            min_chunk_words=int(corpus["min_chunk_words"]),
            variant_id=variant_id,
        )
    raise ValueError(f"Unknown corpus.chunker {chunker!r}")


def chunker_manifest(corpus: Mapping[str, Any], variant: Mapping[str, Any]) -> dict[str, Any]:
    """Settings that produced a chunk store (written next to it)."""
    if str(corpus.get("chunker", "blocks")) == "sliding":
        settings = SlidingSettings.from_config(corpus, variant)
        return {**settings.describe(), "chunker_id": settings.chunker_id}
    return {
        "chunker": "blocks",
        "chunk_words": int(variant["chunk_words"]),
        "chunk_overlap_words": int(variant["chunk_overlap_words"]),
        "min_chunk_words": int(corpus["min_chunk_words"]),
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_pdf_dates(path: str | Path) -> dict[str, dict[str, str]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("openpyxl is required to read pdf_dates.xlsx") from exc
    sheet = load_workbook(path, read_only=True, data_only=True)["PDF dates"]
    headers = [str(cell.value or "") for cell in next(sheet.iter_rows(min_row=1, max_row=1))]
    rows: dict[str, dict[str, str]] = {}
    for values in sheet.iter_rows(min_row=2, values_only=True):
        row = {headers[index]: "" if value is None else str(value) for index, value in enumerate(values)}
        digest = row.get("sha256", "").casefold()
        if digest:
            existing = rows.get(digest)
            date_keys = ("pub_date (YYYY-MM-DD / YYYY-MM / YYYY)", "modified_date (optional)")
            if existing is None or sum(bool(row.get(key)) for key in date_keys) > sum(
                bool(existing.get(key)) for key in date_keys
            ):
                rows[digest] = row
    return rows


def pdf_source_dir_from_env(path: str | Path = ".env") -> Path:
    configured = os.environ.get("PDF_SOURCE_DIR", "").strip()
    if not configured:
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("PDF_SOURCE_DIR="):
                configured = line.split("=", 1)[1].strip().strip('"\'')
                break
    if not configured:
        raise RuntimeError("PDF_SOURCE_DIR is missing")
    source_dir = Path(configured)
    if not source_dir.is_dir():
        raise RuntimeError(f"PDF_SOURCE_DIR does not exist: {source_dir}")
    return source_dir


def _iso_mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")


def _qid_from_pdf_path(relative_path: Path) -> str:
    if len(relative_path.parts) < 2:
        return ""
    first = relative_path.parts[0]
    match = re.fullmatch(r"Q?(\d+)", first, re.IGNORECASE)
    return f"Q{int(match.group(1))}" if match else ""


def _pdf_dates_for_hash(
    digest: str, date_rows: Mapping[str, Mapping[str, str]], *, source_url: str = "", allow_url: bool = False
) -> tuple[str, str, str, str, str]:
    row = date_rows.get(digest, {})
    pub = str(row.get("pub_date (YYYY-MM-DD / YYYY-MM / YYYY)", "")).strip()
    modified = str(row.get("modified_date (optional)", "")).strip()
    method = "pdf_user_printed" if pub or modified else "unknown"
    if allow_url and not pub:
        from .dates import _url_date_candidates

        for candidate_method, candidate in _url_date_candidates(source_url, datetime.now(timezone.utc).year):
            parsed = parse_date_candidate(candidate)
            if parsed:
                pub = parsed.value.isoformat()
                method = candidate_method
                break
    effective = modified or pub
    return pub, modified, effective, "modified" if modified else ("pub" if pub else "none"), method


def group_pdf_candidates(candidates: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        grouped[str(candidate["sha256"])].append(dict(candidate))
    return dict(grouped)


def _pdf_link_basename(url: str) -> str:
    return unquote(Path(urlsplit(url).path).name).casefold()


def build_documents(
    *,
    raw_root: Path,
    manifest_rows: Sequence[Mapping[str, str]],
    source_rows: Sequence[Mapping[str, str]],
    reliability_table: Mapping[str, str],
    pdf_source_dir: Path,
    scanned_threshold: int,
    dry_run_limit: int | None = None,
) -> tuple[list[Document], dict[str, int], list[str]]:
    active_source_rows = [
        row for row in source_rows if row.get("include", "yes").strip().casefold() != "no"
    ]
    source_by_id = {row["url_id"]: row for row in active_source_rows}
    manifest_rows = [row for row in manifest_rows if row.get("url_id") in source_by_id]
    needs_user: list[str] = []
    docs: list[Document] = []
    manual_dir = raw_root / "manual"
    manual_ids = {path.stem for path in manual_dir.glob("*.html")} if manual_dir.exists() else set()
    known_ids = set(source_by_id)
    for unknown in sorted(manual_ids - known_ids):
        needs_user.append(f"Manual save {unknown}.html has no source manifest row; not ingested.")

    html_candidates = [row for row in manifest_rows if row.get("status") == "ok"]
    if dry_run_limit:
        wiki = [row for row in html_candidates if "wikipedia.org" in row.get("domain", "")][:3]
        other = [row for row in html_candidates if row not in wiki]
        html_candidates = [*wiki, *other[:12]]
    for row in sorted(html_candidates, key=lambda item: item["url_id"]):
        url_id = row["url_id"]
        manual_path = manual_dir / f"{url_id}.html"
        raw_path = manual_path if manual_path.exists() else raw_root / "web" / f"{url_id}.html"
        kind = "manual" if manual_path.exists() else "web"
        if not raw_path.exists():
            needs_user.append(f"{url_id}: stored HTML is missing; document skipped.")
            continue
        raw = raw_path.read_bytes()
        if kind == "web" and hashlib.sha256(raw).hexdigest() != row.get("sha256"):
            needs_user.append(f"{url_id}: stored HTML hash differs from the frozen manifest; document skipped.")
            continue
        charset_match = re.search(r"charset=([^;\s]+)", row.get("content_type", ""), re.IGNORECASE)
        charset = charset_match.group(1).strip('"\'') if charset_match else "utf-8"
        html = raw.decode(charset, errors="replace")
        blocks = clean_html(html, wikipedia="wikipedia.org" in row.get("domain", ""))
        if not blocks:
            needs_user.append(f"{url_id}: cleaning produced no text; document skipped.")
            continue
        source = source_by_id[url_id]
        if kind == "manual":
            retrieved = _iso_mtime(raw_path)
            dates = extract_dates(html, page_url=row["url"], retrieved_at=retrieved)
            pub, modified = dates.pub_date, dates.modified_date
            effective, effective_from = dates.effective_date, dates.effective_from
            date_method = dates.mod_method if modified else dates.pub_method
            reliability, issue = resolve_reliability(source, reliability_table)
            if issue:
                needs_user.append(issue)
        else:
            retrieved = row.get("retrieved_at", "")
            pub, modified = row.get("pub_date", ""), row.get("modified_date", "")
            effective, effective_from = row.get("effective_date", ""), row.get("effective_from", "none")
            date_method = row.get("mod_method") if modified else row.get("pub_method", "unknown")
            reliability = row.get("reliability", "")
        docs.append(
            Document(
                doc_id=f"W-{url_id}",
                source_kind=kind,
                source_id=url_id,
                sha256=hashlib.sha256(raw).hexdigest(),
                size_bytes=len(raw),
                blocks=blocks,
                title=document_title_from_html(
                    html, row.get("url", ""), blocks, wikipedia="wikipedia.org" in row.get("domain", "")
                ),
                url_ids=[url_id],
                qids=_split_semicolon(source.get("qids", "")),
                url=row.get("url", ""),
                retrieved_at=retrieved,
                pub_date=pub,
                modified_date=modified,
                effective_date=effective,
                effective_from=effective_from,
                date_method=date_method or "unknown",
                reliability=reliability or "Low",
            )
        )

    manual_pdf_dir = pdf_source_dir / "_manual_web_saves"
    manual_pdf_candidates: list[dict[str, Any]] = []
    if manual_pdf_dir.exists():
        for path in sorted(manual_pdf_dir.glob("U*.pdf"), key=lambda item: item.name.casefold()):
            url_id = path.stem
            source = source_by_id.get(url_id)
            if source is None:
                needs_user.append(f"Manual web save {path.name} has no active source row; not ingested.")
                continue
            manual_pdf_candidates.append(
                {
                    "kind": "manual_web_save",
                    "path": path,
                    "relative": path.relative_to(pdf_source_dir).as_posix(),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                    "qid": "",
                    "qids": _split_semicolon(source.get("qids", "")),
                    "retrieved_at": _iso_mtime(path),
                    "url_id": url_id,
                    "url": source.get("url", ""),
                    "reliability": source.get("reliability", ""),
                }
            )

    manual_url_ids = {item["url_id"] for item in manual_pdf_candidates}
    local_candidates: list[dict[str, Any]] = []
    for path in sorted(pdf_source_dir.rglob("*.pdf"), key=lambda item: item.as_posix().casefold()):
        relative = path.relative_to(pdf_source_dir)
        if relative.parts and relative.parts[0].casefold() == "_manual_web_saves":
            continue
        local_candidates.append(
            {
                "kind": "pdf_local",
                "path": path,
                "relative": relative.as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "qid": _qid_from_pdf_path(relative),
                "retrieved_at": _iso_mtime(path),
                "url_id": "",
                "url": "",
            }
        )
    web_pdf_candidates: list[dict[str, Any]] = []
    for row in manifest_rows:
        if row.get("url_id") in manual_url_ids:
            continue
        if row.get("status") != "not_html":
            continue
        path = raw_root / "web" / f"{row['url_id']}.html"
        if not path.exists() or not path.read_bytes()[:4] == b"%PDF":
            needs_user.append(f"{row['url_id']}: not_html bytes are not a readable PDF signature; skipped.")
            continue
        source = source_by_id[row["url_id"]]
        web_pdf_candidates.append(
            {
                "kind": "pdf_web",
                "path": path,
                "relative": "",
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "qid": "",
                "qids": _split_semicolon(source.get("qids", "")),
                "retrieved_at": row.get("retrieved_at", ""),
                "url_id": row["url_id"],
                "url": row.get("url", ""),
            }
        )
    grouped = group_pdf_candidates([*manual_pdf_candidates, *local_candidates, *web_pdf_candidates])
    if dry_run_limit:
        priority = sorted(
            grouped,
            key=lambda digest: (
                0 if any("/36/" in f"/{item.get('relative', '')}/" for item in grouped[digest]) else 1,
                0 if any(item["kind"] == "pdf_web" for item in grouped[digest]) else 1,
                digest,
            ),
        )
        keep_pdf = max(0, dry_run_limit - len(docs))
        grouped = {digest: grouped[digest] for digest in priority[:keep_pdf]}
    date_rows = load_pdf_dates(pdf_source_dir / "pdf_dates.xlsx")
    for digest in sorted(grouped):
        kind_order = {"manual_web_save": 0, "pdf_local": 1, "pdf_web": 2}
        items = sorted(
            grouped[digest],
            key=lambda item: (kind_order.get(item["kind"], 9), item["relative"], item["url_id"]),
        )
        primary = items[0]
        manual_items = [item for item in items if item["kind"] == "manual_web_save"]
        local_items = [item for item in items if item["kind"] == "pdf_local"]
        source_kind = "manual_web_save" if manual_items else ("pdf_local" if local_items else "pdf_web")
        primary = manual_items[0] if manual_items else (local_items[0] if local_items else primary)
        url_items = [item for item in items if item.get("url_id")]
        allow_url_date = not manual_items and not local_items and bool(url_items)
        source_url = url_items[0]["url"] if url_items else ""
        pub, modified, effective, effective_from, date_method = _pdf_dates_for_hash(
            digest, date_rows, source_url=source_url, allow_url=allow_url_date
        )
        try:
            blocks, n_pages, scanned, extraction_note = extract_pdf_blocks(
                primary["path"], scanned_threshold=scanned_threshold
            )
            status = "ok" if blocks else "empty"
        except Exception as exc:
            blocks, n_pages, scanned = [], 0, False
            status = "failed"
            extraction_note = f"{type(exc).__name__}: {exc}"
        doc_id = f"P-{digest[:16]}"
        qids = sorted(
            {
                *[item["qid"] for item in items if item.get("qid")],
                *[qid for item in items for qid in item.get("qids", [])],
            },
            key=_qid_sort,
        )
        pdf_paths = sorted(item["relative"] for item in local_items)
        url_ids = sorted({item["url_id"] for item in url_items})
        if status != "ok":
            needs_user.append(f"{doc_id}: PDF extraction {status} ({extraction_note or 'no text'}).")
        if scanned:
            needs_user.append(f"{doc_id}: scanned_suspect (< {scanned_threshold} extracted characters/page); no OCR run.")
        if not pub and not modified:
            needs_user.append(f"{doc_id}: PDF printed publication/modified date is unknown in pdf_dates.xlsx.")
        docs.append(
            Document(
                doc_id=doc_id,
                source_kind=source_kind,
                source_id=url_ids[0] if source_kind in {"pdf_web", "manual_web_save"} else doc_id,
                sha256=digest,
                size_bytes=int(primary["bytes"]),
                blocks=blocks,
                title=next(
                    (block.section for block in blocks if block.section),
                    Path(str(primary["path"])).stem,
                ),
                url_ids=url_ids,
                pdf_paths=pdf_paths,
                qids=qids,
                url=source_url,
                retrieved_at=primary["retrieved_at"],
                pub_date=pub,
                modified_date=modified,
                effective_date=effective,
                effective_from=effective_from,
                date_method=date_method,
                reliability=(primary.get("reliability") or "Low") if manual_items else "unrated",
                n_pages=n_pages,
                scanned_suspect=scanned,
                extraction_status=status,
                extraction_note=extraction_note,
            )
        )
    local_names = {Path(item["relative"]).name.casefold() for item in local_candidates}
    pdf_link_rows = [row for row in active_source_rows if row.get("is_pdf_link", "").casefold() == "yes"]
    unmatched_pdf_links = [
        row["url_id"]
        for row in pdf_link_rows
        if not _pdf_link_basename(row.get("url", ""))
        or _pdf_link_basename(row.get("url", "")) not in local_names
    ]
    if unmatched_pdf_links:
        needs_user.append(
            "Local copy could not be confirmed by exact filename for skipped PDF links: "
            + ", ".join(sorted(unmatched_pdf_links))
            + ". Verify manually; no source was added or substituted."
        )
    stats = {
        "pdf_links_skipped": sum(row.get("is_pdf_link", "").casefold() == "yes" for row in active_source_rows),
        "url_mentions": sum(int(row.get("n_questions", "0") or 0) for row in active_source_rows),
        "unique_urls": len(active_source_rows),
        "manual_web_save_files": len(manual_pdf_candidates),
        "local_pdf_files": len(local_candidates),
        "local_pdf_unique": len({item["sha256"] for item in local_candidates}),
        "web_pdf_files": len(web_pdf_candidates),
        "pdf_candidates": len(manual_pdf_candidates) + len(local_candidates) + len(web_pdf_candidates),
        "pdf_unique": len(
            {item["sha256"] for item in [*manual_pdf_candidates, *local_candidates, *web_pdf_candidates]}
        ),
        "web_pdf_duplicate_local": sum(
            1
            for item in web_pdf_candidates
            if item["sha256"] in {local["sha256"] for local in local_candidates}
        ),
        "pdf_link_local_confirmed": len(pdf_link_rows) - len(unmatched_pdf_links),
        "pdf_link_local_unconfirmed": len(unmatched_pdf_links),
    }
    return sorted(docs, key=lambda doc: doc.doc_id), stats, sorted(dict.fromkeys(needs_user))


def _split_semicolon(value: str) -> list[str]:
    return sorted(filter(None, (item.strip() for item in value.split(";"))), key=_qid_sort)


def _qid_sort(value: str) -> tuple[int, str]:
    match = re.fullmatch(r"Q(\d+)", value)
    return (int(match.group(1)), value) if match else (10**9, value)


def write_local_stores(
    documents: Sequence[Document],
    chunks: Sequence[Mapping[str, Any]],
    root: Path,
    *,
    variant_chunks: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    chunk_manifest: Mapping[str, Any] | None = None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if chunk_manifest is not None:  # Chunker settings of every written chunk store
        (root / "chunk_manifest.json").write_text(
            json.dumps(dict(chunk_manifest), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    with (root / "docs.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for doc in sorted(documents, key=lambda item: item.doc_id):
            record = {
                "doc_id": doc.doc_id,
                "source_kind": doc.source_kind,
                "source_id": doc.source_id,
                "title": doc.title,
                "url": doc.url,
                "retrieved_at": doc.retrieved_at,
                "pub_date": doc.pub_date,
                "modified_date": doc.modified_date,
                "effective_date": doc.effective_date,
                "effective_from": doc.effective_from,
                "date_method": doc.date_method,
                "reliability": doc.reliability,
                "pages": [
                    {"page": block.page, "section": block.section, "text": block.text}
                    for block in doc.blocks
                ],
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    # The canonical retrieval path must always be refreshed.  Named variant
    # stores are additional audit/ablation artifacts, never a replacement that
    # can leave an older chunks.jsonl silently active.
    stores = {"": chunks, **(variant_chunks or {})}
    for variant, records in sorted(stores.items()):
        filename = f"chunks_{variant}.jsonl" if variant else "chunks.jsonl"
        with (root / filename).open("w", encoding="utf-8", newline="\n") as handle:
            for chunk in sorted(records, key=lambda item: item["chunk_id"]):
                if "qids" in chunk:
                    raise ValueError("qids must never appear in the retrieval chunk store")
                handle.write(json.dumps(dict(chunk), ensure_ascii=False, sort_keys=True) + "\n")
    with (root / "provenance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROVENANCE_FIELDS, lineterminator="\n")
        writer.writeheader()
        for doc in sorted(documents, key=lambda item: item.doc_id):
            writer.writerow(
                {
                    "doc_id": doc.doc_id,
                    "source_kind": doc.source_kind,
                    "url_ids": ";".join(doc.url_ids),
                    "pdf_paths": ";".join(doc.pdf_paths),
                    "qids": ";".join(doc.qids),
                }
            )


def write_doc_manifest(
    documents: Sequence[Document], chunk_counts: Mapping[str, int], path: str | Path
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        for doc in sorted(documents, key=lambda item: item.doc_id):
            text = doc.text
            writer.writerow(
                {
                    "doc_id": doc.doc_id,
                    "source_kind": doc.source_kind,
                    "source_id": doc.source_id,
                    "url_ids": ";".join(doc.url_ids),
                    "sha256": doc.sha256,
                    "bytes": doc.size_bytes,
                    "n_pages": doc.n_pages,
                    "n_chars": len(text),
                    "n_words": len(text.split()),
                    "n_chunks": chunk_counts.get(doc.doc_id, 0),
                    "scanned_suspect": "yes" if doc.scanned_suspect else "no",
                    "pub_date": doc.pub_date,
                    "modified_date": doc.modified_date,
                    "effective_date": doc.effective_date,
                    "effective_from": doc.effective_from,
                    "date_method": doc.date_method,
                    "reliability": doc.reliability,
                    "extraction_status": doc.extraction_status,
                    "extraction_note": doc.extraction_note,
                }
            )


def build_report(
    documents: Sequence[Document], chunks: Sequence[Mapping[str, Any]], stats: Mapping[str, int], needs_user: Sequence[str]
) -> str:
    kinds = Counter(doc.source_kind for doc in documents)
    reliability = Counter(doc.reliability for doc in documents)
    date_by_kind: dict[str, tuple[int, int]] = {}
    for kind in sorted(kinds):
        subset = [doc for doc in documents if doc.source_kind == kind]
        date_by_kind[kind] = (sum(bool(doc.effective_date) for doc in subset), len(subset))
    lengths = sorted(int(chunk["n_words"]) for chunk in chunks)
    def percentile(fraction: float) -> int:
        return lengths[min(len(lengths) - 1, round((len(lengths) - 1) * fraction))] if lengths else 0
    scanned = [doc.doc_id for doc in documents if doc.scanned_suspect]
    failed = [doc.doc_id for doc in documents if doc.extraction_status != "ok"]
    lines = [
        "# corpus build",
        "",
        "All cleaned document text, PDF extracts, chunks and provenance remain local-only under `data/corpus/`. The committed manifest and this report contain metadata and aggregate counts only.",
        "",
        "## Deduplication",
        "",
        f"- Step 1 — `.pdf` links skipped in scenario A: **{stats['pdf_links_skipped']}**.",
        f"  Exact-filename local copy confirmed: **{stats['pdf_link_local_confirmed']}**; unconfirmed and routed to NEEDS-USER: **{stats['pdf_link_local_unconfirmed']}**.",
        f"- Step 2 — URL mentions collapsed: **1,684 → {stats['unique_urls']} unique URLs** (**{1684 - stats['unique_urls']} removed**; 3 normalization merges).",
        f"- Step 3 — local PDFs: **{stats['local_pdf_files']} files → {stats['local_pdf_unique']} unique hashes**; local+: **{stats['pdf_candidates']} candidates → {stats['pdf_unique']} unique hashes** (**{stats['pdf_candidates'] - stats['pdf_unique']} removed**). PDFs equal to a local PDF: **{stats['web_pdf_duplicate_local']}**.",
        "- No near-duplicate or content-similarity deduplication was used.",
        "",
        "## Documents and chunks",
        "",
        "| Source kind | Documents |",
        "|---|---:|",
    ]
    lines.extend(f"| {kind} | {count} |" for kind, count in sorted(kinds.items()))
    lines.extend(
        [
            "",
            f"Total documents: **{len(documents)}**. Total chunks: **{len(chunks)}**.",
            f"Chunk words: min **{min(lengths) if lengths else 0}**, p25 **{percentile(.25)}**, median **{percentile(.5)}**, p75 **{percentile(.75)}**, max **{max(lengths) if lengths else 0}**.",
            "",
            "## Effective-date coverage by source kind",
            "",
            "| Source kind | Dated | Total | Percent |",
            "|---|---:|---:|---:|",
        ]
    )
    for kind, (dated, total) in date_by_kind.items():
        lines.append(f"| {kind} | {dated} | {total} | {(100 * dated / total):.1f}% |")
    lines.extend(["", "## Reliability", "", "| Reliability | Documents |", "|---|---:|"])
    lines.extend(f"| {tier} | {count} |" for tier, count in sorted(reliability.items()))
    lines.extend(["", "## PDF extraction flags", "", f"Scanned suspects ({len(scanned)}): {', '.join(scanned) if scanned else 'None.'}", "", f"Failed/empty PDFs ({len(failed)}): {', '.join(failed) if failed else 'None.'}"])
    lines.extend(["", "## Preliminary chunk-level coverage", "", "Generated separately in `data/raw/coverage_chunks.csv` from current pre-freeze gold/aliases. Results are preliminary; final coverage runs freeze."])
    lines.extend(["", "## NEEDS-USER", ""])
    lines.extend(f"- {item}" for item in needs_user) if needs_user else lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def hash_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.as_posix()):
        digest.update(path.read_bytes())
    return digest.hexdigest()
