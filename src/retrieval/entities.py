"""Shared question-entity extractor (review #16).

One extractor for every system, the evidence budget (`src.retrieval.budget`), and
coverage. Input is the **question text only** — never gold, aliases or question ids (AGENTS.md
"No answer leakage").

Rule: maximal runs of capitalised words are candidate entities. A trailing astronomical star
marker is retained (for example ``Sgr A*``); it is part of the canonical name, not punctuation.
Leading function/question words
("Which", "Was", "What", "How", "The", …) are stripped from a run, so a sentence-initial word is
not glued to a following proper noun ("Which Jupiter moon" → "Jupiter", "Was Michael Collins" →
"Michael Collins"). A possessive "'s" is dropped; runs that are only function words or month
names are not entities. Duplicates (case-insensitive) are kept once, in order of appearance.

Option (switch `question_analysis.strip_leading_function_words`, absent = false): a multi-word
candidate that still starts with a word of `question_analysis.leading_function_words` (e.g.
"Between Zorva" from "Between Zorva and Quell, …") loses that word, repeatedly while it stays
multi-word; a candidate that becomes empty or already extracted is dropped. A candidate that is
an exact registry name or alias (`is_known`, checked first) is kept unchanged, and single-word
names are never touched. The same settings reach budget(q), S2 and S3, so all three see
the same entity list. With the switch off the result equals the extractor before this option.

Option (code 1–2; each switch absent = off = extractor before this option):
- **entity adjectives** (`question_analysis.entity_adjectives`: adjective -> registry name; empty
  map = off): a whole-word, case-insensitive match of a key adds the mapped registry name as an
  entity at that position ("Zorvian moons" -> "Zorva"); the adjective itself is not an entity, so
  a capitalised run is split at it.
- **sentence-initial unknown word** (`question_analysis.drop_initial_unknown_word`): a
  single-word candidate that starts the question (after a leading quote or bracket) is dropped
  when it is not an exact registry name or alias (`is_known`); "Rank the …" gives no entity.
  Multi-word candidates are unchanged. Without a registry lookup the rule is inactive.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


LOG = logging.getLogger(__name__)


FUNCTION_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "before", "by", "can", "could", "did", "do", "does",
    "excluding", "for", "from", "had", "has", "have", "how", "in", "is", "list", "name", "of",
    "on", "order", "the", "to", "was", "were", "what", "when", "where", "which", "who", "whom",
    "whose", "why", "with",
})
MONTH_NAMES = frozenset({
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
})
_CAPITALISED_WORD = r"[A-Z][A-Za-z0-9'-]*\*?"
# The question start after optional whitespace and leading quotes/brackets.
_INITIAL = re.compile(r"""\s*(?:["'“‘«(\[{]\s*)*""")
# A capitalised word inside a hyphenated common term (``near-Earth``, ``super-Earth``)
# is not a standalone named entity.
_CAPITALISED_RUN = re.compile(rf"(?<![\w-]){_CAPITALISED_WORD}(?:\s+{_CAPITALISED_WORD})*")


KnownName = Callable[[str], Any]  # registry lookup (e.g. KnowledgeGraph.resolve); truthy = known


@dataclass(frozen=True)
class EntitySettings:
    """settings of the shared extractor (`question_analysis:` in config.yaml)."""

    strip_leading_function_words: bool = False
    leading_function_words: frozenset[str] = frozenset()
    # Normalised adjective -> registry name (empty = off).
    entity_adjectives: Mapping[str, str] = field(default_factory=dict)
    drop_initial_unknown_word: bool = False

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "EntitySettings":
        qa = config.get("question_analysis") or {}
        return cls(
            strip_leading_function_words=bool(qa.get("strip_leading_function_words", False)),
            leading_function_words=frozenset(
                _normalize(w) for w in (qa.get("leading_function_words") or ())),
            entity_adjectives={_normalize(a): str(name).strip()
                               for a, name in (qa.get("entity_adjectives") or {}).items()
                               if _normalize(a) and str(name or "").strip()},
            drop_initial_unknown_word=bool(qa.get("drop_initial_unknown_word", False)),
        )


def _resolve_config_path(config: str | Path | None, root: str | Path) -> tuple[Path, Path]:
    root_path = Path(root).resolve()
    path = Path(config) if config is not None else Path("config.yaml")
    if not path.is_absolute():
        path = root_path / path
    return path.resolve(), root_path


@lru_cache(maxsize=None)
def _entity_context_from_path(config_path: str, root: str) -> tuple[EntitySettings, KnownName | None]:
    """Cached config-path implementation of :func:`default_entity_context`."""
    from src.config import load_config

    path = Path(config_path)
    if not path.is_file():
        LOG.warning("entity context config is missing at %s; registry name lookup is unavailable", path)
        return EntitySettings(), None
    config = load_config(path)
    return _entity_context_from_mapping(config, Path(root))


def _entity_context_from_mapping(
    config: Mapping[str, Any], root: Path
) -> tuple[EntitySettings, KnownName | None]:
    settings = EntitySettings.from_config(config)
    kg = config.get("kg") or {}
    manifest = Path(str(kg.get("manifest", "")))
    manifest = manifest if manifest.is_absolute() else root / manifest
    if not str(kg.get("manifest", "")) or not manifest.is_file():
        LOG.warning("KG build is missing at %s; registry name lookup is unavailable", manifest)
        return settings, None
    from src.kg.query import KnowledgeGraph

    try:
        graph = KnowledgeGraph.from_config(config, root=root)
    except FileNotFoundError as exc:
        LOG.warning("KG build is incomplete (%s); registry name lookup is unavailable", exc)
        return settings, None
    return settings, graph.resolve


def default_entity_context(
    config: Mapping[str, Any] | str | Path | None = None, root: str | Path = "."
) -> tuple[EntitySettings, KnownName | None]:
    """Shared default extractor context: config settings plus the built registry lookup.

    Path/default-config calls are cached by resolved config path and root. A supplied mapping is
    used directly (and is not cached). If the KG build is absent, extraction keeps the configured
    settings, logs a warning and falls back to the pre-context behaviour (`is_known=None`).
    """
    if isinstance(config, Mapping):
        return _entity_context_from_mapping(config, Path(root).resolve())
    path, root_path = _resolve_config_path(config, root)
    return _entity_context_from_path(str(path), str(root_path))


def default_entity_settings() -> EntitySettings:
    """Backward-compatible settings accessor backed by the shared default context."""
    return default_entity_context()[0]


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()


def question_entities(
    question: str, settings: EntitySettings | None = None, is_known: KnownName | None = None
) -> list[str]:
    """Return the proper-noun entities of a question text (see module docstring). `settings`
    default to config.yaml; `is_known` marks exact registry names/aliases."""
    if settings is None and is_known is None:
        settings, is_known = default_entity_context()
    elif settings is None:
        settings = default_entity_settings()
    adjectives = _adjective_spans(question, settings.entity_adjectives)
    initial = _INITIAL.match(question).end()
    items: list[tuple[int, str]] = [(start, name) for start, _, name in adjectives]
    for run in _CAPITALISED_RUN.finditer(question):
        for _, words in _segments(run, adjectives):
            while words and _normalize(words[0][1]) in FUNCTION_WORDS:
                words.pop(0)
            if not words:
                continue
            first = words[0][0]
            texts = [w for _, w in words]
            if settings.strip_leading_function_words:
                texts = _strip_leading(texts, settings.leading_function_words, is_known)
            token = re.sub(r"(?:['’]s)$", "", " ".join(texts), flags=re.IGNORECASE)
            if (settings.drop_initial_unknown_word and is_known is not None and first == initial
                    and len(texts) == 1 and not is_known(token)):
                continue  # Sentence-initial single word that is not a registry name
            items.append((first, token))
    entities: list[str] = []
    seen: set[str] = set()
    for _, token in sorted(items, key=lambda item: item[0]):
        key = _normalize(token)
        if not key or key in FUNCTION_WORDS or key in MONTH_NAMES or key in seen:
            continue
        seen.add(key)
        entities.append(token)
    return entities


def _adjective_spans(question: str, adjectives: Mapping[str, str]) -> list[tuple[int, int, str]]:
    """(start, end, registry name) of every whole-word, case-insensitive adjective match."""
    if not adjectives:
        return []
    keys = sorted(adjectives, key=len, reverse=True)
    pattern = re.compile(r"(?<![\w-])(?:" + "|".join(r"\s+".join(map(re.escape, k.split())) for k in keys)
                         + r")(?:['’]s)?(?![\w-])", re.IGNORECASE)
    return [(m.start(), m.end(), adjectives[_normalize(re.sub(r"['’]s$", "", m.group(0)))])
            for m in pattern.finditer(question)]


def _segments(run: re.Match[str], adjectives: Sequence[tuple[int, int, str]]
              ) -> list[tuple[int, list[tuple[int, str]]]]:
    """Words (start, text) of a capitalised run, split into segments at adjective matches;
    without adjectives the whole run is one segment."""
    words = [(run.start() + m.start(), m.group(0)) for m in re.finditer(r"\S+", run.group(0))]
    segments: list[list[tuple[int, str]]] = [[]]
    for start, word in words:
        if any(a <= start < b for a, b, _ in adjectives):
            segments.append([])
        else:
            segments[-1].append((start, word))
    return [(seg[0][0], seg) for seg in segments if seg]


def _strip_leading(words: list[str], leading: frozenset[str], is_known: KnownName | None) -> list[str]:
    """Drop listed leading words of a multi-word candidate unless it is a registry name."""
    while len(words) > 1 and _normalize(words[0]) in leading:
        if is_known is not None and is_known(re.sub(r"(?:['’]s)$", "", " ".join(words), flags=re.IGNORECASE)):
            break
        words = words[1:]
    return words
