"""Rule-based question analysis (proposal §6.2, §6.5, §6.8.1).

`analyze(question_text) -> QuestionAnalysis`. The question text is the only input — never gold,
aliases, gold_type, match rules, fact clusters or question ids (AGENTS.md "No answer leakage").
The lexicons live in config.yaml `question_analysis:` and are written from domain vocabulary and
the KG schema (`kg.attributes`, `kg.categories`), not from the benchmark questions ("No question
peeking"); they are tuned on dev-tune only.

- **entities**: the shared extractor `question_entities` minus the Solar-System scope phrase
  and capitalised words that belong to a matched category phrase ("Kuiper Belt objects").
- **category**: the first category phrase (singular or plural) from
  `question_analysis.categories`; a mid-sentence match that is itself an extracted proper noun
  ("the Moon") is a name, not a category.
- **scope_solar_system**: the text says "Solar System" (a plain "planet(s)" includes
  exoplanets, so only the scope phrase restricts the registry lookup).
- **attribute**: the first phrase from `question_analysis.attribute_synonyms` (one of
  `kg.attributes` or `kg.record_attributes`); the first synonym of that attribute is the
  S2 **predicate** keyword. A word in both lexicons is the category right after
  which/what/list/name ("Which moons …") and the attribute otherwise ("How many moons does …").
  A category word inside a longer record-attribute phrase ("the most distant galaxy") is both:
  the category names the record's class (the primary route) and the record phrase is
  the attribute (secondary aid).
- **second_attribute** / **second_predicate**: when the first attribute is a membership
  attribute (`kg.membership_attributes`, only while `kg.category_keep_membership_facts` is on),
  the next attribute phrase with a different attribute (same category rule) and its first
  synonym — "recognized … radius" → classification + mean_radius — so the membership word does
  not hide the attribute asked about. S2 adds the second keyword to its query and predicate
  check, S3 keeps the second attribute's facts (same analysis for both, parity). `attribute` /
  `predicate` are unchanged by it; switch off → None.
- **target**: `resolve_target_date` (value + range/direction).
- **reference_entities**: entities that occur only inside a comparison phrase — right
  after "than" / "compared to|with" / "relative to" ("fewer moons than Mars", "larger than Earth's
  Moon"), or as a possessive followed by such a phrase ("Jupiter's mass than …"). Generic wording
  rule, no lists. They stay in `entities` (their facts are evidence) but do not block expansion.
- **candidates**: when no entity other than a reference entity (§6.6, e.g. the Sun, or a
  comparison reference above) is named and a category is found, the members of that category's
  registry categories (`solar_system` list when scoped), from the KG registry — labels only,
  never values. `evidence_names` = candidates + comparison references for evidence selection;
  budget n is decided separately by the closed-class rule.

Option (rules must survive paraphrases):
- **lemma matching** (`question_analysis.lemma_matching`): exact phrase matches keep
  priority; then a fallback on normalised tokens (lowercase, punctuation/hyphen folding, simple
  inflection folding detect/detected/detection/detecting → one stem) where a multi-word entry
  matches when all its content tokens occur, in any order, within a short window
  (`lemma_window_extra` extra tokens; `lemma_stopwords` are not content tokens). The method of
  every attribute/category match is logged (`exact` / `lemma`).
- **generic record detection** (`question_analysis.generic_record_detection`): a record
  cue (`question_analysis.record_cues`, ordinal/superlative words) and a class term (category
  lexicon) in the question, any order. When no record phrase matched: exactly one record
  attribute whose `kg.record_attribute_meta` {cue, class} fits → that attribute (route `meta`);
  none or several fit and no other attribute was found → route `class`: S3 sends every record
  fact of the class members (`record_classes`). The phrase lexicon stays as the exact path
  (route `phrase`); phrases longer than `long_phrase_warn_tokens` tokens are logged as likely
  copied question wording (`AnalysisSettings.long_phrases`). `record_keywords` (the cue and class
  words) are S2's extra query terms when the route fired (parity).

Option (a–c, `question_analysis.additive_record_routes`; off = the earlier behaviour):
- a record route never replaces what the question asked for. Route `meta` with an analysed
  ordinary attribute keeps that attribute as `attribute`; with named entities (non-reference,
  not comparison references) the entity path stays. In both cases the fitted record attribute
  goes in `record_attribute` and S3 appends its facts after the primary path. With neither, the
  record attribute is the attribute (as before) and `record_attribute` stays empty.
- route `class` does not fire when the question names entities (comparison between them).
- the {cue, class} fit and the class route use the matched class terms' own class keys (union of
  `registry` and `solar_system`), not only the scoped table, so a question that mentions or
  excludes "our Solar System" still fits a non-solar class. The class route's member classes
  still follow the scope rule (scoped table when the question says "Solar System").

Option (`question_analysis.multi_attribute`, cap `max_attributes`; off = `(attribute)`):
- **attributes**: the primary `attribute` (choice unchanged: count priority, record meta, membership
  logic) followed by every other usable attribute match in text order (non-overlapping, not inside
  the category term, same rules as before), deduplicated and capped; **predicates** = their first
  synonyms. S3 uses their union where it used `attribute`, S2 queries all predicates (parity).

Option (code 3–4; each switch absent = off = behaviour before this option; code 1–2 live in the shared
extractor `src.retrieval.entities`):
- **common-noun guard** (`question_analysis.lowercase_category_term_not_entity`): a registry
  mention whose every occurrence is lower case, matches its registry label only case-insensitively
  and equals a category term (singular or plural) is not an entity ("moon count" with a registry
  entity "Moon"); a capitalised mention ("Earth's Moon") is unchanged. Needs the registry's
  `mention_spans`.
- **record-fit tie-break** (`question_analysis.record_fit_main_category`): when several record
  attributes fit cue + class, those whose class equals the main `category` (first category match)
  are kept; exactly one left → route `meta` as a single fit, otherwise the old behaviour.

Option (`question_analysis.attribute_not_inside_entity`; absent = off = behaviour before this option):
an attribute match (exact or lemma, any of `attributes`) whose words all lie inside an extracted
entity name or a registry label (name or alias) of a kept registry mention is dropped ("the
TORQUE instrument" ≠ a torque attribute). A phrase only partly inside a name still matches.
Category terms are unchanged.

Option (follow-up, `question_analysis.record_core_terms`; absent = off = behaviour before this option):
a record attribute may carry short `core` terms in `kg.record_attribute_meta` (lemma-matched).
When several records fit cue + class, those whose core term is in the text are kept (if any);
when the question has no class term, a cue + the core term of exactly one record fits it
(route `meta`, additive as above). Matched core words join `record_keywords`.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from src.config import load_config
from src.retrieval.entities import EntitySettings, question_entities
from src.temporal.target_date import TargetDate, resolve_target_date


LOG = logging.getLogger(__name__)

# Text right before a category word that marks it as the thing asked for.
_SELECTOR = re.compile(r"\b(?:which|what|list|name)\s+(?:of\s+)?(?:the\s+|our\s+)?$", re.IGNORECASE)
# comparison marker right before an entity ("than Mars", "compared to the Earth's").
_COMPARISON_BEFORE = re.compile(
    r"\b(?:than|compared\s+(?:to|with)|relative\s+to)\s+(?:that\s+of\s+|those\s+of\s+)?(?:the\s+)?$",
    re.IGNORECASE,
)
# ... or after a possessive entity, within the next few words ("Jupiter's mass than …").
_COMPARISON_AFTER = re.compile(
    r"^['’]s\b(?:\s+[\w-]+){0,4}?\s+(?:than|compared\s+(?:to|with)|relative\s+to)\b", re.IGNORECASE
)


class Registry(Protocol):
    """What the analysis needs from the KG registry (`src.kg.query.KnowledgeGraph`)."""

    def members(self, category: str) -> list[str]: ...


def _norm(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def comparison_references(text: str, entities: Sequence[str]) -> tuple[str, ...]:
    """Entities whose every occurrence in `text` sits inside a comparison phrase."""
    found: list[str] = []
    for entity in entities:
        words = [re.escape(w) for w in entity.split()]
        pattern = re.compile(r"(?<![\w-])" + r"\s+".join(words) + r"(?![\w-])", re.IGNORECASE)
        spans = list(pattern.finditer(text))
        if spans and all(
            _COMPARISON_BEFORE.search(text[: m.start()]) or _COMPARISON_AFTER.match(text[m.end():])
            for m in spans
        ):
            found.append(entity)
    return tuple(found)


def _plural_forms(term: str) -> list[str]:
    """Singular term → singular + plural forms of its last word (-s, -es, -y → -ies)."""
    words = term.split()
    last = words[-1]
    forms = [last, last + "s", last + "es"]
    if last.endswith("y"):
        forms.append(last[:-1] + "ies")
    return [" ".join([*words[:-1], form]) for form in dict.fromkeys(forms)]


def _phrase_pattern(phrases: Sequence[str]) -> re.Pattern[str]:
    """Whole-word, case-insensitive alternation; longest phrase first; spaces/hyphens flexible."""
    parts = []
    for phrase in sorted(set(phrases), key=len, reverse=True):
        words = [re.escape(w) for w in re.split(r"[\s-]+", phrase.strip()) if w]
        parts.append(r"[\s-]+".join(words))
    return re.compile(r"(?<![\w-])(?:" + "|".join(parts) + r")(?![\w-])", re.IGNORECASE)


@dataclass(frozen=True)
class Match:
    key: str
    text: str
    start: int
    end: int
    method: str = "exact"  # "exact" phrase or "lemma" token-set fallback
    parts: tuple[tuple[int, int], ...] = ()  # Spans of the matched tokens (lemma matches)

    def overlaps(self, other: "Match") -> bool:
        return self.start < other.end and other.start < self.end

    def strictly_contains(self, other: "Match") -> bool:
        return self.start <= other.start and other.end <= self.end and (self.end - self.start) > (other.end - other.start)


_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


def lemma(word: str) -> str:
    """Light English inflection folding: lowercase, possessive dropped, then one suffix
    (-ies → -y, -ions/-ion, -ings/-ing, -ed, -es, -s) and a final -e removed, so detect / detects /
    detected / detecting / detection share one stem and image / imaged / imaging do too. A stem is
    kept at ≥ 3 letters; short words and numbers are unchanged."""
    w = re.sub(r"['’]s?$", "", word.casefold())
    if len(w) <= 3 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    for suffix in ("ions", "ion", "ings", "ing", "ed", "es"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: -len(suffix)]
            break
    else:
        if w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


def lemma_tokens(text: str) -> list[tuple[str, int, int]]:
    """(lemma, start, end) of every word token; punctuation and hyphens separate tokens."""
    return [(lemma(m.group(0)), m.start(), m.end()) for m in _TOKEN.finditer(text)]


@dataclass(frozen=True)
class LemmaSettings:
    """fallback settings (`question_analysis.lemma_*`); `enabled=False` = exact only."""

    enabled: bool = False
    window_extra: int = 3
    stopwords: frozenset[str] = frozenset()

    def content(self, phrase: str) -> tuple[str, ...]:
        """Content-token lemmas of a lexicon phrase (stopwords dropped, order kept, unique)."""
        words = (m.group(0) for m in _TOKEN.finditer(phrase))
        return tuple(dict.fromkeys(lemma(w) for w in words if w.casefold() not in self.stopwords))


def _lemma_matches(text: str, lexicon: Mapping[str, Sequence[str]], lemmas: LemmaSettings) -> list[Match]:
    """Token-set matches: every content lemma of a phrase within `len + window_extra` tokens,
    any order; the shortest window per start token. Spans run from the first to the last token."""
    tokens = lemma_tokens(text)
    found: list[Match] = []
    for key, phrases in lexicon.items():
        for phrase in dict.fromkeys(phrases):
            wanted = lemmas.content(phrase)
            if not wanted:
                continue
            width = len(wanted) + (lemmas.window_extra if len(wanted) > 1 else 0)
            for i, (word, _, _) in enumerate(tokens):
                if word not in wanted:
                    continue
                seen: dict[str, tuple[int, int]] = {}
                for j in range(i, min(len(tokens), i + width)):
                    if tokens[j][0] in wanted and tokens[j][0] not in seen:
                        seen[tokens[j][0]] = (tokens[j][1], tokens[j][2])
                    if len(seen) == len(wanted):
                        start, end = tokens[i][1], tokens[j][2]
                        found.append(Match(key, text[start:end], start, end, "lemma", tuple(seen.values())))
                        break
    return found


def _find(text: str, lexicon: Mapping[str, Sequence[str]], lemmas: LemmaSettings | None = None,
          blocked: Sequence[tuple[int, int]] = (), blocked_for: Callable[[str], Sequence[tuple[int, int]]] | None = None,
          whole_span: bool = True) -> list[Match]:
    """All non-overlapping lexicon matches in text order (earliest, then longest, wins). With
    `lemmas.enabled`, token-set matches fill in where no exact match lies (exact first); a
    token-set match never uses a word inside an entity name (`blocked` spans: "the Moon" is a
    name, not the word "moons"); `blocked_for(key)` adds spans for one lexicon key only. With
    `whole_span=False` only the matched words are checked, so a match may span a name ("date of
    Zorvane's discovery")."""
    found: list[Match] = []
    for key, phrases in lexicon.items():
        for m in _phrase_pattern(phrases).finditer(text):
            found.append(Match(key, m.group(0), m.start(), m.end()))
    kept = _non_overlapping(found)
    if lemmas is not None and lemmas.enabled:
        def free(m: Match) -> bool:
            spans = [*blocked, *(blocked_for(m.key) if blocked_for else ())]
            words = [(m.start, m.end)] if whole_span else m.parts
            return not any(a < end and start < b for a, b in words for start, end in spans)

        candidates = [m for m in _lemma_matches(text, lexicon, lemmas) if free(m)]
        extra = [m for m in _non_overlapping(candidates) if not any(m.overlaps(k) for k in kept)]
        kept = sorted(kept + extra, key=lambda m: m.start)
    return kept


def _name_spans(text: str, names: Sequence[str]) -> list[tuple[int, int]]:
    """Character spans of entity names in `text` (whole words, case-insensitive)."""
    spans: list[tuple[int, int]] = []
    for name in names:
        words = [re.escape(w) for w in str(name).split()]
        if words:
            pattern = r"(?<![\w-])" + r"\s+".join(words) + r"(?![\w-])"
            spans.extend((m.start(), m.end()) for m in re.finditer(pattern, text, re.IGNORECASE))
    return spans


def _inside_spans(text: str, match: Match, spans: Sequence[tuple[int, int]]) -> bool:
    """Every word token of `match` (its matched tokens for a lemma match) lies inside
    one of `spans`. A phrase only partly inside a name ("<Name> constant") is not inside."""
    parts = match.parts or ((match.start, match.end),)
    words = [(start + m.start(), start + m.end()) for start, end in parts
             for m in _TOKEN.finditer(text[start:end])]
    return bool(words) and all(any(a <= ws and we <= b for a, b in spans) for ws, we in words)


def _non_overlapping(found: list[Match]) -> list[Match]:
    found = sorted(found, key=lambda m: (m.start, -(m.end - m.start)))
    kept: list[Match] = []
    for m in found:
        if not any(m.overlaps(k) for k in kept):
            kept.append(m)
    return kept


@dataclass(frozen=True)
class AnalysisSettings:
    """`question_analysis:` (+ `kg.attributes`, `kg.categories`) from config.yaml."""

    category_terms: Mapping[str, tuple[str, ...]]
    category_registry: Mapping[str, tuple[str, ...]]
    category_solar_system: Mapping[str, tuple[str, ...]]
    solar_system_phrases: tuple[str, ...]
    reference_entities: frozenset[str]
    attribute_synonyms: Mapping[str, tuple[str, ...]]
    known_categories: frozenset[str]
    record_attributes: frozenset[str] = frozenset()  # keys of kg.record_attributes
    count_attributes: frozenset[str] = frozenset()  # kg.attributes whose schema kind is count
    # Kg.membership_attributes while kg.category_keep_membership_facts is on, else empty.
    membership_attributes: frozenset[str] = frozenset()
    lemmas: LemmaSettings = LemmaSettings()
    # Cue -> question forms, record attribute -> (cue, kg category); off = empty.
    generic_record_detection: bool = False
    record_cues: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    record_meta: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    long_phrases: tuple[str, ...] = ()  # lexicon phrases over long_phrase_warn_tokens
    additive_record_routes: bool = False  # A–c
    count_construction_priority: bool = False
    count_construction_patterns: tuple[str, ...] = ()
    multi_attribute: bool = False
    max_attributes: int = 3
    entities: EntitySettings = EntitySettings()  # Shared-extractor settings
    lowercase_category_term_not_entity: bool = False
    record_fit_main_category: bool = False
    attribute_not_inside_entity: bool = False
    # Record attribute -> short core terms (`kg.record_attribute_meta` `core`) while
    # `question_analysis.record_core_terms` is on, else empty.
    record_core: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "AnalysisSettings":
        qa, kg = config["question_analysis"], config["kg"]
        categories = qa["categories"]
        attributes = {str(a): tuple(str(p) for p in phrases) for a, phrases in qa["attribute_synonyms"].items()}
        records = frozenset(str(r) for r in (kg.get("record_attributes") or {}))
        unknown = sorted(set(attributes) - set(kg["attributes"]) - records)
        if unknown:
            raise ValueError("question_analysis.attribute_synonyms: not in kg.attributes or "
                             f"kg.record_attributes: {unknown}")
        empty = sorted(a for a, phrases in attributes.items() if not phrases)
        if empty:
            raise ValueError(f"question_analysis.attribute_synonyms: no phrases for {empty}")
        cues = {str(c): tuple(str(f) for f in forms) for c, forms in (qa.get("record_cues") or {}).items()}
        meta = {str(r): (str(spec["cue"]), str(spec["class"]))
                for r, spec in (kg.get("record_attribute_meta") or {}).items()}
        problems = [f"{r}: not in kg.record_attributes" for r in meta if r not in records]
        problems += [f"{r}: cue {c!r} not in question_analysis.record_cues" for r, (c, _) in meta.items()
                     if c not in cues]
        problems += [f"{r}: class {k!r} not in kg.categories" for r, (_, k) in meta.items()
                     if k not in set(map(str, kg["categories"]))]
        core = {str(r): tuple(str(t) for t in (spec.get("core") or ()))
                for r, spec in (kg.get("record_attribute_meta") or {}).items()
                if qa.get("record_core_terms", False) and spec.get("core")}
        if problems:
            raise ValueError("kg.record_attribute_meta:\n" + "\n".join(problems))
        limit = int(qa.get("long_phrase_warn_tokens", 6))
        long_phrases = tuple(f"{a}: {p}" for a, phrases in attributes.items() for p in phrases
                             if len(p.split()) > limit)
        if long_phrases:
            LOG.warning("attribute phrases longer than %d tokens (likely copied question wording): %s",
                        limit, "; ".join(long_phrases))
        return cls(
            category_terms={c: tuple(_plural_forms_all(spec["terms"])) for c, spec in categories.items()},
            category_registry={c: tuple(spec["registry"]) for c, spec in categories.items()},
            category_solar_system={c: tuple(spec["solar_system"]) for c, spec in categories.items()},
            solar_system_phrases=tuple(str(p) for p in qa["solar_system_phrases"]),
            reference_entities=frozenset(_norm(e) for e in qa["reference_entities"]),
            attribute_synonyms=attributes,
            known_categories=frozenset(str(c) for c in kg["categories"]),
            record_attributes=records,
            count_attributes=frozenset(
                str(a) for a, spec in kg["attributes"].items()
                if isinstance(spec, Mapping) and str(spec.get("kind", "")) == "count"
            ),
            membership_attributes=frozenset(str(a) for a in (kg.get("membership_attributes") or ()))
            if kg.get("category_keep_membership_facts", False) else frozenset(),
            lemmas=LemmaSettings(
                enabled=bool(qa.get("lemma_matching", False)),
                window_extra=int(qa.get("lemma_window_extra", 3)),
                stopwords=frozenset(str(w).casefold() for w in (qa.get("lemma_stopwords") or ())),
            ),
            generic_record_detection=bool(qa.get("generic_record_detection", False)),
            record_cues=cues,
            record_meta=meta,
            long_phrases=long_phrases,
            additive_record_routes=bool(qa.get("additive_record_routes", False)),
            count_construction_priority=bool(qa.get("count_construction_priority", False)),
            count_construction_patterns=tuple(str(p) for p in (qa.get("count_construction_patterns") or ())),
            multi_attribute=bool(qa.get("multi_attribute", False)),
            max_attributes=int(qa.get("max_attributes", 3)),
            entities=EntitySettings.from_config(config),
            lowercase_category_term_not_entity=bool(qa.get("lowercase_category_term_not_entity", False)),
            record_fit_main_category=bool(qa.get("record_fit_main_category", False)),
            attribute_not_inside_entity=bool(qa.get("attribute_not_inside_entity", False)),
            record_core=core,
        )


def _plural_forms_all(terms: Sequence[str]) -> list[str]:
    return [form for term in terms for form in _plural_forms(str(term))]


@dataclass(frozen=True)
class QuestionAnalysis:
    """Result of `analyze` (see module docstring). `candidates` is empty unless the question is a
    registry (category) question and a registry was given."""

    question: str
    entities: tuple[str, ...]
    category: str | None
    category_term: str
    category_filters: tuple[str, ...]
    scope_solar_system: bool
    attribute: str | None
    attribute_term: str
    predicate: str | None
    target: TargetDate
    registry_categories: tuple[str, ...] = ()
    candidates: tuple[str, ...] = ()
    missing_registry_categories: tuple[str, ...] = field(default=())
    reference_entities: tuple[str, ...] = ()
    second_attribute: str | None = None  # Attribute after a membership attribute
    second_predicate: str | None = None  # Its first synonym (S2 keyword)
    attribute_method: str = ""  # "exact" / "lemma" (empty when no attribute)
    category_method: str = ""
    # "phrase" (record lexicon), "meta" (cue + class → one record attribute),
    # "class" (cue + class, no single attribute: every record fact of the class members) or None.
    record_route: str | None = None
    record_cue: str | None = None
    record_classes: tuple[str, ...] = ()  # kg categories of the class route
    record_keywords: tuple[str, ...] = ()  # matched cue + class words (S2 query terms, parity)
    # Record attribute appended after the primary path (ordinary attribute or named
    # entities kept); None when the record route replaces nothing or the switch is off.
    record_attribute: str | None = None
    named_entities: tuple[str, ...] = ()  # entities minus reference and comparison entities
    # canonical keys of named_entities (registry resolution, else normalised text), so that two
    # aliases of one entity ("Very Large Telescope Interferometer", "VLTI") count once in budget(q).
    named_entity_keys: tuple[str, ...] = ()
    # The primary attribute plus the other usable attribute matches in text order
    # (deduplicated, capped); just (attribute,) when the switch is off; () without an attribute.
    attributes: tuple[str, ...] = ()
    predicates: tuple[str, ...] = ()  # first synonym of each of `attributes` (S2 keywords)

    @property
    def evidence_names(self) -> tuple[str, ...]:
        """Category question: candidates + comparison references not already a candidate;
        empty when there are no candidates."""
        if not self.candidates:
            return ()
        keys = {_norm(c) for c in self.candidates}
        return self.candidates + tuple(e for e in self.reference_entities if _norm(e) not in keys)

    @property
    def is_category_question(self) -> bool:
        """a category is named and no entity besides reference entities."""
        return bool(self.registry_categories)

    def audit(self) -> dict[str, Any]:
        """Loggable summary (run rows, exceptions file)."""
        return {
            "entities": list(self.entities),
            "category": self.category,
            "category_term": self.category_term,
            "category_filters": list(self.category_filters),
            "scope_solar_system": self.scope_solar_system,
            "attribute": self.attribute,
            "attribute_term": self.attribute_term,
            "attributes": list(self.attributes),
            "predicates": list(self.predicates),
            "second_attribute": self.second_attribute,
            "second_predicate": self.second_predicate,
            "predicate": self.predicate,
            "attribute_method": self.attribute_method,
            "category_method": self.category_method,
            "record_route": self.record_route,
            "record_cue": self.record_cue,
            "record_classes": list(self.record_classes),
            "record_keywords": list(self.record_keywords),
            "record_attribute": self.record_attribute,
            "named_entities": list(self.named_entities),
            "target_date": self.target.value.isoformat(),
            "target_start": self.target.start.isoformat(),
            "target_end": self.target.end.isoformat(),
            "target_direction": self.target.direction,
            "target_source": self.target.source,
            "target_ambiguous": self.target.ambiguous,
            "registry_categories": list(self.registry_categories),
            "n_candidates": len(self.candidates),
            "reference_entities": list(self.reference_entities),
            "missing_registry_categories": list(self.missing_registry_categories),
        }


class QuestionAnalyzer:
    """Analysis with fixed settings, temporal block and (optional) registry."""

    def __init__(self, settings: AnalysisSettings, temporal: Mapping[str, Any], registry: Registry | None = None):
        self.settings = settings
        self.temporal = temporal
        self.registry = registry
        self._scope = _phrase_pattern(settings.solar_system_phrases)

    @property
    def known_name(self) -> Callable[[str], Any] | None:
        """Exact registry name/alias lookup for the shared extractor (None without registry)."""
        return getattr(self.registry, "resolve", None)

    @classmethod
    def from_config(cls, config: Mapping[str, Any], registry: Registry | None = None) -> "QuestionAnalyzer":
        return cls(AnalysisSettings.from_config(config), config["temporal"], registry)

    def analyze(self, question_text: str) -> QuestionAnalysis:
        text = str(question_text)
        s = self.settings
        extracted = question_entities(text, s.entities, self.known_name)
        # Prefer exact canonical/alias mentions from the registry when available. Keep
        # unresolved capitalised candidates only when they are not fragments of a known label.
        registered = list(self.registry.mentions(text)) if self.registry is not None and hasattr(self.registry, "mentions") else []
        if registered and s.lowercase_category_term_not_entity:
            common = self._common_noun_mentions(text)
            registered = [e for e in registered if e not in common]
        if registered:
            registered_keys = [_norm(entity) for entity in registered]
            extracted = [*registered, *(entity for entity in extracted
                          if not any(_norm(entity) in key for key in registered_keys))]
        registered_keys = {_norm(e) for e in registered}
        name_keys = registered_keys if self.registry is not None and hasattr(self.registry, "mentions") \
            else {_norm(e) for e in extracted}
        scope_matches = list(self._scope.finditer(text))
        scope_keys = {_norm(p) for p in s.solar_system_phrases}

        # Category phrases; a mid-sentence match that is an extracted proper noun is a name.
        first_word = re.match(r"\s*\S", text)
        text_start = first_word.end() - 1 if first_word else 0
        names = _name_spans(text, extracted) if s.lemmas.enabled else []
        categories = [m for m in _find(text, s.category_terms, s.lemmas, names)
                      if not (m.start > text_start and _norm(m.text) in name_keys)]
        class_terms = list(categories)  # every class term, before the attribute/category split
        # A lemma match of an ordinary attribute never takes an exact category word ("Which
        # recognized moon …" keeps "moon" as the class; the exact both-lexicon rule below decides
        # as before). Record phrases may hold their class word, so they are not blocked.
        exact_classes = [(m.start, m.end) for m in categories if m.method == "exact"]
        attributes = _find(text, s.attribute_synonyms, s.lemmas, names,
                           lambda key: () if key in s.record_attributes else exact_classes, whole_span=False)
        if s.attribute_not_inside_entity:
            # an attribute match whose words all lie inside an entity name or alias is part
            # of that name ("the GRAVITY instrument"), not an attribute; category terms unchanged.
            inside = self._entity_spans(text, extracted, registered)
            attributes = [a for a in attributes if not _inside_spans(text, a, inside)]
        # A word in both lexicons ("moons") is the category only right after a selecting word
        # ("Which moons …"); otherwise it is the attribute ("How many moons …"). A category word
        # inside a record phrase ("most distant galaxy") stays the category.
        def in_record(c: Match) -> bool:
            return any(a.key in s.record_attributes and a.strictly_contains(c) for a in attributes)

        categories = [c for c in categories
                      if not any(c.overlaps(a) for a in attributes) or _SELECTOR.search(text[:c.start])
                      or in_record(c)]
        # A record phrase may contain both its holder class and an answer noun
        # ("star with the most planets"). Only the first contained class is the holder filter;
        # independent category phrases elsewhere in the question still form an intersection.
        holder_categories: list[Match] = []
        for c in categories:
            repeated_inside_record = any(
                a.key in s.record_attributes and a.strictly_contains(c)
                and any(a.strictly_contains(previous) for previous in holder_categories)
                for a in attributes
            )
            if not repeated_inside_record:
                holder_categories.append(c)
        categories = holder_categories
        category = categories[0] if categories else None
        category_filters: list[Match] = []
        if category is not None:
            category_filters.append(category)
            for candidate_filter in categories[1:]:
                bridge = text[category.end:candidate_filter.start]
                if re.search(r"\b(?:in|among)\s+(?:the\s+)?$", bridge, re.IGNORECASE) or \
                        re.search(r"\b(?:is|are)\s+$", bridge, re.IGNORECASE):
                    category_filters.append(candidate_filter)
        usable = [a for a in attributes if category is None or not a.overlaps(category)
                  or (a.key in s.record_attributes and a.strictly_contains(category))]
        attribute = usable[0] if usable else None
        # In a count construction an earlier status adjective modifies the count noun; it is
        # not the requested predicate. This is schema-driven and applies to every configured
        # count attribute (for example "how many confirmed moons" -> moon_count).
        if s.count_construction_priority and any(
                re.search(pattern, text, re.IGNORECASE) for pattern in s.count_construction_patterns):
            count_match = next((a for a in usable if a.key in s.count_attributes), None)
            if count_match is not None:
                attribute = count_match
        second = None
        if attribute is not None and attribute.key in s.membership_attributes:
            second = next((a for a in usable if a.key != attribute.key), None)

        entities = tuple(
            e for e in extracted
            if _norm(e) not in scope_keys
            and not any(_norm(e) in _norm(c.text) for c in categories)
        )
        target = resolve_target_date(text, self.temporal)
        scoped = bool(scope_matches)
        references = comparison_references(text, entities)
        named = [e for e in entities if _norm(e) not in s.reference_entities and e not in references]

        record = self._record_route(text, class_terms, attribute, scoped, bool(named),
                                    category.key if category else None)
        record_route, record_cue, record_classes, record_keywords, record_attribute = record
        appended = None
        if record_route == "meta" and s.additive_record_routes and (attribute is not None or named):
            # keep the ordinary attribute (or the entity path) and append the record.
            appended = record_attribute
        elif record_route == "meta":
            attribute = Match(record_attribute, "", 0, 0, "meta")
            second = None
        attributes = (attribute.key,) if attribute is not None else ()
        if attribute is not None and s.multi_attribute:
            # keep the primary choice, then the other usable matches in text order.
            others = (a.key for a in usable if a is not attribute)
            attributes = tuple(dict.fromkeys((attribute.key, *others)))[:max(1, s.max_attributes)]

        registry_categories: tuple[str, ...] = ()
        category_groups: list[tuple[str, ...]] = []
        if category is not None and not named:
            table = s.category_solar_system if scoped else s.category_registry
            category_groups = [table[c.key] for c in category_filters]
            registry_categories = tuple(dict.fromkeys(c for group in category_groups for c in group))
        candidates, missing = self._members(category_groups)
        return QuestionAnalysis(
            question=text,
            entities=entities,
            category=category.key if category else None,
            category_term=category.text if category else "",
            category_filters=tuple(c.key for c in category_filters),
            scope_solar_system=scoped,
            attribute=attribute.key if attribute else None,
            attribute_term=attribute.text if attribute else "",
            predicate=s.attribute_synonyms[attribute.key][0] if attribute and attribute.key in s.attribute_synonyms
            else None,
            target=target,
            registry_categories=registry_categories,
            candidates=candidates,
            missing_registry_categories=missing,
            reference_entities=references,
            second_attribute=second.key if second else None,
            second_predicate=s.attribute_synonyms[second.key][0] if second else None,
            attribute_method=attribute.method if attribute else "",
            category_method=category.method if category else "",
            record_route=record_route,
            record_cue=record_cue,
            record_classes=record_classes,
            record_keywords=record_keywords,
            record_attribute=appended,
            named_entities=tuple(named),
            named_entity_keys=tuple(dict.fromkeys(
                str((self.known_name(e) if self.known_name else None) or _norm(e)) for e in named)),
            attributes=attributes,
            predicates=tuple(dict.fromkeys(s.attribute_synonyms[a][0] for a in attributes
                                           if a in s.attribute_synonyms)),
        )

    def _entity_spans(self, text: str, extracted: Sequence[str], registered: Sequence[str]) -> list[tuple[int, int]]:
        """Character spans of the extracted entity names (as written) plus every
        registry label (canonical name or alias) occurrence of the registry mentions kept by the
        analysis. An all-lower-case occurrence that matches its label only case-insensitively is a
        common word, not the name ("torque" vs the instrument "TORQUE")."""
        spans: list[tuple[int, int]] = []
        for name in extracted:
            words = [re.escape(w) for w in str(name).split()]
            if words:
                pattern = r"(?<![\w-])" + r"\s+".join(words) + r"(?![\w-])"
                spans.extend((m.start(), m.end()) for m in re.finditer(pattern, text))
        label_spans = getattr(self.registry, "mention_spans", None)
        if label_spans is not None:
            kept = set(registered)
            spans.extend((start, end) for start, end, label, entity in label_spans(text)
                         if entity in kept and (text[start:end] == label
                                                or any(ch.isupper() for ch in text[start:end])))
        return spans

    def _common_noun_mentions(self, text: str) -> set[str]:
        """Registry entities whose every mention is a lower-case category term that
        matches the registry label only case-insensitively ("moon count" vs entity "Moon")."""
        spans = getattr(self.registry, "mention_spans", None)
        if spans is None:
            return set()
        terms = {_norm(t) for forms in self.settings.category_terms.values() for t in forms}
        verdict: dict[str, bool] = {}
        for start, end, label, entity in spans(text):
            mention = text[start:end]
            common = (not any(ch.isupper() for ch in mention) and mention != label
                      and _norm(mention) in terms)
            verdict[entity] = verdict.get(entity, True) and common
        return {e for e, common in verdict.items() if common}

    def _record_route(self, text: str, class_terms: Sequence[Match], attribute: Match | None, scoped: bool,
                      named: bool = False, main_category: str | None = None
                      ) -> tuple[str | None, str | None, tuple[str, ...], tuple[str, ...], str | None]:
        """route: (route, cue, record classes, keywords, record attribute) — see module docstring.
        Option (`additive_record_routes`): the fit uses each class term's own class keys (registry ∪
        solar_system) and the class route does not fire with named entities.
        Option (`record_fit_main_category`): several fits → those of the main category's class.
        Option (`record_core_terms`): several fits → those whose core term is in the text (if any);
        with no class term in the question, a cue + core term fits that record alone."""
        s = self.settings
        if attribute is not None and attribute.key in s.record_attributes:
            return "phrase", None, (), (), attribute.key
        if not s.generic_record_detection or not s.record_cues or not (class_terms or s.record_core):
            return None, None, (), (), None
        cues = _find(text, s.record_cues, s.lemmas)
        if not cues:
            return None, None, (), (), None
        core = _find(text, s.record_core, s.lemmas) if s.record_core else []
        core_keys = {m.key for m in core}
        if not class_terms:
            # No class word ("the first person ... twice"): cue + core term of one record.
            fits = [r for r, (cue, _) in s.record_meta.items() if cue in {c.key for c in cues} and r in core_keys]
            if len(fits) != 1:
                return None, None, (), (), None
            keywords = tuple(dict.fromkeys(m.text for m in [*cues, *(c for c in core if c.key == fits[0])]))
            return "meta", s.record_meta[fits[0]][0], (), keywords, fits[0]
        table = s.category_solar_system if scoped else s.category_registry
        found_cues = {c.key for c in cues}
        # A scope that has no member class for this term must not erase
        # the class route. With additive routes on, fall back term-by-term to its registry class.
        classes = tuple(dict.fromkeys(
            k for m in class_terms
            for k in (table[m.key] or (s.category_registry[m.key] if s.additive_record_routes else ()))
            if k in s.known_categories
        ))
        fit_classes = classes
        if s.additive_record_routes:
            fit_classes = tuple(dict.fromkeys(
                k for m in class_terms for k in (*s.category_registry[m.key], *s.category_solar_system[m.key])
                if k in s.known_categories))
        fits = [r for r, (cue, cls) in s.record_meta.items() if cue in found_cues and cls in fit_classes]
        if len(fits) > 1 and core_keys & set(fits):
            fits = [r for r in fits if r in core_keys]  # The core term decides
        keywords = tuple(dict.fromkeys(m.text for m in [*cues, *class_terms, *(c for c in core if c.key in fits)]))
        cue = cues[0].key
        if len(fits) > 1 and s.record_fit_main_category and main_category is not None:
            main_fits = [r for r in fits if s.record_meta[r][1] == main_category]
            if len(main_fits) == 1:
                fits = main_fits
        if len(fits) == 1:
            cue = s.record_meta[fits[0]][0]
            return "meta", cue, (), keywords, fits[0]
        if attribute is not None:  # an ordinary attribute was asked for: keep it
            return None, None, (), (), None
        if named and s.additive_record_routes:  # comparison between named entities
            return None, None, (), (), None
        if len(fits) > 1:
            classes = tuple(dict.fromkeys(s.record_meta[r][1] for r in fits))
        return "class", cue, classes, keywords, None

    def _members(self, category_groups: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Union within one category phrase; intersection across multiple category phrases."""
        registry_categories = [c for group in category_groups for c in group]
        missing = tuple(dict.fromkeys(c for c in registry_categories if c not in self.settings.known_categories))
        if self.registry is None:
            return (), missing
        groups: list[list[str]] = []
        for category_group in category_groups:
            members: list[str] = []
            for c in category_group:
                if c in self.settings.known_categories:
                    members.extend(m for m in self.registry.members(c) if m not in members)
            groups.append(members)
        if not groups:
            return (), missing
        allowed = set(groups[0])
        for members in groups[1:]:
            allowed.intersection_update(members)
        return tuple(m for m in groups[0] if m in allowed), missing


def analyze(
    question_text: str, config: Mapping[str, Any] | None = None, registry: Registry | None = None
) -> QuestionAnalysis:
    """Analyse one question (config.yaml when `config` is omitted; no registry → no candidates)."""
    return QuestionAnalyzer.from_config(config or load_config(), registry).analyze(question_text)
