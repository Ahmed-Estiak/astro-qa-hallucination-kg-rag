"""Fact Bank and candidate-registry schemas + validators (proposal §6.1, §6.5, §6.8.3).

Fact Bank (`data/kg/fact_bank.csv`): one atomic entity-attribute fact per row with a single
`valid_from` (§6.8.3: the end of a record is inferred from the next record, never stored).
No derived conclusions, comparisons or rankings (§6.1, docs/pilot_lessons.md "Avoid" 2/8).
Exception: open-class records/milestones use names from `kg.record_attributes` and need an
`exception_note`; they are stored and time-selected like any other fact.

Annotation columns: `source_note`, `source_qids`, `verified_by`,
`verification_date`, `exception_note` stay in the Fact Bank and never reach the KG evidence or
the systems. `source_url_id` is no longer a template column; a Fact Bank that still
has it stays valid (legacy optional column, shown in the evidence line only when filled).

Registry (`data/kg/registry.csv`): category labels and entity name variants only — never
attribute values (§6.5). `kuiper_belt_object` follows (Eris is a member).

Fact-row validation is non-fatal: invalid rows are excluded and reported with their line,
fact id and reasons, while valid rows continue into the KG. Structural problems (unreadable
files/headers, invalid config or registry) still raise `KGError`, because individual facts
cannot be recovered safely. All allowed lists come from `config.yaml` (`kg:`).
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# Template columns (`data/kg/fact_bank_template.csv`): no source column.
FACT_COLUMNS = (
    "fact_id", "entity", "attribute", "value", "unit", "valid_from", "valid_from_basis",
    "source_note", "source_qids", "verified_by", "verification_date", "exception_note",
)
# Legacy column still accepted in a Fact Bank header (optional, may be empty).
LEGACY_FACT_COLUMNS = ("source_url_id",)
ACCEPTED_FACT_COLUMNS = FACT_COLUMNS + LEGACY_FACT_COLUMNS
# Columns a Fact Bank may leave out of its header (read as empty): drops the source column,
# and `source_qids` is a later annotation column.
OPTIONAL_FACT_COLUMNS = ("source_url_id", "source_qids")
# `source_qids` lists the question(s) whose Sources the fact was verified against.
QID_SEPARATOR = ";"
# How valid_from was obtained (user, 2026-10-17): `exact` = the source gives the day;
# `pub_date_same_month` = the source gives only the month and the document's publication date
# lies in that month, so the publication day is used; `period_start` = only month/year known.
VALID_FROM_BASES = ("exact", "pub_date_same_month", "period_start")
REGISTRY_COLUMNS = ("entity", "category", "aliases")
KINDS = ("number", "count", "date", "text")
PRECISIONS = ("year", "month", "day")

_NAME = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")
_NUMBER = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")
_COUNT = re.compile(r"^\d+$")
_COMPARISON_NUMBER = re.compile(r"^(?P<op>>=|<=|>|<)\s*(?P<number>-?\d+(\.\d+)?([eE][-+]?\d+)?)$")
_ISO_PARTIAL = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")
_WORD = re.compile(r"[a-z]+")
_SOURCE_QID = re.compile(r"^Q\d+$")


class KGError(ValueError):
    """Raised for invalid Fact Bank / registry input or an invalid KG query."""


@dataclass(frozen=True)
class FactRow:
    """A validated Fact Bank row (annotation columns kept for traceability)."""

    fact_id: str
    entity: str
    attribute: str
    value: str
    unit: str
    valid_from: str
    valid_from_precision: str  # year | month | day | "" (undated)
    source_url_id: str
    source_note: str
    verified_by: str
    verification_date: str
    valid_from_basis: str = ""
    exception_note: str = ""
    source_qids: str = ""  # annotation only (a), never in the KG evidence


@dataclass(frozen=True)
class RegistryEntry:
    """One registry entity: its category labels and name variants (no values, §6.5)."""

    entity: str
    categories: tuple[str, ...]
    aliases: tuple[str, ...]


def parse_iso_partial(text: str) -> tuple[date, date, str]:
    """Parse `YYYY`, `YYYY-MM` or `YYYY-MM-DD` → (first day, last day, precision)."""
    match = _ISO_PARTIAL.match(text)
    if not match:
        raise KGError(f"not an ISO date (YYYY, YYYY-MM or YYYY-MM-DD): {text!r}")
    year, month, day = match.groups()
    try:
        if day:
            point = date(int(year), int(month), int(day))
            return point, point, "day"
        if month:
            first = date(int(year), int(month), 1)
            nxt = date(first.year + (first.month == 12), first.month % 12 + 1, 1)
            return first, date.fromordinal(nxt.toordinal() - 1), "month"
        return date(int(year), 1, 1), date(int(year), 12, 31), "year"
    except ValueError as exc:
        raise KGError(f"impossible date {text!r}: {exc}") from None


def anchor_date(valid_from: str, anchor: str) -> date | None:
    """Comparable date of a `valid_from` (start or end of its period); None when undated."""
    if not valid_from:
        return None
    first, last, _ = parse_iso_partial(valid_from)
    if anchor == "start":
        return first
    if anchor == "end":
        return last
    raise KGError(f"kg.valid_from_anchor must be 'start' or 'end', got {anchor!r}")


def normalize_name(name: str) -> str:
    """Case- and whitespace-insensitive key for entity names and aliases."""
    return " ".join(name.split()).casefold()


@dataclass(frozen=True)
class KGRules:
    """Allowed lists from `config.yaml` `kg:` (validated themselves on construction)."""

    attributes: Mapping[str, str]  # attribute name -> kind
    forbidden_attribute_words: frozenset[str]
    forbidden_attribute_first_words: frozenset[str]
    forbidden_value_words: frozenset[str]
    categories: frozenset[str]
    list_separator: str
    valid_from_anchor: str
    # S3 T2 `after` adds the fact in force at start (the earlier behaviour) only when true.
    t2_after_include_start_state: bool = False
    # open-class record/milestone attribute name -> kind (exempt from the forbidden words).
    record_attributes: Mapping[str, str] = field(default_factory=dict)
    # S3 category questions with an ordinary attribute filter also keep the members'
    # record-attribute facts; T2 selects a record attribute across all holders. Off = the earlier rule.
    category_keep_record_facts: bool = False
    t2_record_cross_holder: bool = False
    # Membership attributes (dated class history) kept for every member in S3 category
    # questions whatever the attribute filter. Names come from config only. Off = the earlier rule.
    membership_attributes: tuple[str, ...] = ()
    category_keep_membership_facts: bool = False
    # S3 T2 record-successor fallback; (provisional): reverse-neighbour facts.
    t2_record_successor_fallback: bool = False
    # Opt-in claim-validation route: expose the earliest later record for an explicit
    # target-year record question without changing the legacy switch.
    t2_record_claim_validation: bool = False
    reverse_neighbours: bool = False
    reverse_neighbour_max_subjects: int = 20
    # Earlier restrictive named-entity filtering. Absent/false keeps
    # the path (all direct facts, plus neighbours when enabled).
    named_entity_attribute_filter: bool = False
    # S3 T2 empty-group successor (generalises); cap for questions with no
    # analysed attribute. Absent = off.
    t2_empty_group_successor: bool = False
    t2_empty_group_max: int = 10
    # presentation-only switches. Defaults reproduce the earlier evidence exactly.
    evidence_undated_suffix: bool = True
    evidence_attribute_display: str = "raw"
    evidence_order: str = "kg"
    # Numbered-series trigger words (absent = today's [mission, missions]) and the
    # word window for a trigger before the family name (absent/0 = after the name only).
    series_triggers: tuple[str, ...] = ("mission", "missions")
    series_trigger_window: int = 0
    # Record attributes whose value belongs to each entity (T2 per entity, category
    # path in category questions, ordinary groups). Absent/empty = behaviour before this option.
    per_entity_record_attributes: tuple[str, ...] = ()
    # false = a category question's record keep leaves out the per-entity record
    # attributes unless they are analysed (no unasked per-entity distractors). True = the earlier rule.
    category_keep_per_entity_records: bool = True
    # analysed attribute -> fallback attributes used for an entity that has no fact of it.
    attribute_fallbacks: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # In an S3 category question over a closed class (`retrieval.budget.closed_classes`,
    # ) every member's `scope_attributes` facts are kept like the membership keep.
    # Absent switch = false; absent closed_classes = no closed class (no scope facts).
    category_keep_scope_facts: bool = False
    scope_attributes: tuple[str, ...] = ()
    closed_classes: frozenset[str] = frozenset()

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "KGRules":
        kg = config["kg"] if "kg" in config else config
        attributes = {str(name): str(spec["kind"]) for name, spec in kg["attributes"].items()}
        records = {str(name): str(spec["kind"]) for name, spec in (kg.get("record_attributes") or {}).items()}
        rules = cls(
            attributes=attributes,
            forbidden_attribute_words=frozenset(w.lower() for w in kg["forbidden_attribute_words"]),
            forbidden_attribute_first_words=frozenset(w.lower() for w in kg["forbidden_attribute_first_words"]),
            forbidden_value_words=frozenset(w.lower() for w in kg["forbidden_value_words"]),
            categories=frozenset(str(c) for c in kg["categories"]),
            list_separator=str(kg["list_separator"]),
            valid_from_anchor=str(kg["valid_from_anchor"]),
            t2_after_include_start_state=bool(kg.get("t2_after_include_start_state", False)),
            record_attributes=records,
            category_keep_record_facts=bool(kg.get("category_keep_record_facts", False)),
            t2_record_cross_holder=bool(kg.get("t2_record_cross_holder", False)),
            membership_attributes=tuple(str(a) for a in (kg.get("membership_attributes") or ())),
            category_keep_membership_facts=bool(kg.get("category_keep_membership_facts", False)),
            t2_record_successor_fallback=bool(kg.get("t2_record_successor_fallback", False)),
            t2_record_claim_validation=bool(kg.get("t2_record_claim_validation", False)),
            reverse_neighbours=bool(kg.get("reverse_neighbours", False)),
            reverse_neighbour_max_subjects=int(kg.get("reverse_neighbour_max_subjects", 20)),
            named_entity_attribute_filter=bool(kg.get("named_entity_attribute_filter", False)),
            t2_empty_group_successor=bool(kg.get("t2_empty_group_successor", False)),
            t2_empty_group_max=int(kg.get("t2_empty_group_max", 10)),
            evidence_undated_suffix=bool(kg.get("evidence_undated_suffix", True)),
            evidence_attribute_display=str(kg.get("evidence_attribute_display", "raw")),
            evidence_order=str(kg.get("evidence_order", "kg")),
            series_triggers=tuple(str(w) for w in kg.get("series_triggers", ("mission", "missions"))),
            series_trigger_window=int(kg.get("series_trigger_window", 0)),
            # Only record attributes can be per-entity records; other names have no effect.
            per_entity_record_attributes=tuple(str(a) for a in (kg.get("per_entity_record_attributes") or ())
                                               if str(a) in records),
            category_keep_per_entity_records=bool(kg.get("category_keep_per_entity_records", True)),
            attribute_fallbacks={str(k): tuple(str(x) for x in (v or ())) for k, v in (kg.get("attribute_fallbacks") or {}).items()},
            category_keep_scope_facts=bool(kg.get("category_keep_scope_facts", False)),
            scope_attributes=tuple(str(a) for a in (kg.get("scope_attributes") or ())),
            closed_classes=frozenset(str(c) for c in (
                ((config.get("retrieval") or {}).get("budget") or {}).get("closed_classes") or ())),
        )
        problems = [f"kg.attributes.{n}: unknown kind {k!r}" for n, k in attributes.items() if k not in KINDS]
        problems += [f"kg.attributes.{n}: {p}" for n in attributes for p in rules.label_problems(n)]
        # record names may contain forbidden words; only the shape is checked.
        problems += [f"kg.record_attributes.{n}: unknown kind {k!r}" for n, k in records.items() if k not in KINDS]
        problems += [f"kg.record_attributes.{n}: must be lower_snake_case (letters, digits, '_')"
                     for n in records if not _NAME.match(n)]
        problems += [f"kg.record_attributes.{n}: also in kg.attributes (one list only)"
                     for n in sorted(set(records) & set(attributes))]
        problems += [f"kg.membership_attributes.{n}: not in kg.attributes / kg.record_attributes"
                     for n in rules.membership_attributes if n not in attributes and n not in records]
        problems += [f"kg.scope_attributes.{n}: not in kg.attributes / kg.record_attributes"
                     for n in rules.scope_attributes if n not in attributes and n not in records]
        problems += [f"kg.categories.{c}: {p}" for c in sorted(rules.categories) for p in rules.label_problems(c)]
        if rules.reverse_neighbour_max_subjects < 0:
            problems.append("kg.reverse_neighbour_max_subjects: must be >= 0")
        if rules.t2_empty_group_max < 0:
            problems.append("kg.t2_empty_group_max: must be >= 0")
        if rules.evidence_attribute_display not in ("raw", "spaced"):
            problems.append("kg.evidence_attribute_display: must be 'raw' or 'spaced'")
        if rules.evidence_order not in ("kg", "attribute_first"):
            problems.append("kg.evidence_order: must be 'kg' or 'attribute_first'")
        anchor_date("2000", rules.valid_from_anchor)  # raises on a bad anchor value
        if problems:
            raise KGError("invalid kg config:\n" + "\n".join(problems))
        return rules

    def label_problems(self, name: str) -> list[str]:
        """Shape + comparative/question-word checks shared by attribute and category names."""
        if not _NAME.match(name):
            return ["must be lower_snake_case (letters, digits, '_')"]
        parts = name.split("_")
        problems = [f"contains derived/comparative word '{p}'" for p in parts if p in self.forbidden_attribute_words]
        if parts[0] in self.forbidden_attribute_first_words:
            problems.append(f"question-shaped (starts with '{parts[0]}')")
        return problems

    def attribute_kind(self, name: str) -> str | None:
        """Kind of an allowed attribute (atomic or record), else None."""
        return self.record_attributes.get(name) or self.attributes.get(name)

    def attribute_problems(self, name: str) -> list[str]:
        """Problems of a Fact Bank attribute: shape, derived words, and the allowed list.
        Record attributes skip the word checks; the validator asks for an exception_note."""
        if name in self.record_attributes:
            return []
        problems = self.label_problems(name)
        if name not in self.attributes and _NAME.match(name):
            problems.append("not in kg.attributes (atomic attributes only; the user extends the list)")
        return problems


def read_csv(path: str | Path, expected: Sequence[str], optional: Sequence[str] = ()) -> list[dict[str, str]]:
    """Read a CSV whose header must be exactly `expected` (any order; no extra columns).
    Columns in `optional` may be missing from the header; they are read as empty."""
    source = Path(path)
    if not source.is_file():
        raise KGError(f"missing file: {source}")
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing = [c for c in expected if c not in header and c not in optional]
        extra = [c for c in header if c not in expected]
        if missing or extra or len(header) != len(set(header)):
            raise KGError(f"{source}: header must be {list(expected)}; missing {missing}, extra {extra}")
        rows = []
        for raw in reader:
            if None in raw:
                raise KGError(f"{source} line {reader.line_num}: more cells than header columns")
            row = {c: "" for c in optional}
            row.update({k.strip(): (v or "").strip() for k, v in raw.items()})
            rows.append(row)
    return rows


def validate_registry(rows: Iterable[Mapping[str, str]], rules: KGRules) -> dict[str, RegistryEntry]:
    """Registry rows → entries keyed by entity. One row per (entity, category); aliases on any
    row of the entity are merged. Category must be an allowed label; aliases must be names
    (no '=', ':' or '|', not a bare number) and must not collide with another entity."""
    problems: list[str] = []
    categories: dict[str, list[str]] = {}
    aliases: dict[str, list[str]] = {}
    for line, row in enumerate(rows, start=2):
        entity, category = row["entity"], row["category"]
        where = f"registry line {line}"
        if not entity:
            problems.append(f"{where}: empty entity")
            continue
        if category not in rules.categories:
            problems.append(f"{where}: category {category!r} not in kg.categories (labels only, §6.5)")
        elif category in categories.get(entity, []):
            problems.append(f"{where}: duplicate ({entity}, {category})")
        else:
            categories.setdefault(entity, []).append(category)
        for alias in (a.strip() for a in row["aliases"].split(rules.list_separator)):
            if not alias:
                continue
            if any(ch in alias for ch in "=:|") or _NUMBER.match(alias):
                problems.append(f"{where}: alias {alias!r} looks like a value, not a name")
            elif alias not in aliases.setdefault(entity, []):
                aliases[entity].append(alias)
    owner: dict[str, str] = {}
    for entity in sorted(set(categories) | set(aliases)):
        for name in [entity, *aliases.get(entity, [])]:
            key = normalize_name(name)
            if key in owner and owner[key] != entity:
                problems.append(f"registry: name {name!r} used by both {owner[key]!r} and {entity!r}")
            owner.setdefault(key, entity)
    if problems:
        raise KGError("invalid registry:\n" + "\n".join(problems))
    return {
        e: RegistryEntry(e, tuple(sorted(categories.get(e, []))), tuple(sorted(aliases.get(e, []))))
        for e in sorted(set(categories) | set(aliases))
    }


def _source_qid_problems(text: str) -> list[str]:
    """Shape check of the `source_qids` annotation (a): `Q<number>` ids joined by ';'."""
    if not text:
        return []
    parts = [p.strip() for p in text.split(QID_SEPARATOR)]
    bad = [p for p in parts if not _SOURCE_QID.match(p)]
    return [f"source_qids must be ';'-separated Q<number> ids, bad part(s) {bad}"] if bad else []


def _value_problems(value: str, unit: str, kind: str, rules: KGRules) -> list[str]:
    if not value:
        return ["empty value"]
    if kind in ("number", "count"):
        pattern = _COUNT if kind == "count" else _NUMBER
        comparison = _COMPARISON_NUMBER.fullmatch(value)
        comparison_ok = bool(comparison) and (kind != "count" or re.fullmatch(r"\d+", comparison.group("number")))
        problems = [] if pattern.fullmatch(value) or comparison_ok else [f"{kind} value must be a plain {'integer' if kind == 'count' else 'number'} (no commas/words), got {value!r}"]
        if not unit:
            problems.append(f"{kind} value needs a unit")
        return problems
    problems = [f"{kind} value must have no unit, got {unit!r}"] if unit else []
    if kind == "date":
        try:
            parse_iso_partial(value)
        except KGError as exc:
            problems.append(str(exc))
    else:
        bad = sorted(set(_WORD.findall(value.lower())) & rules.forbidden_value_words)
        if bad:
            problems.append(f"text value states a derived conclusion (words {bad})")
    return problems


# Derived/comparative/question-shaped wording is a guideline for now (user, 2026-10-17):
# with a non-empty `exception_note` such a problem becomes a warning (reported in the build
# manifest and counted as a deviation from proposal §6.1); without a note it stays an error.
_SOFT_MARKERS = ("derived/comparative word", "question-shaped", "states a derived conclusion")


def _is_soft(problem: str) -> bool:
    return any(marker in problem for marker in _SOFT_MARKERS)


def validate_fact_bank(
    rows: Iterable[Mapping[str, str]],
    rules: KGRules,
    registry_entities: Iterable[str] | None = None,
    warnings: list[str] | None = None,
    exclusions: list[dict[str, Any]] | None = None,
    locked_snapshot: bool = False,
) -> list[FactRow]:
    """Validate Fact Bank rows (see module docstring). Rules:
    unique fact_id; entity in the registry (§6.1 entity scope); atomic allowed attribute, no
    comparative/superlative/question-shaped names; value typed by the attribute kind (numbers
    with units, ISO dates); `valid_from` ISO with year/month/day precision, or empty only when it
    is the single record of its (entity, attribute); no two records with the same
    (entity, attribute, valid_from) — conflicts are resolved by the annotator;
    verified_by and a full ISO verification_date are required; source_url_id is optional; source_qids, if given, are ';'-separated `Q<number>` ids (a, shape only).
    A record attribute (`kg.record_attributes`) needs a non-empty exception_note and is then
    reported as a warning.

    Invalid fact rows never abort the build: they are omitted, appended to ``exclusions`` as
    structured records, and mirrored in ``warnings``. Cross-row temporal conflicts exclude every
    fact involved in the ambiguous group. File/config/registry structure is validated elsewhere
    and remains fatal."""
    rows = list(rows)
    known = set(registry_entities) if registry_entities is not None else None
    accepted: list[tuple[int, FactRow]] = []
    id_counts: dict[str, int] = {}
    for row in rows:
        fact_id = row.get("fact_id", "")
        if fact_id:
            id_counts[fact_id] = id_counts.get(fact_id, 0) + 1

    def exclude(line: int, fact_id: str, reasons: Sequence[str]) -> None:
        item = {
            "line": line,
            "fact_id": fact_id,
            "reasons": list(reasons),
        }
        if exclusions is not None:
            exclusions.append(item)
        if warnings is not None:
            label = fact_id or "no id"
            warnings.append(f"fact_bank line {line} ({label}): EXCLUDED: {'; '.join(reasons)}")

    for line, row in enumerate(rows, start=2):
        where = f"fact_bank line {line} ({row.get('fact_id') or 'no id'})"
        own: list[str] = []
        note = (row.get("exception_note") or "").strip()
        basis = (row.get("valid_from_basis") or "").strip()
        fact_id = row["fact_id"]
        if not fact_id or any(ch.isspace() for ch in fact_id):
            own.append("fact_id must be non-empty without spaces")
        elif id_counts.get(fact_id, 0) > 1:
            own.append(f"duplicate fact_id {fact_id!r}")
        if not row["entity"]:
            own.append("empty entity")
        elif known is not None and row["entity"] not in known:
            own.append(f"entity {row['entity']!r} not in the registry (KG scope = registry, §6.1)")
        attr_problems = rules.attribute_problems(row["attribute"])
        own += [f"attribute {row['attribute']!r}: {p}" for p in attr_problems]
        kind = rules.attribute_kind(row["attribute"])
        if kind is not None:
            own += _value_problems(row["value"], row["unit"], kind, rules)
        is_record = row["attribute"] in rules.record_attributes
        if is_record and not note:
            own.append(f"attribute {row['attribute']!r}: record attribute needs exception_note")
        precision = ""
        if row["valid_from"]:
            try:
                precision = parse_iso_partial(row["valid_from"])[2]
            except KGError as exc:
                own.append(f"valid_from: {exc}")
        effective_valid_from = row["valid_from"] if precision else ("" if locked_snapshot else row["valid_from"])
        if precision:
            if basis not in VALID_FROM_BASES:
                own.append(f"valid_from_basis must be one of {list(VALID_FROM_BASES)}, got {basis!r}")
            elif (precision == "day") != (basis in ("exact", "pub_date_same_month")):
                own.append(f"valid_from_basis {basis!r} does not fit valid_from precision {precision!r} "
                           "(day -> exact/pub_date_same_month; month/year -> period_start)")
        elif basis:
            own.append("valid_from_basis given but valid_from is empty")
        if not locked_snapshot and not row["verified_by"]:
            own.append("empty verified_by")
        source_qids = (row.get("source_qids") or "").strip()
        own += _source_qid_problems(source_qids)
        if row["verification_date"] or not locked_snapshot:
            try:
                if parse_iso_partial(row["verification_date"])[2] != "day":
                    own.append("verification_date needs day precision (YYYY-MM-DD)")
            except KGError as exc:
                own.append(f"verification_date: {exc}")
        soft = [p for p in own if _is_soft(p)]
        if note and soft:
            own = [p for p in own if not _is_soft(p)]
        if own and locked_snapshot:
            fatal = [p for p in own if p.startswith((
                "fact_id must", "duplicate fact_id", "empty entity", "empty attribute", "empty value"))]
            nonfatal = [p for p in own if p not in fatal]
            if warnings is not None:
                warnings.extend(f"{where}: WARNING (retained): {p}" for p in nonfatal)
            own = fatal
        if own:
            exclude(line, fact_id, own)
        else:
            if note and soft and warnings is not None:
                warnings.extend(f"{where}: EXCEPTION ({note}): {p}" for p in soft)
            if is_record and note and warnings is not None:
                warnings.append(f"{where}: EXCEPTION ({note}): record attribute {row['attribute']!r}")
            accepted.append((line, FactRow(
                fact_id=fact_id, entity=row["entity"], attribute=row["attribute"], value=row["value"],
                unit=row["unit"], valid_from=effective_valid_from, valid_from_precision=precision,
                source_url_id=row.get("source_url_id") or "", source_note=row["source_note"],
                verified_by=row["verified_by"], verification_date=row["verification_date"],
                valid_from_basis=basis, exception_note=note, source_qids=source_qids,
            )))
    groups: dict[tuple[str, str], list[tuple[int, FactRow]]] = {}
    for item in accepted:
        fact = item[1]
        groups.setdefault((fact.entity, fact.attribute), []).append(item)
    excluded_positions: set[int] = set()
    for (entity, attribute), group in sorted(groups.items()):
        starts = [f.valid_from for _, f in group]
        if len(group) > 1 and "" in starts:
            reason = f"({entity}, {attribute}): several records, so every record needs a valid_from"
            for line, fact in group:
                exclude(line, fact.fact_id, [reason])
                excluded_positions.add(line)
            continue
        if "" in starts:
            continue
        # Compare anchored dates, so '2023' and '2023-01' (start anchor) also count as a clash.
        points = [anchor_date(s, rules.valid_from_anchor) for s in starts]
        dupes = sorted({p for p in points if points.count(p) > 1})
        if dupes:
            ids = [f.fact_id for (_, f), p in zip(group, points) if p in dupes]
            reason = (f"({entity}, {attribute}): same valid_from "
                      f"{[d.isoformat for d in dupes]} in {ids} — resolve the conflict")
            for (line, fact), point in zip(group, points):
                if point in dupes:
                    exclude(line, fact.fact_id, [reason])
                    excluded_positions.add(line)
    return [fact for line, fact in accepted if line not in excluded_positions]
