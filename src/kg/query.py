"""KG querying for S3 (used by the S3 runner; proposal §6.1, §6.5, §6.6, §6.8.3).

Returns **atomic facts only**, as evidence lines
`<entity> | <attribute> | <value> <unit> | valid from <date> | source <id>`; the
`| source <id>` part is left out when the fact has no source id. Annotation columns
(source_qids, verified_by, verification_date, exception_note, …) are never part of a line.
Record attributes (`kg.record_attributes`) are queried and time-selected like any other.
No answer computation, no comparisons, no sorting by value, no filtering by thresholds —
the LLM derives every answer from these lines (§6.1, docs/pilot_lessons.md "Avoid" 2).
A reference entity (§6.6) is queried like any other entity; the caller asks for it explicitly.

Temporal hook (§6.8.3): `select_as_of(facts, target)` keeps, per (entity, attribute),
the record with the latest valid_from ≤ target (the implied end of a record is the next record's
valid_from; the latest record is valid to present). `target=None` returns the full history.
`cross_holder` (`kg.t2_record_cross_holder`): attributes grouped by attribute alone, so one
record attribute keeps a single record across all its holders. Unknown entities give no facts
(closed world, discussion point).
`referencing_facts(entity)` : facts of OTHER entities whose value names the entity or
one of its aliases — the value, or one part of a list value split on `kg.list_separator`, equals
the name (case/space-insensitive). Labels only; no value is interpreted.
`mention_spans(text)` : every non-overlapping label occurrence with its label, so
question analysis can tell a lower-case common noun from a name.
Numbered series : the plural trigger words come from `kg.series_triggers` (default
`[mission, missions]`); with `kg.series_trigger_window` > 0 a trigger up to that many words before
the family name also selects the series ("missions of the Aster program").
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Collection, Iterable, Mapping

from src.kg.build import ROOT, _resolve, sha256_file
from src.kg.schema import KGError, KGRules, anchor_date, normalize_name, parse_iso_partial


@dataclass(frozen=True)
class Fact:
    """One KG triple with its single `valid_from` (§6.8.3)."""

    fact_id: str
    entity: str
    attribute: str
    value: str
    unit: str
    valid_from: str
    valid_from_precision: str
    source_url_id: str = ""

    def evidence_line(self, *, undated_suffix: bool = True, attribute_display: str = "raw") -> str:
        """Format one evidence line without changing any KG key or stored fact."""
        if attribute_display not in ("raw", "spaced"):
            raise KGError("kg.evidence_attribute_display must be 'raw' or 'spaced', "
                          f"got {attribute_display!r}")
        attribute = self.attribute if attribute_display == "raw" else self.attribute.replace("_", " ")
        value = f"{self.value} {self.unit}" if self.unit else self.value
        parts = [self.entity, attribute, value]
        if self.valid_from:
            parts.append(f"valid from {self.valid_from}")
        elif undated_suffix:
            parts.append("valid from undated")
        if self.source_url_id:
            parts.append(f"source {self.source_url_id}")
        return " | ".join(parts)

    @property
    def line(self) -> str:
        """Evidence line passed to the model (atomic fact, no derived content; no source part
        when the source id is empty)."""
        return self.evidence_line()


def _target(target: date | str) -> date:
    if isinstance(target, date):
        return target
    first, _, precision = parse_iso_partial(str(target))
    if precision != "day":
        raise KGError(f"target_date needs a full date (resolve first): {target!r}")
    return first


def group_key(fact: Fact, cross_holder: Collection[str] = ()) -> tuple[str, str]:
    """Selection group of a fact: (entity, attribute), or ("", attribute) for an attribute in
    `cross_holder` (one record attribute is one group across all holders)."""
    return ("", fact.attribute) if fact.attribute in cross_holder else (fact.entity, fact.attribute)


def select_as_of(
    facts: Iterable[Fact], target: date | str | None, anchor: str = "start", cross_holder: Collection[str] = ()
) -> list[Fact]:
    """Per group (`group_key`; default (entity, attribute)): the record with the latest
    valid_from ≤ target; an undated (single) record is always kept; records only dated after the
    target give nothing. A tie on valid_from keeps the later input record.
    `target=None` → every record (full history), chronological. Order: input order of groups."""
    facts = list(facts)
    if target is None:
        return facts
    cutoff = _target(target)
    chosen: dict[tuple[str, str], Fact] = {}
    order: list[tuple[str, str]] = []
    for fact in facts:
        key = group_key(fact, cross_holder)
        if key not in order:
            order.append(key)
        point = anchor_date(fact.valid_from, anchor)
        if point is not None and point > cutoff:
            continue
        best = chosen.get(key)
        if best is None or (point is not None and point >= (anchor_date(best.valid_from, anchor) or date.min)):
            chosen[key] = fact
    return [chosen[k] for k in order if k in chosen]


class KnowledgeGraph:
    """Read-only view over the built triples + registry."""

    def __init__(self, facts: Iterable[Fact], registry: Mapping[str, Mapping[str, list[str]]], rules: KGRules):
        self.rules = rules
        self._facts = list(facts)
        self._registry = {e: {"categories": list(v["categories"]), "aliases": list(v["aliases"])}
                          for e, v in registry.items()}
        self._names: dict[str, str] = {}
        mention_names: list[tuple[str, str]] = []
        for entity, info in self._registry.items():
            for name in [entity, *info["aliases"]]:
                self._names.setdefault(normalize_name(name), entity)
                if str(name).strip():
                    mention_names.append((str(name).strip(), entity))
        # Longest label wins when an alias/canonical name contains another one
        # (for example ``Galileo probe`` before ``Galileo``).
        self._mention_names = sorted(mention_names, key=lambda item: len(item[0]), reverse=True)
        self._series: dict[str, list[tuple[str, str]]] = {}
        for entity in self._registry:
            match = re.fullmatch(r"(.+?)\s+([0-9]+|[IVXLCDM]+)", entity)
            if match:
                self._series.setdefault(match.group(1), []).append((match.group(2), entity))
        self._by_entity: dict[str, list[Fact]] = {}
        self._by_attribute: dict[str, list[Fact]] = {}
        self._by_value: dict[str, list[Fact]] = {}
        for fact in self._facts:
            self._by_entity.setdefault(fact.entity, []).append(fact)
            self._by_attribute.setdefault(fact.attribute, []).append(fact)
            parts = fact.value.split(rules.list_separator) if rules.list_separator else [fact.value]
            for key in dict.fromkeys(normalize_name(part) for part in parts):
                if key:
                    self._by_value.setdefault(key, []).append(fact)

    @classmethod
    def load(cls, triples_path: str | Path, registry_path: str | Path, rules: KGRules) -> "KnowledgeGraph":
        with Path(triples_path).open("r", encoding="utf-8") as handle:
            facts = [Fact(**json.loads(line)) for line in handle if line.strip()]
        registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))["entities"]
        return cls(facts, registry, rules)

    @classmethod
    def from_config(cls, config: Mapping[str, Any], root: Path = ROOT) -> "KnowledgeGraph":
        """Load the built KG named in config; outputs must match the build manifest (sha256)."""
        kg = config["kg"]
        manifest_path = _resolve(kg["manifest"], root)
        if not manifest_path.is_file():
            raise KGError(f"KG not built (no manifest {manifest_path}); run `python -m src.kg.build`")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths = {"triples": _resolve(kg["triples"], root), "registry": _resolve(kg["registry_build"], root)}
        for name, path in paths.items():
            if sha256_file(path) != manifest["outputs"][name]["sha256"]:
                raise KGError(f"{path} does not match the build manifest; rebuild the KG")
        return cls.load(paths["triples"], paths["registry"], KGRules.from_config(config))

    def resolve(self, name: str) -> str | None:
        """Canonical registry entity for a name or alias (case/space-insensitive), else None."""
        return self._names.get(normalize_name(name))

    def mentions(self, text: str) -> list[str]:
        """Canonical registry entities explicitly mentioned in free text.

        Matching is case-insensitive, uses whole labels, prefers the longest overlapping
        label, and returns each canonical entity once in text order. This complements the
        generic capitalisation extractor for identifiers such as ``LHS 1140 b`` and prevents
        a shorter entity such as ``Galileo`` from hiding ``Galileo probe``.
        """
        matches = self._label_matches(text)
        chosen: list[tuple[int, int, str]] = []
        seen: set[str] = set()
        for start, end, _, entity in matches:
            if entity in seen or any(start < kept_end and kept_start < end for kept_start, kept_end, _ in chosen):
                continue
            chosen.append((start, end, entity))
            seen.add(entity)
        entities = [entity for _, _, entity in chosen]
        # Registry-derived numbered families: explicit lists ("Aster 2, 3") select
        # the listed members; a generic plural mission mention ("Aster missions")
        # selects the registered series. No family names or numbers are hard-coded.
        # Trigger words from kg.series_triggers, optionally also before the family name.
        trigger = r"\b(?:" + "|".join(map(re.escape, self.rules.series_triggers)) + r")\b"
        window = self.rules.series_trigger_window
        before = re.compile(trigger + r"(?:\W+[\w'’-]+){0,%d}?\W+$" % window, re.IGNORECASE) if window > 0 else None
        for prefix, members in self._series.items():
            prefix_match = re.search(r"(?<![\w-])" + re.escape(prefix) + r"(?![\w-])", text, re.IGNORECASE)
            if not prefix_match:
                continue
            tail = text[prefix_match.end():]
            explicit = [entity for suffix, entity in members
                        if re.search(r"(?<![\w])" + re.escape(suffix) + r"(?![\w])", tail, re.IGNORECASE)]
            series = bool(self.rules.series_triggers) and (
                bool(re.search(trigger, tail, re.IGNORECASE))
                or (before is not None and bool(before.search(text[:prefix_match.start()]))))
            additions = explicit or ([entity for _, entity in members] if series else [])
            for entity in additions:
                if entity not in entities:
                    entities.append(entity)
        return entities

    def _label_matches(self, text: str) -> list[tuple[int, int, str, str]]:
        """(start, end, label, entity) of every whole-label, case-insensitive occurrence, sorted by
        start, longest first."""
        matches: list[tuple[int, int, str, str]] = []
        for name, entity in self._mention_names:
            words = [re.escape(part) for part in name.split()]
            pattern = r"(?<![\w-])" + r"\s+".join(words) + r"(?![\w-])"
            matches.extend((m.start(), m.end(), name, entity) for m in re.finditer(pattern, text, re.IGNORECASE))
        matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        return matches

    def mention_spans(self, text: str) -> list[tuple[int, int, str, str]]:
        """Every non-overlapping registry-label occurrence (start, end, label, entity) in text
        order, longest label first; unlike `mentions`, repeated occurrences of an entity are kept."""
        chosen: list[tuple[int, int, str, str]] = []
        for match in self._label_matches(text):
            if not any(match[0] < kept[1] and kept[0] < match[1] for kept in chosen):
                chosen.append(match)
        return chosen

    def members(self, category: str) -> list[str]:
        """Registry lookup (§6.5): entity names in a category, sorted. Labels only, no values."""
        if category not in self.rules.categories:
            raise KGError(f"unknown category {category!r} (kg.categories)")
        return sorted(e for e, info in self._registry.items() if category in info["categories"])

    def fact_records(
        self, entity: str, attribute: str | None = None, target_date: date | str | None = None
    ) -> list[Fact]:
        """Atomic facts of one entity (optionally one attribute), as of `target_date` if given."""
        if attribute is not None and self.rules.attribute_kind(attribute) is None:
            raise KGError(f"unknown attribute {attribute!r} (kg.attributes / kg.record_attributes)")
        canonical = self.resolve(entity)
        if canonical is None:
            return []
        facts = [f for f in self._by_entity.get(canonical, []) if attribute is None or f.attribute == attribute]
        return select_as_of(facts, target_date, self.rules.valid_from_anchor)

    def attribute_records(self, attribute: str, target_date: date | str | None = None) -> list[Fact]:
        """Atomic facts for one attribute across every holder.

        This is the holder-independent route for configured record/milestone attributes. It
        returns evidence only and never computes the record holder or comparison answer.
        """
        if self.rules.attribute_kind(attribute) is None:
            raise KGError(f"unknown attribute {attribute!r} (kg.attributes / kg.record_attributes)")
        return select_as_of(self._by_attribute.get(attribute, []), target_date,
                            self.rules.valid_from_anchor,
                            (attribute,) if attribute in self.rules.record_attributes else ())

    def referencing_facts(self, entity: str) -> list[Fact]:
        """Facts of other entities whose value (or one list part) names `entity` or an alias of it,
        in KG order (reverse neighbours)."""
        canonical = self.resolve(entity)
        if canonical is None:
            return []
        names = [canonical, *self._registry.get(canonical, {}).get("aliases", [])]
        found = {id(f): f for name in names for f in self._by_value.get(normalize_name(name), [])
                 if f.entity != canonical}
        order = {id(f): i for i, f in enumerate(self._facts)}
        return sorted(found.values(), key=lambda f: order[id(f)])

    def facts_for(
        self, entity: str, attribute: str | None = None, target_date: date | str | None = None
    ) -> list[str]:
        """Evidence lines for `fact_records(entity, attribute, target_date)`."""
        return [f.line for f in self.fact_records(entity, attribute, target_date)]
