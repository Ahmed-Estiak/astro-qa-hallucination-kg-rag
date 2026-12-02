"""S3 KG grounding with the T0/T1/T2 overlay (proposal §5.2, §6.1, §6.8.3).

Entities = `question_entities(question)` (shared extractor), resolved to KG entities by name
or alias (`KnowledgeGraph.resolve`); unknown names give no facts (closed world). Every atomic fact
of the resolved entities is selected per T-condition (`src.temporal.select_kg_facts`):
T0 = full dated history, T1 = latest record per entity-attribute, T2 = the records for the
question's (start, end, direction) range (same range as S1/S2 re-ranking; for
`after` only records with valid_from ≥ start). The fact lines are then sent whole, in order, with budget(q) only as an
upper cap — never padded with unrelated facts. Facts dropped by the cap are logged.

Registry (category) questions (analysis): the registry candidates replace the question
entities, and when an attribute was analysed only that attribute's facts of every candidate are
sent (no attribute → all their facts); budget(q) from the candidate count stays a cap only.
With `kg.category_keep_record_facts` an ordinary attribute filter also keeps the candidates'
`kg.record_attributes` facts in the KG order of each entity; with
`kg.t2_record_cross_holder` T2 selects every record attribute across all holders
(`src.temporal.kg_time`). Both off = the earlier behaviour.
With `kg.category_keep_membership_facts` a category question with an attribute filter
also keeps every member's `kg.membership_attributes` facts (dated class history; registry
categories are static), whatever the filter; T2 selects them per entity as usual (latest
valid_from ≤ target, for `after`), so a reclassified member shows its class at the target
date. When the analysed attribute is itself a membership attribute, the analysis' second
attribute (if any, same as S2's second keyword) is kept too. Off = the earlier behaviour.

Option (every part behind a switch; all off = the earlier behaviour):
- record routes from the analysis: `meta` (cue + class → one record attribute) is a record
  question like a phrase match; `class` (cue + class, no single attribute) sends every
  `kg.record_attributes` fact of the members of `analysis.record_classes` (T2 cross-holder as usual).
- (`kg.t2_record_successor_fallback`): T2, a record question, an explicit target date
  (direction `as_of`/`within`; `after` unchanged) and no fact of that record left by T2 →
  the earliest record of that attribute dated after the target plus that holder's other facts
  (dated events and undated facts, no other record attributes), within the budget. No comparison
  or verdict here: the LLM reads the dates. Logged as `record_successor_fallback`.
- provisional (`kg.reverse_neighbours`): named-entity questions also get the facts whose value
  names a linked entity (`KnowledgeGraph.referencing_facts`), then those subjects' other facts —
  after the direct facts, at most `kg.reverse_neighbour_max_subjects` subjects, through the same
  T-condition selection as every fact.

Option (`question_analysis.additive_record_routes`; off = the earlier behaviour): when the analysis
gives a `record_attribute` (meta route with an ordinary attribute or named entities), the primary
path runs as before — category members' / entities' facts of the ordinary attribute with the
category keeps, or the named entities' facts (direct + neighbours) — and that record
attribute's facts (all holders) are appended after them. All facts go through the same
T-condition selection (T2 cross-holder for the record) and the same budget cap; applies to the
record part. Audit: `record_attribute`, after-cap `record_appended`, and `record_appended_pre_cap`.

`kg.named_entity_attribute_filter` true restores the earlier restrictive
path; absent/false keeps all direct facts for named entities and remains additive.

(1) `kg.named_entity_attribute_filter` is a plain switch: on, a named-entity question
keeps only the facts of its analysed attribute(s); follows `kg.reverse_neighbours` alone and record facts are appended as usual. (2) With `question_analysis.multi_attribute` the
analysis' `attributes` replace the single attribute everywhere in the selection: the category
path, the record keep, the membership keep (the second attribute still kept) and the
named-entity filter take their union; a record attribute among them is appended through the
record path (all holders), not filtered per entity. Budget unchanged.

Option (`kg.t2_empty_group_successor`; off = via `kg.t2_record_successor_fallback` as before): under T2 with an explicit target (`as_of`/`within`; `after` unchanged) every group the
question asks for that has dated facts but none left after T2 gets its earliest fact dated after
the target end, appended after the T2 facts within the same budget cap. Groups: (entity,
attribute) for the resolved entities / category members and each analysed ordinary attribute; a
record attribute across all holders with the bundle (is this record case and runs once);
no analysed attribute → every dated group of the named entities, at most `kg.t2_empty_group_max`
successors (category / class-route questions: none). Audit `empty_group_successors`. No verdict.

Option (`kg.per_entity_record_attributes`; empty = the earlier behaviour): record attributes whose
value belongs to each entity (a milestone of each body). (a) T2 selects them per (entity,
attribute): they are left out of the cross-holder set. (b) In a category question (registry
candidates) they are ordinary attributes: the members' facts of that attribute with the
record keep and membership keep, never the all-holders record path (nor the successor).
(c) Without a category the all-holders record path stays, selected per entity as in (a). (d)
groups them as (entity, attribute) — over the holders when they come from the record path.

Option (`kg.category_keep_scope_facts`; off = the earlier behaviour): a category question whose category
is a closed class (`retrieval.budget.closed_classes`) also keeps every member's
`kg.scope_attributes` facts (where the members belong: parent body, orbital region), exactly like
the membership keep: added to `wanted`, selected per T-condition, once, within the budget cap;
with `attribute_first` they follow the analysed/appended attributes. Open classes and named-entity
questions are unchanged. Audit `kept_scope_facts`.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Mapping

from src.analysis_q import QuestionAnalyzer
from src.kg.query import KnowledgeGraph
from src.retrieval.entities import question_entities
from src.kg.query import Fact
from src.kg.schema import anchor_date
from src.systems.grounded import EvidenceItem, Selection, line_words, take_within_budget
from src.temporal import resolve_target_date, select_kg_facts


def order_facts_for_evidence(facts, priority_attributes, mode: str):
    """Stable presentation-only ordering; ``kg`` is the exact earlier order."""
    facts = list(facts)
    if mode == "kg":
        return facts
    if mode != "attribute_first":
        raise ValueError(f"unknown KG evidence order {mode!r}")
    priority = {name: rank for rank, name in enumerate(dict.fromkeys(priority_attributes))}
    return [fact for _, fact in sorted(
        enumerate(facts), key=lambda pair: (priority.get(pair[1].attribute, len(priority)), pair[0]))]


class S3:
    """Evidence selector for S3 under T0/T1/T2."""

    name = "s3"

    def __init__(self, kg: KnowledgeGraph, temporal: Mapping[str, Any], analyzer: QuestionAnalyzer | None = None):
        self.kg = kg
        self.temporal = temporal
        self.analyzer = analyzer

    def select(self, question: str, tcond: str, budget_words: int) -> Selection:
        analysis = self.analyzer.analyze(question) if self.analyzer else None
        rules = self.kg.rules
        records = rules.record_attributes
        per_entity = set(rules.per_entity_record_attributes)
        category_question = analysis is not None and bool(analysis.candidates)
        # -2b: in a category question the per-entity record attributes are ordinary attributes.
        ordinary_records = per_entity if category_question else set()
        route_records = [r for r in records if r not in ordinary_records]
        appended_record = analysis.record_attribute if analysis is not None else None
        record_question = analysis is not None and analysis.attribute in route_records
        per_entity_category = category_question and analysis.attribute in ordinary_records
        class_route = (analysis is not None and analysis.record_route == "class" and not record_question
                       and not per_entity_category)
        if record_question:
            names, attribute = [], analysis.attribute
        elif class_route:
            names, attribute = self._class_members(analysis.record_classes), None
        elif category_question:
            names, attribute = list(analysis.evidence_names), analysis.attribute
        else:
            # The shared analyzer may replace fragile capitalisation candidates with exact
            # canonical/alias mentions from the KG registry (for example identifiers ending in
            # a lower-case component). Reuse that result instead of extracting a second time.
            names = list(analysis.entities) if analysis is not None else question_entities(question, is_known=self.kg.resolve)
            attribute = analysis.attribute if analysis is not None else None
        resolved: list[str] = []
        unknown: list[str] = []
        for name in names:
            entity = self.kg.resolve(name)
            if entity is None:
                unknown.append(name)
            elif entity not in resolved:
                resolved.append(entity)
        target = analysis.target if analysis else resolve_target_date(question, self.temporal)
        keep_records = (category_question and attribute is not None and attribute not in route_records
                        and rules.category_keep_record_facts)
        membership = rules.membership_attributes
        keep_membership = (category_question and attribute is not None and bool(membership)
                           and rules.category_keep_membership_facts)
        keep_scope = (category_question and attribute is not None and bool(rules.scope_attributes)
                      and rules.category_keep_scope_facts and analysis.category in rules.closed_classes)
        # Named entities keep all their direct facts; the attribute filter for them is
        # a plain switch. the filter is the union of the analysed ordinary
        # attributes; a record attribute among them goes through the record path below.
        filtering = category_question or rules.named_entity_attribute_filter
        fact_attribute = attribute if filtering else None
        analysed = (analysis.attributes or ((attribute,) if attribute else ())) if analysis else ()
        filter_attributes = [a for a in analysed if a not in route_records] if filtering and not record_question else []
        if filtering and appended_record in ordinary_records and appended_record not in filter_attributes:
            filter_attributes.append(appended_record)  # -2b: members' facts, not all holders
        wanted: set[str | None] = set(filter_attributes) or {fact_attribute}
        if keep_records:
            # per-entity record attributes are kept only when analysed (filter_attributes).
            wanted.update(r for r in records
                          if rules.category_keep_per_entity_records or r not in per_entity)
        if keep_membership:
            wanted.update(membership)
            if analysis.second_attribute is not None:
                wanted.add(analysis.second_attribute)
        if keep_scope:
            wanted.update(rules.scope_attributes)  # a set, so never twice
        neighbours: dict[str, Any] = {}
        if record_question:
            facts = self.kg.attribute_records(attribute)
        elif class_route:
            facts = [f for entity in resolved for f in self.kg.fact_records(entity) if f.attribute in records]
        else:
            facts = []
            for entity in resolved:
                if len(wanted) > 1:
                    facts.extend(f for f in self.kg.fact_records(entity) if f.attribute in wanted)
                else:
                    facts.extend(self.kg.fact_records(entity, next(iter(wanted))))
                # an analysed attribute with no fact for this entity falls back to the first
                # configured fallback attribute that has one (e.g. distance in AU -> in km).
                for primary, fallbacks in rules.attribute_fallbacks.items():
                    if primary not in wanted or any(f.entity == entity and f.attribute == primary for f in facts):
                        continue
                    for fallback in fallbacks:
                        extra = self.kg.fact_records(entity, fallback)
                        if extra:
                            seen = {f.fact_id for f in facts}
                            facts.extend(f for f in extra if f.fact_id not in seen)
                            break
            # depends only on kg.reverse_neighbours (not on the attribute filter).
            if rules.reverse_neighbours and not category_question and resolved:
                added, neighbours = self._reverse_neighbours(resolved)
                seen = {f.fact_id for f in facts}
                facts.extend(f for f in added if f.fact_id not in seen)
        # appended record + every other record attribute the analysis gave.
        appended = [a for a in dict.fromkeys([appended_record, *(a for a in analysed if a in route_records)])
                    if a is not None and a not in ordinary_records
                    and not (record_question and a == attribute)] if not class_route else []
        extra_ids: set[str] = set()
        for record in appended:
            seen = {f.fact_id for f in facts}
            extra = [f for f in self.kg.attribute_records(record) if f.fact_id not in seen]
            extra_ids.update(f.fact_id for f in extra)
            facts.extend(extra)
        # -2a: per-entity record attributes are never selected across holders.
        cross_holder = tuple(r for r in records if r not in per_entity) if rules.t2_record_cross_holder else ()
        chosen = select_kg_facts(facts, tcond, target, rules.valid_from_anchor,
                                 rules.t2_after_include_start_state, cross_holder)
        successor = None
        claim_validation = False
        successor_attribute = attribute if record_question else appended_record
        if successor_attribute in ordinary_records:
            successor_attribute = None  # -2b: no all-holders record path in a category question
        empty_group: list[dict[str, str]] = []
        explicit_t2 = tcond == "T2" and target.source == "explicit" and target.direction != "after"
        if rules.t2_empty_group_successor:
            # One rule for ordinary groups and records.
            if explicit_t2:
                asked = [a for a in dict.fromkeys(
                    [attribute if record_question else None, appended_record, *analysed]) if a is not None]
                # -2d: per-entity record attributes are (entity, attribute) groups; from the
                # record path (all holders) their holders are the group entities.
                record_groups = [a for a in asked if a in records and a not in per_entity]
                per_entity_asked = [a for a in asked if a in per_entity]
                if record_question or class_route:
                    entity_groups: list[str] | None = [] if class_route else per_entity_asked
                elif category_question or analysed:
                    entity_groups = [a for a in analysed if a not in records or a in per_entity]
                    entity_groups += [a for a in per_entity_asked if a not in entity_groups]
                else:
                    entity_groups = None  # named entities, no analysed attribute: every dated group
                holders = [f.entity for f in facts if f.attribute in per_entity
                           and (record_question and f.attribute == attribute or f.attribute in appended)]
                group_entities = list(dict.fromkeys([*resolved, *holders]))
                chosen, empty_group, successor = self._empty_group_successors(
                    facts, chosen, group_entities, entity_groups, record_groups, target.end)
        elif ((rules.t2_record_successor_fallback or rules.t2_record_claim_validation)
                and explicit_t2 and successor_attribute is not None
                and not any(f.attribute == successor_attribute for f in chosen)):
            claim_validation = bool(rules.t2_record_claim_validation and not rules.t2_record_successor_fallback)
            successor = self._successor(successor_attribute, target.end)
            if successor is not None:
                bundle = [successor, *(f for f in self.kg.fact_records(successor.entity)
                                       if f.attribute not in records)]
                chosen = [*chosen, *(f for f in bundle if f not in chosen)]
        if rules.evidence_order == "attribute_first":
            chosen = order_facts_for_evidence(chosen, [*analysed, *appended], rules.evidence_order)
        n_appended_pre_cap = sum(f.fact_id in extra_ids for f in chosen)
        lines = [(f, f.evidence_line(undated_suffix=rules.evidence_undated_suffix,
                                    attribute_display=rules.evidence_attribute_display)) for f in chosen]
        matched = [EvidenceItem(f.fact_id, line, line_words(line)) for f, line in lines]
        items = take_within_budget(matched, budget_words)
        n_appended = sum(item.id in extra_ids for item in items)
        audit = {
            "entities": names,
            "entities_from": "record_attribute" if record_question else "record_class" if class_route
            else "registry" if category_question else "question",
            "attribute_filter": fact_attribute,
            "attribute_filters": filter_attributes,
            "appended_record_attributes": appended,
            "kept_record_facts": keep_records,
            "kept_membership_facts": keep_membership,
            "kept_scope_facts": keep_scope,
            "per_entity_record_category": per_entity_category,
            "record_route": analysis.record_route if analysis else None,
            "record_attribute": appended_record,
            "record_appended": n_appended,
            "record_appended_pre_cap": n_appended_pre_cap,
            "record_successor_fallback": successor is not None,
            "record_claim_validation": claim_validation,
            "record_successor": successor.fact_id if successor is not None else None,
            "empty_group_successors": empty_group,
            "reverse_neighbours": neighbours,
            "analysis": analysis.audit() if analysis else None,
            "kg_entities": resolved,
            "unknown_entities": unknown,
            "target_date": target.value.isoformat(),
            "target_range": [target.start.isoformat(), target.end.isoformat(), target.direction],
            "target_source": target.source,
            "target_ambiguous": target.ambiguous,
            "n_facts_matched": len(matched),
            "n_facts_sent": len(items),
            "capped": len(items) < len(matched),
            "matched_words": sum(item.n_words for item in matched),
        }
        return Selection(items, budget_words, audit)

    def _class_members(self, classes: tuple[str, ...]) -> list[str]:
        """Registry members of the class route's categories (labels only), in order."""
        members: list[str] = []
        for category in classes:
            if category in self.kg.rules.categories:
                members.extend(m for m in self.kg.members(category) if m not in members)
        return members

    def _successor(self, attribute: str, after: date) -> Fact | None:
        """the earliest record of `attribute` (any holder) dated after `after`; tie → KG order."""
        anchor = self.kg.rules.valid_from_anchor
        later = [(point, i, f) for i, f in enumerate(self.kg.attribute_records(attribute))
                 if (point := anchor_date(f.valid_from, anchor)) is not None and point > after]
        return min(later)[2] if later else None

    def _empty_group_successors(
        self, facts: list[Fact], chosen: list[Fact], resolved: list[str],
        entity_attributes: list[str] | None, record_attributes: list[str], end: date,
    ) -> tuple[list[Fact], list[dict[str, str]], Fact | None]:
        """append, after the T2-selected facts, the earliest fact dated after `end` of every
        asked-for group that has dated facts among the collected `facts` but none in `chosen`.

        Groups: (entity, attribute) for each resolved entity and each attribute in
        `entity_attributes`; `None` = every dated (entity, attribute) group of `resolved` in KG
        order, at most `kg.t2_empty_group_max` successors. A record attribute is one group across
        all holders and brings the bundle (holder's non-record facts). Dates are only
        compared with the target to pick the fact; no verdict on the claim (the LLM reads them).
        Returns the new evidence list, the audit entries and the first record successor."""
        anchor = self.kg.rules.valid_from_anchor
        records = self.kg.rules.record_attributes
        result = list(chosen)
        ids = {f.fact_id for f in result}
        audit: list[dict[str, str]] = []

        def dated(group: list[Fact]) -> list[tuple[date, int, Fact]]:
            return [(point, i, f) for i, f in enumerate(group)
                    if (point := anchor_date(f.valid_from, anchor)) is not None]

        def add(fact: Fact) -> None:
            if fact.fact_id not in ids:
                ids.add(fact.fact_id)
                result.append(fact)

        groups: dict[tuple[str, str], list[Fact]] = {}
        for fact in facts:
            if fact.entity in resolved and fact.attribute not in record_attributes and (
                    entity_attributes is None or fact.attribute in entity_attributes):
                groups.setdefault((fact.entity, fact.attribute), []).append(fact)
        if entity_attributes is not None:  # analysed attribute(s): entity order, then attribute order
            order = [(e, a) for e in resolved for a in entity_attributes if (e, a) in groups]
        else:
            order = list(groups)
        limit = None if entity_attributes is not None else self.kg.rules.t2_empty_group_max
        selected = {(f.entity, f.attribute) for f in chosen}
        added_groups = 0
        for key in order:
            if limit is not None and added_groups >= limit:
                break
            points = dated(groups[key])
            if not points or key in selected:
                continue
            later = [p for p in points if p[0] > end]
            if later:
                fact = min(later)[2]
                add(fact)
                audit.append({"entity": fact.entity, "attribute": fact.attribute, "fact_id": fact.fact_id})
                added_groups += 1
        first_record: Fact | None = None
        for attribute in record_attributes:
            if any(f.attribute == attribute for f in chosen):
                continue
            fact = self._successor(attribute, end)
            if fact is None:
                continue
            first_record = first_record or fact
            audit.append({"entity": fact.entity, "attribute": attribute, "fact_id": fact.fact_id})
            for item in [fact, *(f for f in self.kg.fact_records(fact.entity) if f.attribute not in records)]:
                add(item)
        return result, audit, first_record

    def _reverse_neighbours(self, resolved: list[str]) -> tuple[list[Fact], dict[str, Any]]:
        """facts whose value names a linked entity, then those subjects' other facts
        (subjects in order of first reference, capped)."""
        limit = self.kg.rules.reverse_neighbour_max_subjects
        referencing = [f for entity in resolved for f in self.kg.referencing_facts(entity)
                       if f.entity not in resolved]
        subjects = list(dict.fromkeys(f.entity for f in referencing))
        kept = subjects[:limit]
        added = [f for f in referencing if f.entity in kept]
        ids = {f.fact_id for f in added}
        for subject in kept:
            added.extend(f for f in self.kg.fact_records(subject) if f.fact_id not in ids)
        audit = {"subjects": kept, "n_subjects_found": len(subjects), "capped": len(subjects) > len(kept),
                 "n_facts": len(added)}
        return added, audit
