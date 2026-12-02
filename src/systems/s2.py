"""S2 coverage-aware RAG with the T0/T1/T2 overlay (proposal §5.2, §6.3, §6.8.4).

1. Entities = `question_entities(question)` (shared extractor); for a registry (category)
   question (analysis) the registry candidates take their place. A broader candidate pool
   is retrieved per entity (`Retriever.retrieve_per_entity`, query `"<entity> <predicate>"`) with
   `pool_factor × budget(q)` words; a question without entities or candidates uses one query =
   the question text (logged as `pool_mode = question`).
2. Each pool chunk gets rule-based flags (§6.8.3, no LLM call): `has_entity` = any of those names
   occurs as a whole phrase in the chunk text (case-insensitive; vacuously true when there is
   none), `has_predicate` = the predicate keyword of the analysed attribute occurs. When the analysis gives a second predicate (attribute after a membership word, e.g.
   "recognized … radius"), it joins the per-entity query and either keyword counts — same
   analysis as S3 (parity). When the generic record route fired (`meta` / `class`),
   the matched cue and class words (`analysis.record_keywords`) join the query and the predicate
   check too, so S2 and S3 use the same record analysis.
   with `question_analysis.multi_attribute` the keywords of all analysed
   `attributes` (`analysis.predicates`) join the query and the predicate check (parity with S3).
3. `src.temporal.rerank(pool, tcond, budget(q), …)` picks whole chunks within budget(q): T0 = entity
   and predicate presence only, T1 + recency, T2 + direction-aware proximity to the target.
   With entities/candidates it runs **round-robin**: each name's best chunk in turn
   (`systems.s2_round_robin_rounds` passes, skip-and-continue), then the rest of the merged
   ranking. Per-name chunk counts are logged.

The budget is the same `budget(q)` for every T-condition.

Option (`retrieval.selection: top_k`): steps 1-2 as above, but the pools are the top
`pool_size` of each query (entity mode, 1-13 entities: one pool per entity — query
`retrieval.s2_entity_query` — plus the question pool; question mode: the question pool), entity names
and aliases and the predicate keywords are matched on the chunk body (no prefix, no markers), and
`src.retrieval.topk.s2_select` picks `k_total` units (round-robin entity part, order-key normal slots,
T2 filter reserve, T1 stages), then the shared word cap. n = the shared budget n.

`retrieval.s2_entity_pools` — `merged` (default, the per-entity and question
pools merged by RRF), `none` (ablation: no per-entity queries, one question pool; units still get
their names from the body, so the entity part runs as before) or `separate` (each per-entity query
is its own pool and the entity picks only from it; the question query is the normal-slot pool; see
`src.retrieval.topk.s2_select`). `retrieval.s2_entity_order`: `round_robin` (default) or `block`.

Option: with `retrieval.s2_predicate_all_synonyms` the predicate check uses every
`attribute_synonyms` phrase of the analysed attribute(s) (plus the record keywords), tolerant of a
simple plural (-s/-es on the last word, both ways), in `top_k` and `budget_fill`; the query keeps the
first synonym. With `retrieval.s2_entity_adjectives` (top_k) a unit also names an entity through an
adjective that `question_analysis.entity_adjectives` maps to it ("Martian" → Mars). Off = before.

Option (`temporal.t2_rules: v2`, top_k and T2 only): each unit also gets its v2 text dates
(`src.retrieval.topk_v2.text_dates`) read from the same marker-free body as the names and the
predicate, with per-sentence names/predicate flags, and the page's `verified_date` when the record has
one; `s2_select` then applies the v2 tiers. `v1` builds exactly the units of before.
The same text dates are built under v1 when `temporal.v1_parser_v2`, `v1_tiers` or
`v1_page_modified_first` is on (see `src.retrieval.topk`).
Option (`temporal.t2_rules: v1_1`, top_k and T2 only): the same text dates feed the claim binding of
`src.retrieval.topk_v1_1`; a question without predicate terms marks every sentence as having the
predicate (binding by entity only). Each selected entry gets `date_relation`, `date_link_strength` and
`claim_temporal_priority`; `counterevidence_question` sets the counterevidence flag.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Mapping

from src.analysis_q import QuestionAnalyzer
from src.retrieval.budget import budget_for_analysis
from src.retrieval.entities import question_entities
from src.retrieval.retrieve import Retriever
from src.retrieval.topk import TopKSettings, Unit, apply_word_cap, entity_mode, match_body, s2_select
from src.retrieval.topk_v1_1 import counterevidence_question
from src.systems.grounded import EvidenceItem, Selection
from src.temporal import Candidate, RerankSettings, group_counts, rerank, resolve_target_date
from src.temporal.rerank import mention_dates

PredicateFn = Callable[[str], "str | None"]


def mentions(text: str, phrase: str) -> bool:
    """Whole-phrase, case-insensitive match (`Mars` does not match `Marsh`)."""
    words = phrase.split()
    if not words:
        return False
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(w) for w in words) + r"(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _number_forms(word: str) -> list[str]:
    """The word plus simple plural/singular forms (-s / -es, both directions)."""
    forms = [word, word + "s", word + "es"]
    lower = word.casefold()
    if lower.endswith("es") and len(word) > 3:
        forms.append(word[:-2])
    if lower.endswith("s") and not lower.endswith("ss") and len(word) > 2:
        forms.append(word[:-1])
    return list(dict.fromkeys(forms))


def mentions_any_number(text: str, phrase: str) -> bool:
    """`mentions` that also accepts a simple plural/singular of the phrase's last word
    (moon ↔ moons, ring ↔ rings)."""
    words = phrase.split()
    if not words:
        return False
    head = r"\s+".join(re.escape(w) for w in words[:-1])
    last = "(?:" + "|".join(re.escape(f) for f in _number_forms(words[-1])) + ")"
    pattern = r"(?<!\w)" + (head + r"\s+" if head else "") + last + r"(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


class S2:
    """Evidence selector for S2 under T0/T1/T2."""

    name = "s2"

    def __init__(
        self,
        retriever: Retriever,
        temporal: Mapping[str, Any],
        *,
        pool_size: int,
        pool_factor: float,
        predicate_of: PredicateFn | None = None,
        analyzer: QuestionAnalyzer | None = None,
        rounds: int = 1,
        selection: str = "budget_fill",
        topk: TopKSettings | None = None,
        budget_settings: Mapping[str, Any] | None = None,
        predicate_all_synonyms: bool = False,
        entity_adjectives: bool = False,
    ):
        if selection == "top_k" and topk is None:
            raise ValueError("S2 top_k selection needs TopKSettings")
        if pool_factor < 1:
            raise ValueError("systems.s2_pool_factor must be >= 1 (the pool is broader than the budget)")
        self.retriever = retriever
        self.temporal = temporal
        self.settings = RerankSettings.from_config({"temporal": temporal})
        self.pool_size = pool_size
        self.pool_factor = pool_factor
        self.predicate_of = predicate_of
        self.analyzer = analyzer
        self.rounds = rounds
        self.selection = selection
        self.topk = topk
        self.budget_settings = budget_settings
        self.predicate_all_synonyms = predicate_all_synonyms
        self.entity_adjectives = entity_adjectives

    def _match_keywords(self, analysis: Any, keywords: list[str]) -> list[str]:
        """Predicate check terms: today's keywords, plus with the switch every lexicon
        synonym of the analysed attribute(s); the query still uses `keywords`."""
        if not self.predicate_all_synonyms or analysis is None or self.predicate_of or self.analyzer is None:
            return keywords
        lexicon = self.analyzer.settings.attribute_synonyms
        attributes = (*analysis.attributes, analysis.attribute, analysis.second_attribute)
        synonyms = (p for a in dict.fromkeys(a for a in attributes if a) for p in lexicon.get(a, ()))
        return list(dict.fromkeys((*keywords, *synonyms)))

    def _has_predicate(self, text: str, keywords: list[str]) -> bool:
        match = mentions_any_number if self.predicate_all_synonyms else mentions
        return any(match(text, k) for k in keywords)

    def select(self, question: str, tcond: str, budget_words: int) -> Selection:
        analysis = self.analyzer.analyze(question) if self.analyzer else None
        if analysis is not None and analysis.candidates:
            entities, names_from = list(analysis.evidence_names), "registry"
        else:
            # Same extractor settings and registry lookup as the analysis (parity with S3).
            settings = self.analyzer.settings.entities if self.analyzer else None
            known = self.analyzer.known_name if self.analyzer else None
            entities, names_from = question_entities(question, settings, known), "question"
        if self.predicate_of:
            predicate = self.predicate_of(question)
        else:
            predicate = analysis.predicate if analysis else None
        second = analysis.second_predicate if analysis and not self.predicate_of else None
        record_words = analysis.record_keywords if analysis and not self.predicate_of \
            and analysis.record_route in ("meta", "class") else ()
        # the predicates of every analysed attribute (just the primary when the switch is off).
        others = analysis.predicates if analysis and not self.predicate_of else ()
        keywords = list(dict.fromkeys(str(p) for p in (predicate, *others, second, *record_words) if p))
        query_predicate = " ".join(keywords) or None
        match_keywords = self._match_keywords(analysis, keywords)
        if self.selection == "top_k":
            return self._select_top_k(question, tcond, budget_words, analysis, entities, names_from,
                                      predicate, keywords, query_predicate, match_keywords)
        pool_words = int(budget_words * self.pool_factor)
        if entities:
            hits = self.retriever.retrieve_per_entity(entities, query_predicate, pool_words)
            pool_mode = "entities"
        else:
            hits = self.retriever.retrieve(question, budget_words=pool_words, pool_size=self.pool_size)
            pool_mode = "question"
        retrieval_audit = dict(self.retriever.last_audit)

        chunks = self.retriever.index.by_id
        pool = []
        for hit in hits:
            chunk = chunks[hit.chunk_id]
            record = chunk.record
            named = tuple(e for e in entities if mentions(chunk.text, e))
            pool.append(
                Candidate(
                    chunk_id=chunk.chunk_id,
                    n_words=chunk.n_words,
                    has_entity=not entities or bool(named),
                    has_predicate=self._has_predicate(chunk.text, match_keywords),
                    effective_date=str(record.get("effective_date") or ""),
                    date_mentions=tuple(record.get("date_mentions") or ()),
                    groups=named,
                )
            )
        target = analysis.target if analysis else resolve_target_date(question, self.temporal)
        groups = entities or None
        chosen = rerank(pool, tcond, budget_words=budget_words, settings=self.settings, target_date=target,
                        groups=groups, rounds=self.rounds)
        items = [EvidenceItem(c.chunk_id, chunks[c.chunk_id].text, c.n_words) for c in chosen]
        audit = {
            "entities": entities,
            "entities_from": names_from,
            "analysis": analysis.audit() if analysis else None,
            "predicate": predicate,
            "query_predicate": query_predicate,
            "predicate_keywords": match_keywords,
            "pool_mode": pool_mode,
            "pool_words": pool_words,
            "pool_size": len(pool),
            "pool_with_entity": sum(c.has_entity for c in pool),
            "target_date": target.value.isoformat(),
            "target_range": [target.start.isoformat(), target.end.isoformat(), target.direction],
            "target_source": target.source,
            "target_ambiguous": target.ambiguous,
            "round_robin_rounds": self.rounds if groups else 0,
            "entity_chunk_counts": group_counts(chosen, pool, groups) if groups else {},
            "selected": [{"chunk_id": c.chunk_id, "pool_rank": c.pool_rank, "score": c.score,
                          "temporal_score": c.temporal_score, "source": c.source} for c in chosen],
            "retrieval": retrieval_audit,
        }
        return Selection(items, budget_words, audit)

    def _adjectives_of(self, entity: str) -> list[str]:
        """adjectives `question_analysis.entity_adjectives` maps to `entity` (reverse lookup
        of the existing map; same name case-insensitively, or the same registry entry)."""
        if not self.entity_adjectives or self.analyzer is None:
            return []
        table = self.analyzer.settings.entities.entity_adjectives
        registry = getattr(self.analyzer, "registry", None)
        resolve = getattr(registry, "resolve", None)
        key = resolve(entity) if resolve else None
        return [adjective for adjective, name in table.items()
                if name.casefold() == entity.casefold() or (key is not None and resolve(name) == key)]

    def _names_in(self, body: str, entities: list[str]) -> frozenset[str]:
        """Entities named in a chunk body: the name itself, or (with the KG registry) any registry
        alias of it, via the registry's own label lookup (`resolve` + `mentions`), or (switch) an
        entity adjective of it."""
        registry = self.analyzer.registry if self.analyzer else None
        resolve, found = getattr(registry, "resolve", None), getattr(registry, "mentions", None)
        canonical = set(found(body)) if resolve and found else set()
        return frozenset(e for e in entities if mentions(body, e) or (resolve and resolve(e) in canonical)
                         or any(mentions(body, a) for a in self._adjectives_of(e)))

    def _select_top_k(self, question: str, tcond: str, word_cap: int, analysis: Any, entities: list[str],
                      names_from: str, predicate: str | None, keywords: list[str],
                      query_predicate: str | None, match_keywords: list[str]) -> Selection:
        """top-K selection; see the module docstring."""
        assert self.topk is not None
        topk = self.topk
        if analysis is not None and self.budget_settings is not None:
            n = budget_for_analysis(analysis, self.budget_settings).n
        else:
            n = max(1, len(entities))
        use_entities = entity_mode(len(entities), n, topk)
        pools_mode = topk.s2_entity_pools if use_entities else None
        entity_queries: list[tuple[str, str]] = []  # (entity, query); none = no per-entity query
        if use_entities and pools_mode != "none":
            for e in entities:
                if topk.s2_entity_query == "question_entity":
                    entity_queries.append((e, " ".join(p for p in (question, e, " ".join(keywords)) if p)))
                else:
                    entity_queries.append((e, f"{e} {query_predicate}" if query_predicate else e))
        chunks = self.retriever.index.by_id
        names_of: dict[str, frozenset[str]] = {}
        # The v1 switches `v1_parser_v2` / `v1_tiers` read the same text dates, and
        # `v1_page_modified_first` the verified date; with every switch off the units are as before.
        claim_rules = tcond == "T2" and topk.t2_rules == "v1_1"
        v2 = tcond == "T2" and (topk.t2_rules in ("v2", "v1_1") or bool(
            {"v1_parser_v2", "v1_tiers", "v1_page_modified_first"} & set(topk.v1_switches)))
        dates_of: dict[str, Any] = {}

        def dates(chunk_id: str, body: str) -> Any:
            """V2 text dates of one body (cached per chunk; same matchers as the chunk flags)."""
            if chunk_id not in dates_of:
                from src.retrieval.topk_v2 import text_dates

                vacuous = claim_rules and not match_keywords  # No predicate terms → entity only
                dates_of[chunk_id] = text_dates(
                    body, lambda s: self._names_in(s, entities) if use_entities else frozenset(),
                    (lambda s: True) if vacuous else (lambda s: self._has_predicate(s, match_keywords)),
                    topk.t2_year_min, topk.t2_year_max)
            return dates_of[chunk_id]

        def units_of(hits: list[Any]) -> list[Unit]:
            """Units in the hits' order (rank 1 = first); entity/predicate terms on the body."""
            units = []
            for rank, hit in enumerate(hits, 1):
                chunk = chunks[hit.chunk_id]
                record = chunk.record
                body = match_body(record, chunk.text, chunk.context_prefix)
                if hit.chunk_id not in names_of:
                    names_of[hit.chunk_id] = self._names_in(body, entities) if use_entities else frozenset()
                units.append(Unit(hit.chunk_id, rank, hit.n_words,
                                  has_predicate=self._has_predicate(body, match_keywords),
                                  names=names_of[hit.chunk_id],
                                  date_mentions=tuple(record.get("date_mentions") or ()),
                                  pub_date=str(record.get("pub_date") or ""),
                                  modified_date=str(record.get("modified_date") or ""),
                                  url=str(record.get("url") or ""),
                                  **({"verified_date": str(record.get("verified_date") or ""),
                                      "v2": dates(hit.chunk_id, body)} if v2 else {})))
            return units

        entity_pools: dict[str, list[Unit]] | None = None
        if pools_mode == "separate":
            # one pool per entity query (own rank) + the question pool, not merged.
            audits = []
            entity_pools = {}
            for e, query in entity_queries:
                entity_pools[e] = units_of(self.retriever.pool([query], topk.pool_size))
                audits.append(dict(self.retriever.last_audit))
            units = units_of(self.retriever.pool([question], topk.pool_size))
            audits.append(dict(self.retriever.last_audit))
            retrieval_audit: dict[str, Any] = {"mode": "separate_pools",
                                               "queries": [*(q for _, q in entity_queries), question],
                                               "per_query": audits}
            n_pool = len({u.chunk_id for u in units} | {u.chunk_id for p in entity_pools.values() for u in p})
        else:
            # merged: entity queries + question merged by RRF; none: question only.
            units = units_of(self.retriever.pool([*(q for _, q in entity_queries), question], topk.pool_size))
            retrieval_audit = dict(self.retriever.last_audit)
            n_pool = len(units)
        target = None
        if tcond == "T2":
            target = analysis.target if analysis else resolve_target_date(question, self.temporal)
        chosen, detail = s2_select(units, entities if use_entities else [], n, tcond, topk, target, entity_pools,
                                   **({"claim_question": counterevidence_question(question, analysis)}
                                      if claim_rules else {}))
        claim_units = detail.pop("t2_claim_units", {})
        claim_validation = False
        claim_successor = None
        if (topk.record_claim_validation and tcond == "T2" and target is not None
                and target.source == "explicit" and analysis is not None
                and analysis.record_route in ("meta", "class", "phrase") and analysis.attribute):
            end = target.end
            selected_ids = {u.chunk_id for u, _ in chosen}
            pool_units = [*units, *(u for pool in (entity_pools or {}).values() for u in pool)]
            later = []
            for unit in pool_units:
                if unit.chunk_id in selected_ids or not unit.has_predicate:
                    continue
                dates = [d for d in mention_dates(unit.date_mentions, topk.mention_anchor) if d > end]
                if dates:
                    later.append((min(dates), unit.rank, unit))
            if later and chosen:
                _, _, successor = min(later, key=lambda item: (item[0], item[1], item[2].chunk_id))
                chosen[-1] = (successor, "record_claim_successor")
                claim_validation = True
                claim_successor = successor.chunk_id
        items = [EvidenceItem(u.chunk_id, chunks[u.chunk_id].text, u.n_words) for u, _ in chosen]
        items, cap_hit = apply_word_cap(items, word_cap, lambda i: i.n_words)
        audit: dict[str, Any] = {
            "entities": entities,
            "entities_from": names_from,
            "analysis": analysis.audit() if analysis else None,
            "predicate": predicate,
            "query_predicate": query_predicate,
            "predicate_keywords": match_keywords,
            "s2_entity_query": topk.s2_entity_query if entity_queries else None,
            "n": n,
            "pool_size": n_pool,
            "pool_with_entity": sum(bool(names) for names in names_of.values()),
            **detail,
            "word_cap": word_cap,
            "word_cap_hit": cap_hit,
            "selected": [{"chunk_id": u.chunk_id, "pool_rank": u.rank, "source": source,
                          **claim_units.get(u.chunk_id, {})} for u, source in chosen[: len(items)]],
            "retrieval": retrieval_audit,
            "record_claim_validation": claim_validation,
            "record_claim_successor": claim_successor,
        }
        if target is not None:
            audit.update({"target_date": target.value.isoformat(), "target_source": target.source,
                          "target_range": [target.start.isoformat(), target.end.isoformat(), target.direction],
                          "target_ambiguous": target.ambiguous})
        return Selection(items, word_cap, audit)
