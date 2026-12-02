"""S1 naive RAG (proposal §5.2, §6.3).

One query = the question text, the shared RRF retriever. No registry and no entity logic.
- `retrieval.selection: budget_fill` (before this option): whole chunks in rank order up to the word
  budget supplied by the shared runner; S1 runs only under tcond `none`.
- `retrieval.selection: top_k`: always `k_total` units of the question pool
  (`src.retrieval.topk.s1_select`): T0 (`none` = T0) top by rank, T1 staged page dates, T2 filter +
  dated/undated split; then the shared word cap.
- (`temporal.t2_rules: v1_1`, top_k and T2 only): the T2 dates are bound to the question's claim
  (`src.retrieval.topk_v1_1`). Only for that binding, S1 reads the question's named entities (shared
  extractor) and, when an `analyzer` is given, its predicate terms, and builds per-sentence flags on
  the chunk body; retrieval stays the question query only and the selection stays the v1 S1 split.
  Each selected entry gets `date_relation`, `date_link_strength` and `claim_temporal_priority`.
"""
from __future__ import annotations

from typing import Any, Mapping

from src.retrieval.entities import question_entities
from src.retrieval.retrieve import Retriever
from src.retrieval.topk import TopKSettings, Unit, apply_word_cap, match_body, s1_select
from src.retrieval.topk_v1_1 import counterevidence_question
from src.retrieval.topk_v2 import text_dates
from src.systems.grounded import EvidenceItem, Selection
from src.systems.s2 import mentions
from src.temporal import resolve_target_date


class S1:
    """Evidence selector for S1."""

    name = "s1"

    def __init__(self, retriever: Retriever, *, pool_size: int, selection: str = "budget_fill",
                 topk: TopKSettings | None = None, temporal: Mapping[str, Any] | None = None,
                 analyzer: Any = None):
        if selection == "top_k" and (topk is None or temporal is None):
            raise ValueError("S1 top_k selection needs TopKSettings and the temporal config")
        self.retriever = retriever
        self.pool_size = pool_size
        self.selection = selection
        self.topk = topk
        self.temporal = temporal
        self.analyzer = analyzer  # Read only under `t2_rules: v1_1` (claim binding)

    def select(self, question: str, tcond: str, budget_words: int) -> Selection:
        if self.selection == "top_k":
            return self._select_top_k(question, tcond, budget_words)
        if tcond != "none":
            raise ValueError(f"S1 has no temporal overlay; tcond must be 'none', got {tcond!r}")
        hits = self.retriever.retrieve(question, budget_words=budget_words, pool_size=self.pool_size)
        chunks = self.retriever.index.by_id
        items = [EvidenceItem(h.chunk_id, chunks[h.chunk_id].text, h.n_words) for h in hits]
        audit = {"retrieval": dict(self.retriever.last_audit)}
        return Selection(items, budget_words, audit)

    def _select_top_k(self, question: str, tcond: str, word_cap: int) -> Selection:
        assert self.topk is not None and self.temporal is not None
        hits = self.retriever.pool([question], self.topk.pool_size)
        retrieval_audit = dict(self.retriever.last_audit)
        chunks = self.retriever.index.by_id
        claim_rules = tcond == "T2" and self.topk.t2_rules == "v1_1"
        entities, binding, analysis = self._claim_terms(question) if claim_rules else ([], None, None)
        units = []
        for rank, hit in enumerate(hits, 1):
            record = chunks[hit.chunk_id].record
            units.append(Unit(hit.chunk_id, rank, hit.n_words,
                              date_mentions=tuple(record.get("date_mentions") or ()),
                              pub_date=str(record.get("pub_date") or ""),
                              modified_date=str(record.get("modified_date") or ""),
                              url=str(record.get("url") or ""),
                              **({"v2": binding(match_body(record, chunks[hit.chunk_id].text,
                                                           chunks[hit.chunk_id].context_prefix))}
                                 if binding else {})))
        target = resolve_target_date(question, self.temporal) if tcond == "T2" else None
        if claim_rules:
            chosen, detail = s1_select(units, tcond, self.topk, target, entities,
                                       counterevidence_question(question, analysis))
        else:
            chosen, detail = s1_select(units, tcond, self.topk, target)
        claim_units = detail.pop("t2_claim_units", {})
        items = [EvidenceItem(u.chunk_id, chunks[u.chunk_id].text, u.n_words) for u in chosen]
        items, cap_hit = apply_word_cap(items, word_cap, lambda i: i.n_words)
        audit: dict[str, Any] = {
            "selection_mode": "question",
            "k_total": self.topk.k_total,
            "pool_size": len(units),
            **detail,
            "word_cap": word_cap,
            "word_cap_hit": cap_hit,
            "selected": [{"chunk_id": u.chunk_id, "pool_rank": u.rank, **claim_units.get(u.chunk_id, {})}
                         for u in chosen[: len(items)]],
            "retrieval": retrieval_audit,
        }
        if target is not None:
            audit.update({"target_date": target.value.isoformat(), "target_source": target.source,
                          "target_range": [target.start.isoformat(), target.end.isoformat(), target.direction]})
        return Selection(items, word_cap, audit)

    def _claim_terms(self, question: str) -> tuple[list[str], Any, Any]:
        """The question's named entities and a body → `TextDates` function (per-sentence entity /
        predicate flags + v2 date mentions) for the claim binding. No predicate terms (no analyzer, or
        none analysed) → every sentence has the predicate; no entities → binding by predicate only."""
        assert self.topk is not None
        analysis = self.analyzer.analyze(question) if self.analyzer else None
        settings = self.analyzer.settings.entities if self.analyzer else None
        known = self.analyzer.known_name if self.analyzer else None
        entities = question_entities(question, settings, known)
        keywords: list[str] = []
        if analysis is not None:
            record = analysis.record_keywords if analysis.record_route in ("meta", "class") else ()
            keywords = list(dict.fromkeys(str(p) for p in (analysis.predicate, *analysis.predicates,
                                                            analysis.second_predicate, *record) if p))

        def names_in(text: str) -> frozenset[str]:
            return frozenset(e for e in entities if mentions(text, e))

        def has_predicate(text: str) -> bool:
            return not keywords or any(mentions(text, k) for k in keywords)

        return entities, lambda body: text_dates(body, names_in, has_predicate, self.topk.t2_year_min,
                                                 self.topk.t2_year_max), analysis
