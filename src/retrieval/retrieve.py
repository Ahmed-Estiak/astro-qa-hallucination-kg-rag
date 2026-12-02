"""Retrieval API for S1 (single query) and S2 (per entity) with the word budget.

Method (proposal §6.3): BM25 lexical + bge-m3 dense + bge-m3 sparse, each ranked to a
candidate pool, fused with unweighted RRF (k from config). No reranking, no fallback: a method
other than `METHOD`, or a missing index/encoder, raises `RetrievalError`.

Budget rule: take chunks in rank order and stop before the first chunk that would push the
total body word count (`n_words`, prefix not counted) over the budget.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.retrieval.index import (
    BGEM3Encoder,
    EmbeddingCache,
    Encoder,
    RetrievalError,
    RetrievalIndex,
    chunk_store_namespace,
    load_chunk_store,
)
from src.retrieval.rrf import FusedItem, rrf_fuse

METHOD = "rrf_dense_sparse_bm25"
COMPONENTS = ("dense", "lexical", "sparse")


@dataclass(frozen=True)
class Hit:
    """One evidence chunk. `rank` = 1-based position in the returned evidence list;
    `rrf_score`/`component_ranks` come from the ranking the chunk was taken from (`source`)."""

    chunk_id: str
    doc_id: str
    rank: int
    rrf_score: float
    component_ranks: dict[str, int | None]
    n_words: int
    source: str = "query"


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 3)


class Retriever:
    """Wraps one `RetrievalIndex`; records an audit dict for every call in `last_audit`."""

    def __init__(
        self,
        index: RetrievalIndex | None,
        *,
        rrf_k: int = 60,
        pool_size: int = 100,
        method: str = METHOD,
    ):
        if index is None:
            raise RetrievalError("No retrieval index given")
        if index.encoder is None:
            raise RetrievalError("Retrieval index has no encoder")
        if method != METHOD:
            raise RetrievalError(f"Unsupported retrieval method {method!r}; only {METHOD!r} is implemented")
        self.index = index
        self.rrf_k = rrf_k
        self.pool_size = pool_size
        self.method = method
        self.last_audit: dict[str, Any] = {}

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        encoder: Encoder | None = None,
        chunk_store: str | Path | None = None,
        root: str | Path = ".",
    ) -> "Retriever":
        """Build from `config.yaml` (`retrieval:` + `paths:`). Default encoder = bge-m3."""
        settings = config["retrieval"]
        paths = config["paths"]
        store = Path(root) / (chunk_store or settings.get("chunk_store") or paths["corpus_chunks"])
        if encoder is None:
            encoder = BGEM3Encoder.from_config(config)
        chunks = load_chunk_store(store)
        cache = EmbeddingCache(
            Path(root) / paths["embedding_cache"], encoder.name, encoder.revision, chunk_store_namespace(chunks)
        )
        index = RetrievalIndex(
            chunks,
            encoder,
            cache=cache,
            bm25_k1=float(settings["bm25_k1"]),
            bm25_b=float(settings["bm25_b"]),
        )
        return cls(
            index,
            rrf_k=int(settings.get("rrf_k", 60)),
            pool_size=int(settings["pool_size"]),
            method=str(settings.get("method", METHOD)),
        )

    def _rank(self, query: str, pool_size: int, timings: dict[str, float]) -> list[FusedItem]:
        if pool_size <= 0:
            raise ValueError("pool_size must be > 0")
        start = time.perf_counter()
        lexical = self.index.rank_lexical(query, pool_size)
        timings["lexical_ms"] = timings.get("lexical_ms", 0.0) + _ms(start)
        start = time.perf_counter()
        dense_q, sparse_q = self.index.encoder.encode([query])
        timings["encode_query_ms"] = timings.get("encode_query_ms", 0.0) + _ms(start)
        start = time.perf_counter()
        dense = self.index.rank_dense(dense_q[0], pool_size)
        sparse = self.index.rank_sparse(sparse_q[0], pool_size)
        timings["dense_sparse_ms"] = timings.get("dense_sparse_ms", 0.0) + _ms(start)
        start = time.perf_counter()
        fused = rrf_fuse(
            {
                "dense": [cid for cid, _ in dense],
                "lexical": [cid for cid, _ in lexical],
                "sparse": [cid for cid, _ in sparse],
            },
            k=self.rrf_k,
        )
        timings["fuse_ms"] = timings.get("fuse_ms", 0.0) + _ms(start)
        return fused

    def _take(
        self,
        ranking: Sequence[FusedItem],
        budget: int,
        taken: list[Hit],
        source: str,
    ) -> int:
        """Append chunks in rank order (skipping ones already taken) until the next would exceed
        `budget`; return the words used."""
        used = 0
        chosen = {hit.chunk_id for hit in taken}
        for item in ranking:
            if item.chunk_id in chosen:
                continue
            chunk = self.index.by_id[item.chunk_id]
            if used + chunk.n_words > budget:
                break
            used += chunk.n_words
            chosen.add(item.chunk_id)
            taken.append(
                Hit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    rank=len(taken) + 1,
                    rrf_score=item.score,
                    component_ranks=dict(item.component_ranks),
                    n_words=chunk.n_words,
                    source=source,
                )
            )
        return used

    def _audit(self, mode: str, queries: list[str], budget: int, pool_size: int, hits: list[Hit],
               timings: dict[str, float], start: float, extra: dict[str, Any] | None = None) -> None:
        executed = METHOD
        if executed != self.method:  # no silent fallback (pilot lesson 4)
            raise RetrievalError(f"Executed {executed!r} but {self.method!r} was requested")
        timings["total_ms"] = _ms(start)
        self.last_audit = {
            "requested_method": self.method,
            "executed_method": executed,
            "mode": mode,
            "queries": queries,
            "encoder": self.index.encoder.name,
            "encoder_revision": self.index.encoder.revision,
            "rrf_k": self.rrf_k,
            "pool_size": pool_size,
            "budget_words": budget,
            "budget_used": sum(hit.n_words for hit in hits),
            "n_hits": len(hits),
            "chunk_ids": [hit.chunk_id for hit in hits],
            "timings": timings,
            **(extra or {}),
        }

    def retrieve(self, query: str, *, budget_words: int, pool_size: int) -> list[Hit]:
        """S1: one query (the question text), fused ranking cut to the word budget."""
        if budget_words < 0:
            raise ValueError("budget_words must be >= 0")
        start = time.perf_counter()
        timings: dict[str, float] = {}
        ranking = self._rank(query, pool_size, timings)
        hits: list[Hit] = []
        self._take(ranking, budget_words, hits, "query")
        self._audit("single", [query], budget_words, pool_size, hits, timings, start)
        return hits

    def pool(self, queries: Sequence[str], pool_size: int) -> list[Hit]:
        """Top-K selection: the top `pool_size` of each query's fused ranking; several
        queries are merged by RRF over those lists (union, each chunk once). No word budget."""
        if not queries:
            raise ValueError("pool needs at least one query")
        start = time.perf_counter()
        timings: dict[str, float] = {}
        rankings = [self._rank(query, pool_size, timings)[:pool_size] for query in queries]
        merged = rankings[0] if len(rankings) == 1 else rrf_fuse(
            {f"query:{i}": [item.chunk_id for item in r] for i, r in enumerate(rankings)}, k=self.rrf_k
        )
        hits: list[Hit] = []
        self._take(merged, 10**12, hits, "pool")
        self._audit("pool", list(queries), 0, pool_size, hits, timings, start,
                    {"pool_sizes": [len(r) for r in rankings]})
        return hits

    def retrieve_per_entity(
        self, entities: list[str], predicate: str | None, budget_words: int
    ) -> list[Hit]:
        """S2 interface: one query per entity (`"<entity> <predicate>"`), budget split equally
        (floor division) across entities, then the leftover words filled from the merged ranking
        (RRF over the per-entity fused rankings). Chunks are never repeated."""
        if not entities:
            raise ValueError("retrieve_per_entity needs at least one entity")
        if budget_words < 0:
            raise ValueError("budget_words must be >= 0")
        start = time.perf_counter()
        timings: dict[str, float] = {}
        queries = [f"{entity} {predicate}".strip() if predicate else entity for entity in entities]
        rankings = [self._rank(query, self.pool_size, timings) for query in queries]
        share = budget_words // len(entities)
        hits: list[Hit] = []
        used_per_entity = [self._take(r, share, hits, f"entity:{i}") for i, r in enumerate(rankings)]
        # Merged hits report the merged RRF score and their rank in each entity's fused list.
        merged = rrf_fuse(
            {f"entity:{i}": [item.chunk_id for item in r] for i, r in enumerate(rankings)}, k=self.rrf_k
        )
        leftover = budget_words - sum(used_per_entity)
        used_leftover = self._take(merged, leftover, hits, "merged")
        self._audit(
            "per_entity",
            queries,
            budget_words,
            self.pool_size,
            hits,
            timings,
            start,
            {"entity_share_words": share, "entity_words_used": used_per_entity, "leftover_words_used": used_leftover},
        )
        return hits
