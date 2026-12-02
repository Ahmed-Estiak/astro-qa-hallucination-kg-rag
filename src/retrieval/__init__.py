"""Shared retriever for S1/S2 (proposal §6.3).

One method only: dense + sparse (BAAI/bge-m3) + lexical (BM25) fused with unweighted RRF,
no neural reranking. System code: never reads evaluation data (AGENTS.md "No answer leakage").
"""
from src.retrieval.index import (
    BGEM3Encoder,
    Chunk,
    EmbeddingCache,
    Encoder,
    FakeEncoder,
    RetrievalError,
    RetrievalIndex,
    embedding_text,
    load_chunk_store,
    tokenize,
)
from src.retrieval.retrieve import METHOD, Hit, Retriever
from src.retrieval.rrf import FusedItem, rrf_fuse

__all__ = [
    "BGEM3Encoder",
    "Chunk",
    "EmbeddingCache",
    "Encoder",
    "FakeEncoder",
    "FusedItem",
    "Hit",
    "METHOD",
    "RetrievalError",
    "RetrievalIndex",
    "Retriever",
    "embedding_text",
    "load_chunk_store",
    "rrf_fuse",
    "tokenize",
]
