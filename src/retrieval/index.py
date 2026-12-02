"""Chunk store, BM25 lexical index, pluggable encoders and embedding cache (proposal §6.3).

- Chunk store: JSONL written by the corpus builder, one chunk per line with at least
  `chunk_id, doc_id, text, n_words` and usually `context_prefix`.
- Embedding text = context prefix + chunk text. The builder already writes `text` with the
  prefix in front (`"<title> > <section>: <body>"`); it is added only when missing.
- Lexical = standard BM25 (rank_bm25 `BM25Okapi`) over a simple deterministic tokenizer.
- Dense + sparse = `BAAI/bge-m3` via FlagEmbedding, local only; `FakeEncoder` for tests.
- Embedding cache keyed by sha256(embedding text) under a directory per model + revision.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

SparseVec = dict[str, float]

_TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W_]+", re.UNICODE)


class RetrievalError(RuntimeError):
    """Raised instead of any silent fallback (pilot lesson 4): missing index, encoder or method."""


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokens; decimals kept whole ("1.5"), no stemming, no stopword list."""
    return _TOKEN.findall(text.lower())


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit. `n_words` counts body words only (prefix not counted)."""

    chunk_id: str
    doc_id: str
    text: str
    context_prefix: str
    n_words: int
    record: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)


def embedding_text(chunk: Chunk) -> str:
    """Context prefix + chunk text, without doubling a prefix the builder already added."""
    prefix = chunk.context_prefix.strip()
    if not prefix or chunk.text.startswith(f"{prefix}:"):
        return chunk.text
    return f"{prefix}: {chunk.text}"


def chunk_store_namespace(chunks: Sequence[Chunk]) -> str:
    """The store's `chunker_id` (sliding chunker), or "" for older stores; mixed ids fail loudly."""
    ids = {str(chunk.record.get("chunker_id") or "") for chunk in chunks}
    if len(ids) > 1:
        raise RetrievalError(f"Chunk store mixes chunker settings: {sorted(ids)}")
    return next(iter(ids), "")


def load_chunk_store(path: str | Path) -> list[Chunk]:
    """Load a chunk JSONL; fail loudly on a missing file, missing fields or duplicate ids."""
    source = Path(path)
    if not source.is_file():
        raise RetrievalError(f"Chunk store not found: {source}")
    chunks: list[Chunk] = []
    seen: set[str] = set()
    with source.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [key for key in ("chunk_id", "doc_id", "text", "n_words") if key not in row]
            if missing:
                raise RetrievalError(f"{source}:{line_no} missing fields {missing}")
            chunk_id = str(row["chunk_id"])
            if chunk_id in seen:
                raise RetrievalError(f"{source}:{line_no} duplicate chunk_id {chunk_id}")
            seen.add(chunk_id)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=str(row["doc_id"]),
                    text=str(row["text"]),
                    context_prefix=str(row.get("context_prefix") or ""),
                    n_words=int(row["n_words"]),
                    record=row,
                )
            )
    if not chunks:
        raise RetrievalError(f"Chunk store is empty: {source}")
    return chunks


class Encoder(ABC):
    """Dense + sparse encoder interface. Dense rows are L2-normalised so dot product = cosine."""

    name: str
    revision: str

    @abstractmethod
    def encode_dense(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n, dim) float32 array."""

    @abstractmethod
    def encode_sparse(self, texts: Sequence[str]) -> list[SparseVec]:
        """Return one {token: weight} mapping per text."""

    def encode(self, texts: Sequence[str]) -> tuple[np.ndarray, list[SparseVec]]:
        """Both representations; encoders that compute them in one pass override this."""
        return self.encode_dense(texts), self.encode_sparse(texts)


class FakeEncoder(Encoder):
    """Deterministic test encoder: hashed bag-of-words dense vectors and term-frequency sparse weights."""

    def __init__(self, dim: int = 64, revision: str = "fake-v1"):
        self.name = "fake-hash-encoder"
        self.revision = revision
        self.dim = dim
        self.calls = 0
        self.texts_encoded = 0

    def _slot(self, token: str) -> int:
        return int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:4], "big") % self.dim

    def encode_dense(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                out[row, self._slot(token)] += 1.0
            norm = float(np.linalg.norm(out[row]))
            if norm > 0:
                out[row] /= norm
        return out

    def encode_sparse(self, texts: Sequence[str]) -> list[SparseVec]:
        vectors: list[SparseVec] = []
        for text in texts:
            counts: dict[str, float] = {}
            for token in tokenize(text):
                counts[token] = counts.get(token, 0.0) + 1.0
            total = sum(counts.values()) or 1.0
            vectors.append({token: count / total for token, count in sorted(counts.items())})
        return vectors

    def encode(self, texts: Sequence[str]) -> tuple[np.ndarray, list[SparseVec]]:
        self.calls += 1
        self.texts_encoded += len(texts)
        return self.encode_dense(texts), self.encode_sparse(texts)


class BGEM3Encoder(Encoder):
    """`BAAI/bge-m3` dense + sparse via FlagEmbedding. Lazy import; fp16 only on CUDA.

    The model revision must be pinned in config (`retrieval.model_revision`); the weights are
    resolved with huggingface_hub at that exact revision. No ColBERT vectors (no reranking).
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None,
        *,
        use_fp16: bool = True,
        batch_size: int = 16,
        max_length: int = 1024,
    ):
        if not revision:
            raise RetrievalError("BGEM3Encoder needs a pinned model revision (config retrieval.model_revision)")
        self.name = model_name
        self.revision = revision
        self.use_fp16 = use_fp16
        self.batch_size = batch_size
        self.max_length = max_length
        self._model: Any = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "BGEM3Encoder":
        settings = config["retrieval"]
        return cls(
            settings["model_name"],
            settings.get("model_revision"),
            use_fp16=bool(settings.get("use_fp16", True)),
            batch_size=int(settings.get("encode_batch_size", 16)),
            max_length=int(settings.get("encode_max_length", 1024)),
        )

    def _load(self) -> Any:
        if self._model is None:
            try:
                import torch
                from FlagEmbedding import BGEM3FlagModel
                from huggingface_hub import snapshot_download
            except ImportError as exc:  # no silent fallback to another encoder
                raise RetrievalError(f"bge-m3 encoder unavailable: {exc}") from exc
            # /preflight: retrieval must use the already-cached, pinned model
            # and never perform a network lookup while loading the encoder.
            local_path = snapshot_download(
                repo_id=self.name,
                revision=self.revision,
                local_files_only=True,
            )
            fp16 = self.use_fp16 and torch.cuda.is_available()
            self._model = BGEM3FlagModel(local_path, use_fp16=fp16)
        return self._model

    def encode(self, texts: Sequence[str]) -> tuple[np.ndarray, list[SparseVec]]:
        output = self._load().encode(
            list(texts),
            batch_size=self.batch_size,
            max_length=self.max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense = np.asarray(output["dense_vecs"], dtype=np.float32).reshape(len(texts), -1)
        sparse = [{str(k): float(v) for k, v in weights.items()} for weights in output["lexical_weights"]]
        return dense, sparse

    def encode_dense(self, texts: Sequence[str]) -> np.ndarray:
        return self.encode(texts)[0]

    def encode_sparse(self, texts: Sequence[str]) -> list[SparseVec]:
        return self.encode(texts)[1]


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Cache-first embedding store: `<root>/<model>@<revision>/` with `entries.jsonl` (key, row,
    sparse) and dense rows in append-only `dense_NNNNN.npy` shards. Re-embeds only new texts."""

    def __init__(self, root: str | Path, model_name: str, revision: str, namespace: str = ""):
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{model_name}@{revision}")
        self.dir = Path(root) / slug
        if namespace:  # One cache per chunker setting (`chunker_id`), so variants never mix
            self.dir = self.dir / re.sub(r"[^A-Za-z0-9._-]+", "_", namespace)
        self._dense: list[np.ndarray] = []
        self._sparse: list[SparseVec] = []
        self._rows: dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        entries = self.dir / "entries.jsonl"
        if not entries.is_file():
            return
        shards = sorted(self.dir.glob("dense_*.npy"))
        dense = np.concatenate([np.load(p) for p in shards]) if shards else np.zeros((0, 0), np.float32)
        with entries.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    entry = json.loads(line)
                    self._rows[entry["key"]] = len(self._sparse)
                    self._sparse.append(entry["sparse"])
        if dense.shape[0] != len(self._sparse):
            raise RetrievalError(f"Embedding cache is inconsistent: {self.dir}")
        self._dense = list(dense)

    def __contains__(self, key: str) -> bool:
        return key in self._rows

    def __len__(self) -> int:
        return len(self._rows)

    def get(self, key: str) -> tuple[np.ndarray, SparseVec]:
        row = self._rows[key]
        return self._dense[row], self._sparse[row]

    def add(self, keys: Sequence[str], dense: np.ndarray, sparse: Sequence[SparseVec]) -> None:
        if not keys:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        shard = self.dir / f"dense_{len(list(self.dir.glob('dense_*.npy'))) + 1:05d}.npy"
        np.save(shard, np.asarray(dense, dtype=np.float32))
        with (self.dir / "entries.jsonl").open("a", encoding="utf-8") as handle:
            for key, vec, weights in zip(keys, dense, sparse):
                self._rows[key] = len(self._sparse)
                self._dense.append(np.asarray(vec, dtype=np.float32))
                self._sparse.append(dict(weights))
                handle.write(json.dumps({"key": key, "sparse": weights}, sort_keys=True) + "\n")


def encode_with_cache(
    encoder: Encoder, texts: Sequence[str], cache: EmbeddingCache | None, batch_size: int = 64
) -> tuple[np.ndarray, list[SparseVec]]:
    """Encode texts, reading/writing the cache; duplicate texts are encoded once."""
    keys = [text_key(t) for t in texts]
    todo: dict[str, str] = {}
    for key, text in zip(keys, texts):
        if (cache is None or key not in cache) and key not in todo:
            todo[key] = text
    fresh: dict[str, tuple[np.ndarray, SparseVec]] = {}
    pending = list(todo.items())
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        dense, sparse = encoder.encode([text for _, text in batch])
        if cache is not None:
            cache.add([key for key, _ in batch], dense, sparse)
        for (key, _), vec, weights in zip(batch, dense, sparse):
            fresh[key] = (vec, weights)
    rows = [fresh[key] if key in fresh else cache.get(key) for key in keys]  # type: ignore[union-attr]
    dense_all = np.vstack([row[0] for row in rows]).astype(np.float32) if rows else np.zeros((0, 0), np.float32)
    return dense_all, [row[1] for row in rows]


def _ranked(ids: Sequence[str], scores: Iterable[float], pool_size: int, positive_only: bool) -> list[tuple[str, float]]:
    pairs = [(cid, float(s)) for cid, s in zip(ids, scores) if not (positive_only and not s > 0)]
    pairs.sort(key=lambda item: (-item[1], item[0]))
    return pairs[:pool_size]


class RetrievalIndex:
    """BM25 + dense + sparse signals over one chunk store. Same index for S1, S2 and every T-condition."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        encoder: Encoder | None,
        *,
        cache: EmbeddingCache | None = None,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ):
        if encoder is None:
            raise RetrievalError("No encoder given: dense and sparse signals cannot be built")
        if not chunks:
            raise RetrievalError("No chunks given")
        self.chunks = list(chunks)
        self.encoder = encoder
        self.by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.ids = [chunk.chunk_id for chunk in self.chunks]
        texts = [embedding_text(chunk) for chunk in self.chunks]
        self.bm25 = BM25Okapi([tokenize(text) for text in texts], k1=bm25_k1, b=bm25_b)
        self.dense, self.sparse = encode_with_cache(encoder, texts, cache)

    def rank_lexical(self, query: str, pool_size: int) -> list[tuple[str, float]]:
        """BM25 ranking; chunks with no query-term match (score 0) are not ranked."""
        return _ranked(self.ids, self.bm25.get_scores(tokenize(query)), pool_size, positive_only=True)

    def rank_dense(self, query_vec: np.ndarray, pool_size: int) -> list[tuple[str, float]]:
        return _ranked(self.ids, self.dense @ np.asarray(query_vec, dtype=np.float32), pool_size, positive_only=False)

    def rank_sparse(self, query_weights: SparseVec, pool_size: int) -> list[tuple[str, float]]:
        """bge-m3 lexical-match score = sum of q_w * d_w over shared tokens; zero-overlap chunks not ranked."""
        scores = [math.fsum(w * doc.get(t, 0.0) for t, w in sorted(query_weights.items())) for doc in self.sparse]
        return _ranked(self.ids, scores, pool_size, positive_only=True)
