"""Evidence record for committed run outputs.

Run files under `outputs/` carry only the evidence ids and the sha256 of the exact evidence text
sent to the model; the text itself stays in the git-ignored local stores. The scorer and the
review sheet re-read the text from the local chunk store (S1/S2 chunks, `text` field) and the
built KG triples (S3 facts, `Fact.line`) and check the sha256 — a mismatch is an error.

Evidence text sent = the item texts joined with `EVIDENCE_SEPARATOR`, in evidence order.
Runners must send exactly `evidence_text(items)` so the hash can be reproduced.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.kg.query import Fact

EVIDENCE_SEPARATOR = "\n\n"


class EvidenceError(ValueError):
    """Evidence ids cannot be resolved, or the re-read text does not match the stored sha256."""


def _item_id_text(item: Any) -> tuple[str, str]:
    if isinstance(item, Mapping):
        item_id = item.get("id") or item.get("chunk_id") or item.get("fact_id")
        text = item.get("text", item.get("line"))
    else:
        item_id = getattr(item, "chunk_id", None) or getattr(item, "fact_id", None) or getattr(item, "id", None)
        text = getattr(item, "text", None)
        if text is None:
            text = getattr(item, "line", None)
    if not item_id or text is None:
        raise EvidenceError(f"evidence item needs an id and a text: {item!r}")
    return str(item_id), str(text)


def evidence_sha256(texts: Sequence[str]) -> str:
    """sha256 of the exact evidence text (`texts` joined with EVIDENCE_SEPARATOR)."""
    return hashlib.sha256(EVIDENCE_SEPARATOR.join(texts).encode("utf-8")).hexdigest()


def evidence_text(items: Iterable[Any]) -> str:
    """The evidence text sent to the model (items: {id, text} mappings, chunks or KG facts)."""
    return EVIDENCE_SEPARATOR.join(_item_id_text(item)[1] for item in items)


def evidence_record(items: Iterable[Any]) -> dict[str, Any]:
    """`{"ids": [...], "sha256": ...}` for a committed run row (no evidence text)."""
    pairs = [_item_id_text(item) for item in items]
    return {"ids": [item_id for item_id, _ in pairs], "sha256": evidence_sha256([text for _, text in pairs])}


def load_chunk_texts(path: str | Path) -> dict[str, str]:
    """chunk_id → text from a local chunk store JSONL (git-ignored)."""
    texts: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            chunk_id = str(row.get("chunk_id") or "")
            if not chunk_id or "text" not in row:
                raise EvidenceError(f"{path}:{line_no}: chunk row needs chunk_id and text")
            if chunk_id in texts:
                raise EvidenceError(f"{path}:{line_no}: duplicate chunk_id {chunk_id}")
            texts[chunk_id] = str(row["text"])
    return texts


def load_fact_lines(
    path: str | Path, *, undated_suffix: bool = True, attribute_display: str = "raw"
) -> dict[str, str]:
    """fact_id → evidence line from the built KG triples JSONL (`Fact.line`)."""
    lines: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                fact = Fact(**json.loads(line))
                lines[fact.fact_id] = fact.evidence_line(
                    undated_suffix=undated_suffix, attribute_display=attribute_display)
    return lines


def resolve_evidence(
    ids: Sequence[str],
    chunk_store: Mapping[str, str] | None,
    kg: Mapping[str, str] | None,
    sha256: str,
) -> list[str]:
    """Re-read the evidence texts for `ids` (chunk store first, then KG facts) and check them
    against the stored sha256. Unknown or ambiguous id, or hash mismatch → EvidenceError."""
    chunks = chunk_store or {}
    facts = kg or {}
    texts: list[str] = []
    for item_id in ids:
        in_chunks, in_facts = item_id in chunks, item_id in facts
        if in_chunks and in_facts:
            raise EvidenceError(f"evidence id {item_id!r} is both a chunk and a KG fact")
        if not (in_chunks or in_facts):
            raise EvidenceError(f"evidence id {item_id!r} is not in the local chunk store or KG")
        texts.append(chunks[item_id] if in_chunks else facts[item_id])
    actual = evidence_sha256(texts)
    if actual != sha256:
        raise EvidenceError(f"evidence sha256 mismatch for ids {list(ids)[:5]}: stored {sha256}, re-read {actual}")
    return texts


class EvidenceStores:
    """The local stores evidence ids are resolved against (chunk texts, KG fact lines)."""

    def __init__(self, chunks: Mapping[str, str] | None = None, facts: Mapping[str, str] | None = None):
        self.chunks = dict(chunks or {})
        self.facts = dict(facts or {})

    @classmethod
    def from_files(
        cls, chunk_store: str | Path | None, kg_triples: str | Path | None,
        *, kg_settings: Mapping[str, Any] | None = None,
    ) -> "EvidenceStores":
        """Load whichever local files exist (a missing store only fails when an id needs it)."""
        chunks = load_chunk_texts(chunk_store) if chunk_store and Path(chunk_store).is_file() else None
        settings = kg_settings or {}
        facts = (load_fact_lines(
            kg_triples,
            undated_suffix=bool(settings.get("evidence_undated_suffix", True)),
            attribute_display=str(settings.get("evidence_attribute_display", "raw")),
        ) if kg_triples and Path(kg_triples).is_file() else None)
        return cls(chunks, facts)

    def resolve(self, ids: Sequence[str], sha256: str) -> list[str]:
        return resolve_evidence(ids, self.chunks, self.facts, sha256)
