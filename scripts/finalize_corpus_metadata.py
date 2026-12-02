"""Resume aggregate metadata after a completed local corpus-store build."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.corpus.finalize import refresh_doc_manifest_from_local_store


def main() -> int:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    paths = config["paths"]
    rows = refresh_doc_manifest_from_local_store(
        docs_path=ROOT / paths["corpus"] / "docs.jsonl",
        chunks_path=ROOT / paths["corpus"] / "chunks.jsonl",
        manifest_path=ROOT / paths["corpus_manifest_docs"],
        scanned_chars_per_page=int(config["corpus"]["scanned_chars_per_page"]),
    )
    print(f"Refreshed {len(rows)} document-manifest rows from the local corpus store.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
