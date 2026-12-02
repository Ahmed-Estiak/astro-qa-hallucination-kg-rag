from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.corpus.build import (  # noqa: E402
    build_documents,
    build_report,
    chunk_document,
    chunker_manifest,
    load_csv,
    pdf_source_dir_from_env,
    write_doc_manifest,
    write_local_stores,
)
from src.corpus.snapshot import load_reliability_table  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the deterministic local corpus.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Build a deterministic 30-document mixed sample locally.")
    mode.add_argument("--full", action="store_true", help="Build the complete local corpus and safe outputs.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--env", default=".env")
    parser.add_argument("--variants", help="Comma-separated configured chunk variants, e.g. C140,C200,C300")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    paths = config["paths"]
    settings = config["corpus"]
    raw_root = Path(paths["corpus_raw"])
    source_rows = load_csv(paths["source_urls"])
    manifest_rows = load_csv(paths["corpus_manifest_web"])
    reliability = load_reliability_table(paths["source_reliability_domains"])
    pdf_dir = pdf_source_dir_from_env(args.env)
    dry_limit = int(settings["dry_run_documents"]) if args.dry_run else None
    documents, stats, needs_user = build_documents(
        raw_root=raw_root,
        manifest_rows=manifest_rows,
        source_rows=source_rows,
        reliability_table=reliability,
        pdf_source_dir=pdf_dir,
        scanned_threshold=int(settings["scanned_chars_per_page"]),
        dry_run_limit=dry_limit,
    )
    requested_variants = [item.strip() for item in (args.variants or "").split(",") if item.strip()]
    configured_variants = settings.get("variants", {})
    unknown = [item for item in requested_variants if item not in configured_variants]
    if unknown:
        raise ValueError(f"Unknown corpus variant(s): {', '.join(unknown)}")
    variant_chunks: dict[str, list[dict[str, object]]] = {}
    manifest: dict[str, object] = {}
    if requested_variants:
        for variant in requested_variants:
            variant_settings = configured_variants[variant]
            records: list[dict[str, object]] = []
            for doc in documents:
                if doc.extraction_status == "ok":
                    records.extend(chunk_document(doc, settings, variant_settings, variant_id=variant))
            variant_chunks[variant] = records
            manifest[f"chunks_{variant}.jsonl"] = {**chunker_manifest(settings, variant_settings), "variant": variant, "n_chunks": len(records)}
        main_variant = settings.get("default_variant") if settings.get("chunker") == "sliding" else "C300"
        chunks = variant_chunks.get(main_variant, next(iter(variant_chunks.values())))
    else:
        # `chunker: sliding` uses `default_variant` (C100); `chunker: blocks` keeps the
        # compatibility alias (`chunk_words`/`chunk_overlap_words`, C300).
        if settings.get("chunker") == "sliding":
            variant_id = str(settings["default_variant"])
            variant_settings = configured_variants[variant_id]
        else:
            variant_id = "C300"
            variant_settings = {"chunk_words": settings["chunk_words"], "chunk_overlap_words": settings["chunk_overlap_words"]}
        chunks = []
        for doc in documents:
            if doc.extraction_status == "ok":
                chunks.extend(chunk_document(doc, settings, variant_settings, variant_id=variant_id))
        manifest["chunks.jsonl"] = {**chunker_manifest(settings, variant_settings), "variant": variant_id, "n_chunks": len(chunks)}
    output_root = Path(paths["corpus"])
    if args.dry_run:
        output_root = output_root / "dry_run"
    write_local_stores(documents, chunks, output_root, variant_chunks=variant_chunks or None, chunk_manifest=manifest)
    counts = Counter(chunk["doc_id"] for chunk in chunks)
    if args.dry_run:
        (output_root / "summary.json").write_text(
            json.dumps(
                {
                    "documents": len(documents),
                    "chunks": len(chunks),
                    "variants": {variant: len(records) for variant, records in sorted(variant_chunks.items())},
                    "kinds": dict(sorted(Counter(doc.source_kind for doc in documents).items())),
                    "scanned_suspects": [doc.doc_id for doc in documents if doc.scanned_suspect],
                    "needs_user_count": len(needs_user),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        variant_text = ", ".join(f"{key}={len(value)}" for key, value in sorted(variant_chunks.items()))
        detail = variant_text or f"{manifest['chunks.jsonl']['variant']}={len(chunks)}"
        print(f"Dry run complete: {len(documents)} documents, {detail} chunks (local-only).")
        return 0
    write_doc_manifest(documents, counts, paths["corpus_manifest_docs"])
    Path(paths["corpus_build_report"]).write_text(
        build_report(documents, chunks, stats, needs_user), encoding="utf-8", newline="\n"
    )
    print(f"Full corpus complete: {len(documents)} documents, {len(chunks)} chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
