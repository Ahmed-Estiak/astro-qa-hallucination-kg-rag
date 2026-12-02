from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import unquote, urlsplit

from .snapshot import MANIFEST_FIELDS


SOURCE_EXTRA_FIELDS = ("fact_ids", "include")
TRANSIENT_STATUSES = {"timeout", "http_error_0", "http_error_522"}


def url_key(url: str) -> str:
    """Match the final-union URL identity rule without changing stored URLs."""
    value = str(url or "").strip().rstrip(".:,;")
    while value.endswith(")") and value.count(")") > value.count("("):
        value = value[:-1].rstrip(".:,;")
    parts = urlsplit(value)
    host = parts.netloc.casefold()
    if host.startswith("www."):
        host = host[4:]
    path = unquote(parts.path).rstrip("/")
    return host + path + (f"?{parts.query}" if parts.query else "")


def _domain(url: str) -> str:
    return urlsplit(url).netloc.casefold().split(":", 1)[0].removeprefix("www.")


def _canonical(url: str) -> str:
    parts = urlsplit(url)
    host = parts.netloc.casefold().removeprefix("www.")
    return host + parts.path.rstrip("/") + (f"?{parts.query}" if parts.query else "")


def _next_url_id(rows: Sequence[Mapping[str, str]]) -> int:
    values = []
    for row in rows:
        match = re.fullmatch(r"U(\d+)", str(row.get("url_id", "")))
        if match:
            values.append(int(match.group(1)))
    return max(values, default=0) + 1


def update_source_rows(
    existing: Sequence[Mapping[str, str]],
    union: Sequence[Mapping[str, str]],
    overrides: Sequence[Mapping[str, str]],
) -> tuple[list[dict[str, str]], list[str], list[str]]:
    """Apply the final union while preserving every existing id and row value."""
    rows = [dict(row) for row in existing]
    by_key = {url_key(row.get("url", "")): row for row in rows}
    excluded = {
        url_key(row.get("url", ""))
        for row in overrides
        if row.get("action", "").strip().casefold() == "exclude"
    }
    union_by_key = {url_key(row.get("url", "")): row for row in union}
    reliability_by_domain: dict[str, str] = {}
    for row in rows:
        tier = row.get("reliability", "").strip()
        if tier in {"High", "Low"}:
            reliability_by_domain.setdefault(_domain(row.get("url", "")), tier)

    next_id = _next_url_id(rows)
    added_ids: list[str] = []
    needs_user: list[str] = []
    for item in union:
        key = url_key(item.get("url", ""))
        existing_row = by_key.get(key)
        if existing_row is not None:
            # These are new to the corpus even when an earlier source-registry pass
            # already assigned their stable ids.  Preserve every old field and add
            # only the new metadata.
            if item.get("new_to_corpus", "") == "1" and not existing_row.get("fact_ids"):
                existing_row["fact_ids"] = item.get("fact_ids", "")
            continue
        url = item.get("url", "").strip()
        domain = _domain(url)
        tier = reliability_by_domain.get(domain, "")
        url_id = f"U{next_id:04d}"
        next_id += 1
        row = {
            "url_id": url_id,
            "canonical": _canonical(url),
            "url": url,
            "n_variants": "1",
            "variants": "",
            "domain": domain,
            "is_pdf_link": "yes" if item.get("is_pdf", "") == "1" else "no",
            "reliability": tier,
            "n_questions": "0",
            "qids": "",
            "corpus_A_skip_pdf_links": "skip" if item.get("is_pdf", "") == "1" else "keep",
            "corpus_B_include_pdf_links": "keep",
            "fact_ids": item.get("fact_ids", ""),
            "include": "no" if key in excluded else "yes",
        }
        rows.append(row)
        by_key[key] = row
        added_ids.append(url_id)
        if not tier:
            needs_user.append(f"{url_id}: reliability missing for new domain {domain}")

    for row in rows:
        key = url_key(row.get("url", ""))
        row["include"] = "no" if key in excluded else "yes"
        row.setdefault("fact_ids", "")

    missing_union = sorted(key for key in union_by_key if key not in by_key)
    if missing_union:
        raise ValueError(f"Union URLs missing after update: {missing_union}")
    rows.sort(key=lambda row: int(row["url_id"].removeprefix("U")))
    return rows, needs_user, added_ids


def source_fieldnames(existing_fieldnames: Sequence[str]) -> list[str]:
    return [*existing_fieldnames, *(field for field in SOURCE_EXTRA_FIELDS if field not in existing_fieldnames)]


def write_csv_rows(path: str | Path, rows: Sequence[Mapping[str, str]], fieldnames: Sequence[str]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fieldnames} for row in rows)


def union_new_non_pdf_sources(
    source_rows: Sequence[Mapping[str, str]], union_rows: Sequence[Mapping[str, str]]
) -> list[dict[str, str]]:
    by_key = {url_key(row.get("url", "")): row for row in source_rows}
    selected = []
    for item in union_rows:
        if item.get("new_to_corpus") != "1" or item.get("is_pdf") == "1":
            continue
        source = by_key[url_key(item.get("url", ""))]
        if source.get("include", "yes").casefold() != "no":
            selected.append(dict(source))
    return selected


def transient_retry_sources(
    source_rows: Sequence[Mapping[str, str]], manifest_rows: Sequence[Mapping[str, str]]
) -> list[dict[str, str]]:
    by_id = {row["url_id"]: row for row in source_rows}
    return [
        dict(by_id[row["url_id"]])
        for row in manifest_rows
        if row.get("status") in TRANSIENT_STATUSES
        and "retried 2026-10-26" not in row.get("fetch_note", "")
        and row.get("url_id") in by_id
        and by_id[row["url_id"]].get("include", "yes").casefold() != "no"
    ]


def merge_manifest(
    existing: Sequence[Mapping[str, str]], updates: Sequence[Mapping[str, str]]
) -> list[dict[str, str]]:
    rows = {row["url_id"]: {field: row.get(field, "") for field in MANIFEST_FIELDS} for row in existing}
    for row in updates:
        rows[row["url_id"]] = {field: row.get(field, "") for field in MANIFEST_FIELDS}
    return [rows[key] for key in sorted(rows, key=lambda value: int(value.removeprefix("U")))]


def manual_save_manifest_updates(
    manual_dir: str | Path,
    source_rows: Sequence[Mapping[str, str]],
    manifest_rows: Sequence[Mapping[str, str]],
) -> tuple[list[dict[str, str]], list[str], list[str]]:
    directory = Path(manual_dir)
    if not directory.exists():
        return [], [], []
    source_by_id = {row["url_id"]: row for row in source_rows}
    manifest_by_id = {row["url_id"]: dict(row) for row in manifest_rows}
    updates: list[dict[str, str]] = []
    found: list[str] = []
    issues: list[str] = []
    for path in sorted(directory.glob("U*.pdf"), key=lambda item: item.name.casefold()):
        url_id = path.stem
        source = source_by_id.get(url_id)
        if source is None:
            issues.append(f"{path.name}: no source row; manual save not ingested")
            continue
        if source.get("include", "yes").casefold() == "no":
            issues.append(f"{path.name}: source is excluded; manual save not ingested")
            continue
        row = {field: "" for field in MANIFEST_FIELDS}
        row.update(manifest_by_id.get(url_id, {}))
        mtime = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        body = path.read_bytes()
        row.update(
            {
                "url_id": url_id,
                "url": source.get("url", ""),
                "final_url": source.get("url", ""),
                "domain": source.get("domain", ""),
                "reliability": source.get("reliability", ""),
                "http_status": "",
                "status": "manual_web_save",
                "content_type": "application/pdf",
                "retrieved_at": mtime.isoformat(timespec="seconds"),
                "sha256": hashlib.sha256(body).hexdigest(),
                "bytes": str(len(body)),
                "wiki_revid": "",
                "fetch_note": f"manual save {mtime.date().isoformat()}",
            }
        )
        updates.append(row)
        found.append(url_id)
    return updates, found, issues


def refresh_doc_manifest_from_local_store(
    *,
    docs_path: str | Path,
    chunks_path: str | Path,
    manifest_path: str | Path,
    scanned_chars_per_page: int,
) -> list[dict[str, str]]:
    """Refresh aggregate manifest fields from a completed local corpus store."""
    docs: dict[str, dict[str, object]] = {}
    with Path(docs_path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                docs[str(record["doc_id"])] = record

    chunk_counts: dict[str, int] = {}
    with Path(chunks_path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                doc_id = str(json.loads(line)["doc_id"])
                chunk_counts[doc_id] = chunk_counts.get(doc_id, 0) + 1

    with Path(manifest_path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]

    manifest_ids = {row["doc_id"] for row in rows}
    if set(docs) != manifest_ids:
        raise ValueError(
            "Document ids differ between local store and manifest: "
            f"missing_manifest={sorted(set(docs) - manifest_ids)}, "
            f"missing_store={sorted(manifest_ids - set(docs))}"
        )

    refreshed: list[dict[str, str]] = []
    for row in rows:
        record = docs[row["doc_id"]]
        pages = list(record.get("pages", []))
        text = "\n\n".join(str(block.get("text", "")) for block in pages if block.get("text"))
        page_numbers = [int(block["page"]) for block in pages if block.get("page") is not None]
        n_pages = max(page_numbers, default=1)
        status = "ok" if text.strip() else row.get("extraction_status", "failed")
        source_kind = str(record.get("source_kind", row.get("source_kind", "")))
        is_pdf = source_kind.startswith("pdf") or source_kind == "manual_web_save"
        scanned = bool(is_pdf and text and len(text) < scanned_chars_per_page * n_pages)
        row.update(
            {
                "source_kind": source_kind,
                "source_id": str(record.get("source_id", row.get("source_id", ""))),
                "n_pages": str(n_pages),
                "n_chars": str(len(text)),
                "n_words": str(len(text.split())),
                "n_chunks": str(chunk_counts.get(row["doc_id"], 0)),
                "scanned_suspect": "yes" if scanned else "no",
                "pub_date": str(record.get("pub_date", row.get("pub_date", ""))),
                "modified_date": str(record.get("modified_date", row.get("modified_date", ""))),
                "effective_date": str(record.get("effective_date", row.get("effective_date", ""))),
                "effective_from": str(record.get("effective_from", row.get("effective_from", ""))),
                "date_method": str(record.get("date_method", row.get("date_method", ""))),
                "reliability": str(record.get("reliability", row.get("reliability", ""))),
                "extraction_status": status,
                "extraction_note": "" if status == "ok" else row.get("extraction_note", ""),
            }
        )
        refreshed.append(row)

    with Path(manifest_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(refreshed)
    return refreshed
