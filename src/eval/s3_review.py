"""Shared S3/KG review-field preparation.

The fields here are deliberately provisional: mapped fact IDs are a candidate
requirement list, while human review remains authoritative for final coverage.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Mapping, Sequence


def load_fact_details(path: str | Path) -> dict[str, str]:
    details: dict[str, str] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            fact_id = str(row.get("fact_id") or "").strip()
            if not fact_id:
                continue
            text = f"{row.get('entity', '')} · {row.get('attribute', '')} · {row.get('value', '')}"
            unit = str(row.get("unit") or "").strip()
            valid = str(row.get("valid_from") or "").strip()
            if unit:
                text += f" {unit}"
            if valid:
                text += f" · valid from {valid}"
            details[fact_id] = text
    return details


def mapped_fact_ids(question: Mapping[str, object]) -> list[str]:
    value = question.get("mapped_fact_ids")
    if not value:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = [part.strip() for part in value.split(",") if part.strip()]
    else:
        parsed = value
    return [str(item).strip() for item in parsed if str(item).strip()]


def fact_id_coverage(mapped_ids: Sequence[object], sent_ids: Sequence[object]) -> str:
    """Classify ID-level coverage of a question's mapped facts by one run.

    ``yes`` means every mapped fact ID was sent, ``partial`` means at least one
    but not all mapped IDs were sent, and ``no`` means none were sent.  This is
    deliberately a retrieval-coverage proxy; it does not replace human review
    of whether the answer is actually supported by the evidence.
    """
    mapped = {str(item).strip() for item in mapped_ids if str(item).strip()}
    sent = {str(item).strip() for item in sent_ids if str(item).strip()}
    if not mapped:
        return "yes"
    overlap = mapped & sent
    if overlap == mapped:
        return "yes"
    if overlap:
        return "partial"
    return "no"


def review_fact_fields(
    question: Mapping[str, object],
    evidence_ids: Sequence[object],
    support: str,
    fact_details: Mapping[str, str],
) -> dict[str, str]:
    """Return candidate missing IDs/details and provisional coverage.

    Coverage is blank for scorer MANUAL rows, and otherwise follows the existing
    deterministic support result. It is not a replacement for human adjudication.
    """
    sent = {str(item).strip() for item in evidence_ids}
    missing = [fact_id for fact_id in mapped_fact_ids(question) if fact_id not in sent]
    support_upper = str(support or "").upper()
    covered = "yes" if support_upper == "SUPPORTED" else "no" if support_upper == "UNSUPPORTED" else ""
    return {
        "missing_fact_ids": ", ".join(missing),
        "missing_fact_details": "\n".join(
            f"{fact_id}: {fact_details.get(fact_id, 'fact not found in fact bank')}" for fact_id in missing
        ),
        "fact_covered": covered,
    }
