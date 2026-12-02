from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from src.aliases import AliasFormatError, format_aliases, parse_aliases, unknown_alias_items

SCHEMA_VERSION = 1
BASE_FIELDS = (
    "qid",
    "question",
    "reasoning_types",
    "temporal",
    "subdomain",
    "gold",
    "gold_type",
    "aliases",
    "match_rule_code",
    "validity",
    "sources",
    "mapped_fact_ids",
    "mapped_fact_count",
    "fact_cluster",
)
OUTPUT_FIELDS = BASE_FIELDS + ("split",)
SPLITS = ("dev-tune", "dev-check", "test")  # dev-tune = tuning; dev-check + test = held-out set (no tuning)

_QID_RE = re.compile(r"^Q([1-9][0-9]*)$", re.IGNORECASE)
_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$", re.IGNORECASE)
_TRUE_VALUES = {"1", "true", "yes", "y"}
_FALSE_VALUES = {"0", "false", "no", "n"}


class BenchmarkValidationError(ValueError):
    """Raised when benchmark rows do not satisfy the frozen-input contract."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("Benchmark validation failed:\n- " + "\n- ".join(self.errors))


def parse_multi(value: object) -> list[str]:
    """Parse a CSV multi-value field from JSON, pipe, semicolon, or one value."""
    if isinstance(value, list):
        items = value
    else:
        text = str(value or "").strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                items = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON list: {exc.msg}") from exc
            if not isinstance(items, list):
                raise ValueError("JSON multi-value field must be a list")
        elif "|" in text:
            items = text.split("|")
        elif ";" in text:
            items = text.split(";")
        else:
            items = [text]

    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        clean = str(item).strip()
        if clean and clean not in seen:
            normalized.append(clean)
            seen.add(clean)
    return normalized


def parse_boolean(value: object) -> bool:
    text = str(value or "").strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    raise ValueError("expected Yes/No or True/False")


def load_benchmark_csv(path: str | Path) -> list[dict[str, str]]:
    source = Path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise BenchmarkValidationError([f"{source}: missing CSV header"])
        missing = [field for field in BASE_FIELDS if field not in reader.fieldnames]
        if missing:
            raise BenchmarkValidationError(
                [f"{source}: missing required columns: {', '.join(missing)}"]
            )
        return [dict(row) for row in reader]


def validate_rows(
    rows: Sequence[Mapping[str, object]], *, require_split: bool = False
) -> None:
    errors: list[str] = []
    seen_qids: set[str] = set()
    seen_questions: dict[str, str] = {}

    if not rows:
        errors.append("benchmark has no rows")

    for index, row in enumerate(rows, start=2):
        label = f"row {index}"
        missing_columns = [field for field in BASE_FIELDS if field not in row]
        if missing_columns:
            errors.append(f"{label}: missing columns: {', '.join(missing_columns)}")
            continue

        qid = str(row.get("qid", "")).strip().upper()
        match = _QID_RE.fullmatch(qid)
        if not match:
            errors.append(f"{label}: invalid qid {qid!r}; expected Q<number>")
        elif qid in seen_qids:
            errors.append(f"{label}: duplicate qid {qid}")
        else:
            seen_qids.add(qid)

        for field in (
            "question",
            "subdomain",
            "gold",
            "gold_type",
            "match_rule_code",
            "validity",
            "fact_cluster",
        ):
            if not str(row.get(field, "")).strip():
                errors.append(f"{label} {qid}: {field} is empty")

        gold_type = str(row.get("gold_type", "")).strip()
        if gold_type and not _TOKEN_RE.fullmatch(gold_type):
            errors.append(
                f"{label} {qid}: gold_type must be a simple token using letters, digits, '_' or '-'"
            )

        try:
            reasoning_types = parse_multi(row.get("reasoning_types", ""))
            if not reasoning_types:
                errors.append(f"{label} {qid}: reasoning_types is empty")
        except ValueError as exc:
            errors.append(f"{label} {qid}: reasoning_types {exc}")

        try:
            sources = parse_multi(row.get("sources", ""))
            if not sources:
                errors.append(f"{label} {qid}: sources is empty")
        except ValueError as exc:
            errors.append(f"{label} {qid}: sources {exc}")

        try:
            fact_ids = parse_multi(row.get("mapped_fact_ids", ""))
            if not fact_ids:
                errors.append(f"{label} {qid}: mapped_fact_ids is empty")
            invalid_ids = [value for value in fact_ids if not re.fullmatch(r"[A-Z][A-Za-z0-9_-]*", value)]
            if invalid_ids:
                errors.append(f"{label} {qid}: invalid mapped fact id(s): {', '.join(invalid_ids)}")
        except ValueError as exc:
            fact_ids = []
            errors.append(f"{label} {qid}: mapped_fact_ids {exc}")

        count_text = str(row.get("mapped_fact_count", "")).strip()
        try:
            mapped_count = int(count_text)
            if mapped_count != len(fact_ids):
                errors.append(
                    f"{label} {qid}: mapped_fact_count {mapped_count} != {len(fact_ids)} ids"
                )
        except ValueError:
            errors.append(f"{label} {qid}: mapped_fact_count must be an integer")

        try:  # one alias format, checked against gold_type (src/aliases.py)
            aliases = parse_aliases(row.get("aliases", ""), gold_type)
            unknown = unknown_alias_items(aliases, row.get("gold", ""))
            if unknown:
                errors.append(f"{label} {qid}: aliases name items not in the gold: {', '.join(unknown)}")
        except AliasFormatError as exc:
            errors.append(f"{label} {qid}: {exc}")

        try:
            parse_boolean(row.get("temporal", ""))
        except ValueError as exc:
            errors.append(f"{label} {qid}: temporal {exc}")

        normalized_question = " ".join(str(row.get("question", "")).lower().split())
        if normalized_question:
            previous = seen_questions.get(normalized_question)
            if previous:
                errors.append(f"{label} {qid}: exact normalized duplicate of {previous}")
            else:
                seen_questions[normalized_question] = qid

        split = str(row.get("split", "")).strip()
        if require_split and split not in SPLITS:
            errors.append(f"{label} {qid}: split must be one of {', '.join(SPLITS)}")
        elif split and split not in SPLITS:
            errors.append(f"{label} {qid}: unknown split {split!r}")

    if errors:
        raise BenchmarkValidationError(errors)


def canonicalize_rows(
    rows: Sequence[Mapping[str, object]], *, require_split: bool = False
) -> list[dict[str, str]]:
    validate_rows(rows, require_split=require_split)
    canonical: list[dict[str, str]] = []
    for row in rows:
        normalized = {field: str(row.get(field, "")).strip() for field in OUTPUT_FIELDS}
        normalized["qid"] = normalized["qid"].upper()
        normalized["temporal"] = "true" if parse_boolean(row["temporal"]) else "false"
        for field in ("reasoning_types", "sources", "mapped_fact_ids"):
            normalized[field] = json.dumps(
                parse_multi(row.get(field, "")), ensure_ascii=False, separators=(",", ":")
            )
        normalized["aliases"] = format_aliases(parse_aliases(row.get("aliases", ""), row.get("gold_type", "")))
        canonical.append(normalized)
    return sorted(canonical, key=lambda row: int(_QID_RE.fullmatch(row["qid"]).group(1)))


def _split_fractions(dev_frac: float, dev_check_frac_of_dev: float) -> dict[str, float]:
    if not 0 < dev_frac < 1:
        raise ValueError("dev_frac must be between 0 and 1")
    if not 0 < dev_check_frac_of_dev < 1:
        raise ValueError("dev_check_frac_of_dev must be between 0 and 1")
    return {
        "dev-tune": dev_frac * (1 - dev_check_frac_of_dev),
        "dev-check": dev_frac * dev_check_frac_of_dev,
        "test": 1 - dev_frac,
    }


def _group_rows(rows: Sequence[Mapping[str, str]]) -> dict[str, list[Mapping[str, str]]]:
    groups: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["fact_cluster"]].append(row)
    return dict(groups)


def _reasoning_counts(rows: Iterable[Mapping[str, str]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts.update(parse_multi(row["reasoning_types"]))
    return counts


def _assignment_score(
    assignments: Mapping[str, str],
    groups: Mapping[str, Sequence[Mapping[str, str]]],
    fractions: Mapping[str, float],
    total_rows: int,
    total_labels: Mapping[str, int],
) -> float:
    split_sizes: Counter[str] = Counter()
    split_labels: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    for cluster, split in assignments.items():
        group = groups[cluster]
        split_sizes[split] += len(group)
        split_labels[split].update(_reasoning_counts(group))

    score = 0.0
    for split in SPLITS:
        size_target = total_rows * fractions[split]
        score += 2.0 * ((split_sizes[split] - size_target) / max(size_target, 1.0)) ** 2
        for reasoning_type, total in total_labels.items():
            target = total * fractions[split]
            score += ((split_labels[split][reasoning_type] - target) / max(target, 1.0)) ** 2
    return score


def assign_grouped_stratified_splits(
    rows: Sequence[Mapping[str, object]],
    *,
    dev_frac: float,
    dev_check_frac_of_dev: float,
    seed: int,
) -> list[dict[str, str]]:
    """Assign whole fact clusters while approximately preserving multi-label balance."""
    canonical = canonicalize_rows(rows)
    groups = _group_rows(canonical)
    if len(groups) < len(SPLITS):
        raise ValueError(f"At least {len(SPLITS)} fact clusters are required for three splits")

    fractions = _split_fractions(dev_frac, dev_check_frac_of_dev)
    total_labels = _reasoning_counts(canonical)
    label_frequency = {label: count for label, count in total_labels.items()}
    rng = random.Random(seed)
    tie_break = {cluster: rng.random() for cluster in groups}

    def priority(cluster: str) -> tuple[float, int, float]:
        labels = _reasoning_counts(groups[cluster])
        rarity = sum(count / label_frequency[label] for label, count in labels.items())
        return (-rarity, -len(groups[cluster]), tie_break[cluster])

    ordered_clusters = sorted(groups, key=priority)
    assignments: dict[str, str] = {}
    for cluster in ordered_clusters:
        candidates: list[tuple[float, float, str]] = []
        for split in SPLITS:
            trial = dict(assignments)
            trial[cluster] = split
            score = _assignment_score(
                trial, groups, fractions, len(canonical), total_labels
            )
            candidates.append((score, tie_break[cluster], split))
        assignments[cluster] = min(candidates)[2]

    missing_splits = [split for split in SPLITS if split not in assignments.values()]
    for missing_split in missing_splits:
        donor_counts = Counter(assignments.values())
        candidates = []
        for cluster in ordered_clusters:
            if donor_counts[assignments[cluster]] <= 1:
                continue
            trial = dict(assignments)
            trial[cluster] = missing_split
            score = _assignment_score(
                trial, groups, fractions, len(canonical), total_labels
            )
            candidates.append((score, cluster))
        if not candidates:
            raise ValueError("Could not populate all three splits without breaking clusters")
        _, selected_cluster = min(candidates)
        assignments[selected_cluster] = missing_split

    # Greedy assignment can settle early; deterministic move refinement lowers
    # the same global size + multi-label objective without breaking clusters.
    current_score = _assignment_score(
        assignments, groups, fractions, len(canonical), total_labels
    )
    for _ in range(max(1, len(groups) * 2)):
        best_move: tuple[float, str, str] | None = None
        for cluster in ordered_clusters:
            old_split = assignments[cluster]
            for split in SPLITS:
                if split == old_split:
                    continue
                trial = dict(assignments)
                trial[cluster] = split
                if len(set(trial.values())) < len(SPLITS):
                    continue
                score = _assignment_score(
                    trial, groups, fractions, len(canonical), total_labels
                )
                if score + 1e-12 < current_score and (
                    best_move is None or score < best_move[0]
                ):
                    best_move = (score, cluster, split)
        if best_move is None:
            break
        current_score, cluster, split = best_move
        assignments[cluster] = split

    result = []
    for row in canonical:
        updated = dict(row)
        updated["split"] = assignments[row["fact_cluster"]]
        result.append(updated)
    validate_rows(result, require_split=True)
    assert_no_cluster_leakage(result)
    return result


def assert_no_cluster_leakage(rows: Sequence[Mapping[str, object]]) -> None:
    cluster_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        cluster_splits[str(row["fact_cluster"]).strip()].add(str(row.get("split", "")).strip())
    leaked = {cluster: sorted(splits) for cluster, splits in cluster_splits.items() if len(splits) > 1}
    if leaked:
        details = ", ".join(f"{cluster}={splits}" for cluster, splits in sorted(leaked.items()))
        raise BenchmarkValidationError([f"fact-cluster leakage across splits: {details}"])


def dev_test_cluster_overlap(rows: Sequence[Mapping[str, object]]) -> list[str]:
    """Fact clusters with questions in both dev (dev-tune/dev-check) and test (reported, not enforced)."""
    dev = {str(r["fact_cluster"]).strip() for r in rows if str(r.get("split", "")).strip() in ("dev-tune", "dev-check")}
    test = {str(r["fact_cluster"]).strip() for r in rows if str(r.get("split", "")).strip() == "test"}
    return sorted(dev & test)


def split_report(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Split summary. Since (question-level split) cluster overlap is listed in
    `cluster_leakage`, not raised; the grouped splitter still asserts no leakage itself."""
    canonical = canonicalize_rows(rows, require_split=True)
    missing_splits = [split for split in SPLITS if not any(row["split"] == split for row in canonical)]
    if missing_splits:
        raise BenchmarkValidationError(
            [f"required split has no rows: {', '.join(missing_splits)}"]
        )
    overall_labels = _reasoning_counts(canonical)
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "rows": len(canonical),
        "fact_clusters": len({row["fact_cluster"] for row in canonical}),
        "overall_reasoning_types": dict(sorted(overall_labels.items())),
        "splits": {},
        "cluster_leakage": dev_test_cluster_overlap(canonical),
    }
    split_section: dict[str, object] = {}
    for split in SPLITS:
        subset = [row for row in canonical if row["split"] == split]
        split_section[split] = {
            "rows": len(subset),
            "fraction": round(len(subset) / len(canonical), 6),
            "fact_clusters": len({row["fact_cluster"] for row in subset}),
            "reasoning_types": dict(sorted(_reasoning_counts(subset).items())),
        }
    report["splits"] = split_section
    return report


def load_frozen_split(path: str | Path) -> dict[str, str]:
    """Read the frozen split (`qid,fact_cluster,split`) as qid -> split (stage 1)."""
    source = Path(path)
    errors: list[str] = []
    frozen: dict[str, str] = {}
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"qid", "split"} <= set(reader.fieldnames):
            raise BenchmarkValidationError([f"{source}: frozen split needs columns qid, split"])
        for index, row in enumerate(reader, start=2):
            qid = str(row.get("qid", "")).strip().upper()
            split = str(row.get("split", "")).strip()
            if not _QID_RE.fullmatch(qid):
                errors.append(f"{source} row {index}: invalid qid {qid!r}")
            elif qid in frozen:
                errors.append(f"{source} row {index}: duplicate qid {qid}")
            if split not in SPLITS:
                errors.append(f"{source} row {index} {qid}: unknown split {split!r}")
            frozen[qid] = split
    if errors:
        raise BenchmarkValidationError(errors)
    return frozen


def load_dropped_qids(path: str | Path | None) -> set[str]:
    """qids listed as dropped after the split freeze (`qid[,reason]`); missing file = none."""
    if not path or not Path(path).exists():
        return set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return {str(row.get("qid", "")).strip().upper() for row in csv.DictReader(handle) if row.get("qid")}


def apply_frozen_split(
    rows: Sequence[Mapping[str, object]],
    frozen: Mapping[str, str],
    *,
    dropped: Iterable[str] = (),
) -> tuple[list[dict[str, str]], list[str]]:
    """Give every row its frozen split instead of re-splitting (stage 2 validator).

    Errors: a row whose own non-empty `split` differs from the frozen one; a row whose
    qid is not in the frozen file (a new question is a user decision); a frozen qid
    absent from the rows unless it is listed in `dropped`. Returns (rows with split,
    dropped frozen qids that are absent). Dropping never moves other questions."""
    dropped_set = {qid.strip().upper() for qid in dropped}
    errors: list[str] = []
    result: list[dict[str, str]] = []
    present: set[str] = set()
    for row in rows:
        qid = str(row.get("qid", "")).strip().upper()
        present.add(qid)
        if qid not in frozen:
            errors.append(f"{qid}: not in the frozen split (new question needs a user decision)")
            continue
        if qid in dropped_set:
            errors.append(f"{qid}: listed as dropped but still present")
        own = str(row.get("split", "") or "").strip()
        if own and own != frozen[qid]:
            errors.append(f"{qid}: split {own!r} differs from frozen {frozen[qid]!r}")
        updated = {key: str(value) if value is not None else "" for key, value in row.items()}
        updated["split"] = frozen[qid]
        result.append(updated)
    absent = sorted((qid for qid in frozen if qid not in present), key=lambda q: int(q[1:]))
    unlisted = [qid for qid in absent if qid not in dropped_set]
    if unlisted:
        errors.append(f"frozen qids missing from the rows and not listed as dropped: {', '.join(unlisted)}")
    if errors:
        raise BenchmarkValidationError(errors)
    return result, absent


def write_benchmark_csv(rows: Sequence[Mapping[str, object]], path: str | Path) -> None:
    canonical = canonicalize_rows(rows, require_split=True)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(canonical)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(data: Mapping[str, object], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_freeze_manifest(
    benchmark_path: str | Path,
    rows: Sequence[Mapping[str, object]],
    manifest_path: str | Path,
    *,
    approved_by: str,
) -> dict[str, object]:
    approver = approved_by.strip()
    if not approver:
        raise ValueError("approved_by is required; freeze needs explicit user approval")
    report = split_report(rows)
    manifest: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_file": Path(benchmark_path).as_posix(),
        "sha256": file_sha256(benchmark_path),
        "approved_by": approver,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": report["rows"],
        "fact_clusters": report["fact_clusters"],
        "split_rows": {
            split: report["splits"][split]["rows"]  # type: ignore[index]
            for split in SPLITS
        },
    }
    write_json(manifest, manifest_path)
    return manifest
