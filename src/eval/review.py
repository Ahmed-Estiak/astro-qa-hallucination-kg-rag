"""MANUAL review sheet and its import path (docs/analysis_plan.md "Scoring validity").

Unit = unique answer–evidence pair (same question, same normalized answer, same evidence),
grouped across repeats, systems/conditions and models, so each pair is reviewed once.
The sheet holds every pair whose outcome is MANUAL plus a seeded, stratified audit sample of
AUTO pairs (strata = auto outcome × gold_type; ceil(fraction · n) per stratum, at least 1).
Audit rows are blind: the auto labels are not shown. A filled human label overrides the auto
label for MANUAL and AUDIT pairs alike; agreement is measured on AUDIT pairs before it. CSV only (no xlsx in cloud sessions, AGENTS.md).
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence

from src.aliases import format_aliases
from src.analysis.outcomes import OUTCOME_MANUAL, outcome_category
from src.eval.score_runs import GoldSpec, ScoredRun

REVIEW_MANUAL = "MANUAL"
REVIEW_AUDIT = "AUDIT"
CORRECTNESS_CHOICES = ("CORRECT", "INCORRECT", "ABSTAIN")
SUPPORT_CHOICES = ("SUPPORTED", "UNSUPPORTED", "NOT_APPLICABLE")
SHEET_FIELDS = (
    "review_key",
    "review_type",
    "stratum",
    "qid",
    "question",
    "gold",
    "aliases",
    "gold_type",
    "match_rule_code",
    "answer",
    "evidence_ids",
    "evidence_text",
    "n_runs",
    "models",
    "arms",
    "auto_correctness",
    "auto_support",
    "auto_reasons",
    "label_correctness",
    "label_support",
    "reviewer_note",
)


def needs_review(run: ScoredRun) -> bool:
    """A run needs human review when its outcome is MANUAL (an abstention stays `abstain`
    whatever its support label, so its sufficiency check does not block the outcome)."""
    return run.outcome == OUTCOME_MANUAL


def group_pairs(scored: Sequence[ScoredRun]) -> dict[str, list[ScoredRun]]:
    """review_key → runs; checks that every run of a pair got the same auto labels."""
    groups: dict[str, list[ScoredRun]] = defaultdict(list)
    for run in scored:
        if run.review_key:
            groups[run.review_key].append(run)
    for key, runs in groups.items():
        labels = {(r.correctness, r.support) for r in runs}
        if len(labels) != 1:
            raise ValueError(f"pair {key} has inconsistent auto labels {sorted(labels)}")
    return dict(sorted(groups.items()))


def audit_sample(
    pairs: Mapping[str, list[ScoredRun]],
    benchmark: Mapping[str, GoldSpec],
    fraction: float,
    seed: int,
) -> dict[str, str]:
    """Seeded stratified sample of AUTO pairs → {review_key: stratum}."""
    if not 0 < fraction <= 1:
        raise ValueError("audit fraction must be in (0, 1]")
    strata: dict[str, list[str]] = defaultdict(list)
    for key, runs in pairs.items():
        first = runs[0]
        if needs_review(first):
            continue
        strata[f"{first.outcome}|{benchmark[first.qid].gold_type}"].append(key)
    rng = random.Random(seed)
    chosen: dict[str, str] = {}
    for stratum in sorted(strata):
        keys = sorted(strata[stratum])
        k = min(len(keys), max(1, math.ceil(fraction * len(keys))))
        for key in sorted(rng.sample(keys, k)):
            chosen[key] = stratum
    return chosen


def build_sheet_rows(
    scored: Sequence[ScoredRun],
    evidence_by_key: Mapping[str, list[str] | None],
    benchmark: Mapping[str, GoldSpec],
    *,
    fraction: float,
    seed: int,
) -> list[dict[str, object]]:
    """All MANUAL pairs + the AUTO audit sample, with empty label columns."""
    pairs = group_pairs(scored)
    audit = audit_sample(pairs, benchmark, fraction, seed)
    rows: list[dict[str, object]] = []
    for key, runs in pairs.items():
        first = runs[0]
        if needs_review(first):
            review_type, stratum = REVIEW_MANUAL, ""
        elif key in audit:
            review_type, stratum = REVIEW_AUDIT, audit[key]
        else:
            continue
        spec = benchmark[first.qid]
        evidence = evidence_by_key.get(key)
        blind = review_type == REVIEW_AUDIT
        rows.append(
            {
                "review_key": key,
                "review_type": review_type,
                "stratum": stratum,
                "qid": first.qid,
                "question": spec.question,
                "gold": spec.gold,
                "aliases": format_aliases(spec.aliases),
                "gold_type": spec.gold_type,
                "match_rule_code": spec.match_rule_code,
                "answer": first.answer,
                "evidence_ids": first.evidence_ids,
                "evidence_text": "" if evidence is None else "\n\n---\n\n".join(evidence),
                "n_runs": len(runs),
                "models": "|".join(sorted({r.model for r in runs})),
                "arms": "|".join(sorted({f"{r.model}:{r.system}-{r.tcond}" for r in runs})),
                "auto_correctness": "" if blind else first.correctness,
                "auto_support": "" if blind else first.support,
                "auto_reasons": "" if blind else f"{first.correctness_reason} / {first.support_reason}",
                "label_correctness": "",
                "label_support": "",
                "reviewer_note": "",
            }
        )
    rows.sort(key=lambda r: (r["review_type"] != REVIEW_MANUAL, _qid_order(str(r["qid"])), r["review_key"]))
    return rows


def _qid_order(qid: str) -> tuple[int, str]:
    digits = "".join(ch for ch in qid if ch.isdigit())
    return (int(digits) if digits else 0, qid)


def write_sheet(rows: Sequence[Mapping[str, object]], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_labels(path: str | Path) -> dict[str, dict[str, str]]:
    """Read a filled sheet → review_key → {review_type, label_correctness, label_support}."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    labels: dict[str, dict[str, str]] = {}
    errors: list[str] = []
    for row in rows:
        key = str(row.get("review_key", "")).strip()
        correctness = str(row.get("label_correctness", "") or "").strip().upper()
        support = str(row.get("label_support", "") or "").strip().upper()
        if correctness and correctness not in CORRECTNESS_CHOICES:
            errors.append(f"{key}: label_correctness {correctness!r} not in {CORRECTNESS_CHOICES}")
        if support and support not in SUPPORT_CHOICES:
            errors.append(f"{key}: label_support {support!r} not in {SUPPORT_CHOICES}")
        labels[key] = {
            "review_type": str(row.get("review_type", "")).strip(),
            "label_correctness": correctness,
            "label_support": support,
        }
    if errors:
        raise ValueError("invalid review labels:\n" + "\n".join(errors))
    return labels


def apply_labels(scored: Sequence[ScoredRun], labels: Mapping[str, Mapping[str, str]]) -> list[ScoredRun]:
    """Final labels: a filled human label replaces the scorer's label for every
    reviewed pair, MANUAL and AUDIT alike, per dimension (the auto label stays where the
    reviewer left it blank and the scorer had decided). Agreement is computed separately on
    the AUDIT pairs before this override (`audit_agreement`).
    Raises when a MANUAL pair would stay unresolved."""
    pairs = group_pairs(scored)
    missing = sorted(k for k, runs in pairs.items() if needs_review(runs[0]) and k not in labels)
    final: list[ScoredRun] = []
    unresolved: list[str] = []
    for run in scored:
        label = labels.get(run.review_key)
        if not run.review_key or label is None or label["review_type"] not in {REVIEW_MANUAL, REVIEW_AUDIT}:
            final.append(run)
            continue
        if not (label["label_correctness"] or label["label_support"]) and not needs_review(run):
            final.append(run)  # audit pair not (yet) reviewed: keeps its auto labels
            continue
        correctness = label["label_correctness"] or run.correctness
        support = label["label_support"] or run.support
        outcome = outcome_category(correctness, support, status=run.status)
        if outcome == OUTCOME_MANUAL:
            unresolved.append(run.review_key)
        final.append(replace(run, correctness=correctness, support=support, outcome=outcome, label_source="human"))
    problems = missing + sorted(set(unresolved))
    if problems:
        raise ValueError(f"{len(problems)} MANUAL pair(s) still unlabelled: {problems[:10]}")
    return final


AGREEMENT_WARNING_BELOW = 0.95  # below this, fix the scorer rules and re-score all runs


def audit_agreement(
    scored: Sequence[ScoredRun],
    labels: Mapping[str, Mapping[str, str]],
    warn_below: float = AGREEMENT_WARNING_BELOW,
) -> dict[str, object]:
    """Human–scorer agreement on the AUDIT pairs, per dimension (pairs, not runs; not
    inter-reviewer agreement), from the auto labels before the human override.
    Blank human labels are counted as not reviewed. `warnings` lists every dimension whose
    agreement is below `warn_below`."""
    pairs = group_pairs(scored)
    report: dict[str, object] = {}
    for dimension, label_field in (("correctness", "label_correctness"), ("support", "label_support")):
        confusion: Counter[str] = Counter()
        agree = n = 0
        for key, label in sorted(labels.items()):
            if label["review_type"] != REVIEW_AUDIT or not label[label_field] or key not in pairs:
                continue
            auto = getattr(pairs[key][0], dimension)
            human = label[label_field]
            n += 1
            agree += auto == human
            confusion[f"{auto}->{human}"] += 1
        report[dimension] = {
            "n_pairs": n,
            "n_agree": agree,
            "agreement": agree / n if n else None,
            "confusion_auto_to_human": dict(sorted(confusion.items())),
        }
    report["warn_below"] = warn_below
    report["warnings"] = [
        f"{dimension} agreement {report[dimension]['agreement']:.1%} is below {warn_below:.0%}: "
        "fix the scorer rules and re-score all runs before taking the final labels"
        for dimension in ("correctness", "support")
        if report[dimension]["agreement"] is not None and report[dimension]["agreement"] < warn_below
    ]
    report["n_audit_pairs"] = sum(1 for lab in labels.values() if lab["review_type"] == REVIEW_AUDIT)
    report["n_manual_pairs"] = sum(1 for lab in labels.values() if lab["review_type"] == REVIEW_MANUAL)
    return report


def write_json(data: Mapping[str, object], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

