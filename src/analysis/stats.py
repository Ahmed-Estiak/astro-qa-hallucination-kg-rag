"""statistics per docs/analysis_plan.md and proposal §7.5.

Unit: question × system × condition × model; the majority outcome over the repeats
(src/analysis/outcomes.py) is used for every metric. Confirmatory: 18 paired McNemar tests
(9 per model) in one Holm–Bonferroni family, α = 0.05, each with the paired accuracy
difference and its 95 % CI; test split only (asserted). Individual accuracies get a Wilson
95 % CI (descriptive). Everything else is exploratory/descriptive and labelled as such.

Accuracy = factual correctness of the majority answer (proposal §8.1.6): a question is
correct when > half of its runs are CORRECT; abstentions count as not correct.
"""
from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Iterable, Mapping, NamedTuple, Sequence

from src.analysis.outcomes import (
    DUAL,
    CORRECT_OUTCOMES,
    FACTUALITY_HALLUCINATION,
    FAITHFULNESS_HALLUCINATION,
    GROUNDED_CORRECT,
    OUTCOME_ABSTAIN,
    PURE_FAITHFULNESS,
    PURE_FACTUALITY,
    RESOLVED_OUTCOMES,
    Majority,
    majority_outcome,
    manual_s3_outcome,
    normalize_final_label,
    OUTCOME_UNJUSTIFIED_ABSTAIN,
)

TEST_SPLIT = "test"
# dev-check was never used for tuning and is merged into the held-out test set
# (no change ever followed from it); confirmatory tests use test + dev-check (176 questions).
HELD_OUT_SPLITS = (TEST_SPLIT, "dev-check")
NO_TCOND = "none"


class Arm(NamedTuple):
    """One system under one temporal condition for one model."""

    model: str
    system: str
    tcond: str

    def label(self) -> str:
        return self.system if self.tcond == NO_TCOND else f"{self.system}-{self.tcond}"


@dataclass(frozen=True)
class QuestionLabels:
    """Descriptive labels of a question (no gold): split, reasoning types, temporal, scope, sub-domain."""

    qid: str
    split: str
    reasoning_types: tuple[str, ...]
    temporal: bool
    temporal_scope: str      # explicit / current for Temporal questions, "" otherwise
    subdomain: str


# --------------------------------------------------------------------------- intervals / tests


def z_value(level: float = 0.95) -> float:
    return NormalDist().inv_cdf(0.5 + level / 2)


def wilson_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for k successes out of n (proposal §7.5, descriptive)."""
    if n <= 0:
        return (math.nan, math.nan)
    z = z_value(level)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class McNemarResult:
    b: int              # arm A correct, arm B not
    c: int              # arm B correct, arm A not
    method: str         # always "exact" (two-sided binomial)
    statistic: float    # min(b, c)
    p_value: float


def mcnemar(b: int, c: int) -> McNemarResult:
    """Two-sided exact McNemar test on the discordant counts (p = 0.5)."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return McNemarResult(b, c, "exact", 0.0, 1.0)
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return McNemarResult(b, c, "exact", float(k), min(1.0, 2 * tail))


def paired_difference_ci(a: int, b: int, c: int, d: int, level: float = 0.95) -> tuple[float, float, float]:
    """Paired accuracy difference p_A − p_B with Newcombe's square-and-add (hybrid score) CI without continuity correction (Newcombe 1998, method 8).

    a = both correct, b = only A correct, c = only B correct, d = neither. Returns (diff, lo, hi).
    """
    n = a + b + c + d
    if n <= 0:
        return (math.nan, math.nan, math.nan)
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson_ci(a + b, n, level)
    l2, u2 = wilson_ci(a + c, n, level)
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(denom) if denom > 0 else 0.0
    diff = p1 - p2
    lo = diff - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = diff + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (diff, max(-1.0, lo), min(1.0, hi))


def holm(p_values: Sequence[float], alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Holm–Bonferroni step-down: adjusted p-values (monotone, capped at 1) and reject flags."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted, [p <= alpha for p in adjusted]


def fisher_exact_two_sided(success_a: int, failure_a: int, success_b: int, failure_b: int) -> float:
    """Two-sided Fisher exact p-value for two independent 2×2 groups."""
    row_a, row_b = success_a + failure_a, success_b + failure_b
    col_success, total = success_a + success_b, row_a + row_b
    lo = max(0, row_a - (total - col_success))
    hi = min(row_a, col_success)

    def probability(x: int) -> float:
        return math.comb(col_success, x) * math.comb(total - col_success, row_a - x) / math.comb(total, row_a)

    observed = probability(success_a)
    return min(1.0, sum(probability(x) for x in range(lo, hi + 1) if probability(x) <= observed + 1e-15))


# --------------------------------------------------------------------------- inputs


def _parse_list(value: object) -> tuple[str, ...]:
    text = str(value or "").strip().strip("[]")
    if not text:
        return ()
    for sep in ("|", ";", ","):
        if sep in text:
            parts = text.split(sep)
            break
    else:
        parts = [text]
    items = [part.strip().strip("\"'").strip() for part in parts]
    return tuple(dict.fromkeys(item for item in items if item))


def _parse_bool(value: object) -> bool:
    text = str(value or "").strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n", ""}:
        return False
    raise ValueError(f"expected Yes/No, got {value!r}")


def labels_from_rows(rows: Iterable[Mapping[str, object]]) -> dict[str, QuestionLabels]:
    """Build question labels from benchmark-like rows.

    `temporal_scope` is read when present; otherwise it is derived from
    `date_mentioned` (Yes → explicit, No → current) for Temporal questions, else left "".
    """
    labels: dict[str, QuestionLabels] = {}
    for row in rows:
        qid = str(row.get("qid", "")).strip()
        if not qid:
            raise ValueError("label row without qid")
        temporal = _parse_bool(row.get("temporal"))
        scope = str(row.get("temporal_scope", "") or "").strip().lower()
        if not scope and temporal and str(row.get("date_mentioned", "") or "").strip():
            scope = "explicit" if _parse_bool(row.get("date_mentioned")) else "current"
        labels[qid] = QuestionLabels(
            qid=qid,
            split=str(row.get("split", "")).strip(),
            reasoning_types=_parse_list(row.get("reasoning_types")),
            temporal=temporal,
            temporal_scope=scope if temporal else "",
            subdomain=str(row.get("subdomain", "") or "").strip(),
        )
    return labels


def load_labels(path: str | Path) -> dict[str, QuestionLabels]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return labels_from_rows(csv.DictReader(handle))


def majorities(runs: Iterable[Mapping[str, object]]) -> dict[Arm, dict[str, Majority]]:
    """Group run rows (model, system, tcond, qid, outcome) and apply the majority rule."""
    grouped: dict[Arm, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for run in runs:
        arm = Arm(str(run["model"]), str(run["system"]), str(run["tcond"]))
        grouped[arm][str(run["qid"])].append(str(run["outcome"]))
    return {
        arm: {qid: majority_outcome(outcomes) for qid, outcomes in sorted(per_q.items())}
        for arm, per_q in sorted(grouped.items())
    }


# --------------------------------------------------------------------------- summaries


def summarize(per_question: Mapping[str, Majority], question_ids: Iterable[str] | None = None, level: float = 0.95) -> dict[str, object]:
    """Accuracy (Wilson CI), mean per-question run accuracy, all-runs-agree rate and the
    majority-outcome distribution over resolved questions (proposal §7.5, §8.1.2)."""
    selected = [per_question[q] for q in (question_ids if question_ids is not None else per_question) if q in per_question]
    resolved = [m for m in selected if m.correct is not None]
    n = len(resolved)
    k = sum(bool(m.correct) for m in resolved)
    lo, hi = wilson_ci(k, n, level)
    counts = Counter(m.outcome for m in resolved)
    row: dict[str, object] = {
        "n": n,
        "n_unresolved": len(selected) - n,
        "n_correct": k,
        "accuracy": k / n if n else math.nan,
        "ci_low": lo,
        "ci_high": hi,
        "mean_run_accuracy": sum(m.n_correct / m.n_runs for m in resolved) / n if n else math.nan,
        "all_runs_agree_rate": sum(bool(m.all_agree) for m in resolved) / n if n else math.nan,
    }
    for outcome in RESOLVED_OUTCOMES:
        row[f"rate_{outcome}"] = counts[outcome] / n if n else math.nan
    row["rate_faithfulness_hallucination"] = (
        sum(counts[o] for o in FAITHFULNESS_HALLUCINATION) / n if n else math.nan
    )
    row["rate_factuality_hallucination"] = (
        sum(counts[o] for o in FACTUALITY_HALLUCINATION) / n if n else math.nan
    )
    return row


@dataclass(frozen=True)
class ComparisonSpec:
    cid: str
    family: str          # "confirmatory" or "exploratory"
    rq: str
    subset: str          # "all", "temporal", or "rt:<reasoning type>"
    arm_a: Arm
    arm_b: Arm


def compare(
    maj_a: Mapping[str, Majority],
    maj_b: Mapping[str, Majority],
    question_ids: Sequence[str],
    *,
    level: float = 0.95,
    require_complete: bool = True,
) -> dict[str, object]:
    """Paired comparison on majority correctness: 2×2 counts, accuracies, difference + CI, McNemar."""
    pairs: list[tuple[bool, bool]] = []
    problems: list[str] = []
    for qid in question_ids:
        ma, mb = maj_a.get(qid), maj_b.get(qid)
        if ma is None or mb is None or ma.correct is None or mb.correct is None:
            problems.append(qid)
            continue
        pairs.append((ma.correct, mb.correct))
    if problems and require_complete:
        raise ValueError(f"missing or unresolved majority for {len(problems)} question(s): {problems[:10]}")
    a = sum(x and y for x, y in pairs)
    b = sum(x and not y for x, y in pairs)
    c = sum(y and not x for x, y in pairs)
    d = sum(not x and not y for x, y in pairs)
    n = len(pairs)
    diff, lo, hi = paired_difference_ci(a, b, c, d, level)
    test = mcnemar(b, c)
    return {
        "n": n,
        "n_excluded": len(problems),
        "both_correct": a,
        "only_a_correct": b,
        "only_b_correct": c,
        "neither_correct": d,
        "accuracy_a": (a + b) / n if n else math.nan,
        "accuracy_b": (a + c) / n if n else math.nan,
        "diff": diff,
        "diff_ci_low": lo,
        "diff_ci_high": hi,
        "mcnemar_method": test.method,
        "mcnemar_statistic": test.statistic,
        "p_value": test.p_value,
    }


def confirmatory_specs(models: Sequence[str], rq12_tcond: str | None, temporal_conditions: Sequence[str]) -> list[ComparisonSpec]:
    """The pre-registered family (docs/analysis_plan.md): per model RQ1 ×2, RQ2 ×1, RQ3 ×6."""
    if not rq12_tcond:
        raise ValueError("analysis.rq12_tcond is not set (NEEDS-USER): which S2/S3 condition is used for RQ1/RQ2")
    if len(temporal_conditions) != 3:
        raise ValueError("expected three temporal conditions (T0, T1, T2)")
    specs: list[ComparisonSpec] = []
    for model in models:
        s0 = Arm(model, "S0", NO_TCOND)
        s2 = Arm(model, "S2", rq12_tcond)
        s3 = Arm(model, "S3", rq12_tcond)
        specs.append(ComparisonSpec(f"{model}-RQ1-S0vsS2", "confirmatory", "RQ1", "all", s0, s2))
        specs.append(ComparisonSpec(f"{model}-RQ1-S0vsS3", "confirmatory", "RQ1", "all", s0, s3))
        specs.append(ComparisonSpec(f"{model}-RQ2-S2vsS3", "confirmatory", "RQ2", "all", s2, s3))
        for system in ("S2", "S3"):
            t = [Arm(model, system, cond) for cond in temporal_conditions]
            for i, j in ((0, 1), (0, 2), (1, 2)):
                cid = f"{model}-RQ3-{system}-{t[i].tcond}vs{t[j].tcond}"
                specs.append(ComparisonSpec(cid, "confirmatory", "RQ3", "temporal", t[i], t[j]))
    return specs


def exploratory_specs(models: Sequence[str], rq12_tcond: str | None, labels: Mapping[str, QuestionLabels]) -> list[ComparisonSpec]:
    """Exploratory (unadjusted): S1-T0 vs S0, S1-T0 vs S2, and RQ2 (S2 vs S3) per reasoning type."""
    if not rq12_tcond:
        raise ValueError("analysis.rq12_tcond is not set (NEEDS-USER)")
    types = sorted({rt for lab in labels.values() for rt in lab.reasoning_types})
    specs: list[ComparisonSpec] = []
    for model in models:
        s0, s1 = Arm(model, "S0", NO_TCOND), Arm(model, "S1", "T0")
        s2, s3 = Arm(model, "S2", rq12_tcond), Arm(model, "S3", rq12_tcond)
        specs.append(ComparisonSpec(f"{model}-S0vsS1", "exploratory", "RQ1-secondary", "all", s0, s1))
        specs.append(ComparisonSpec(f"{model}-S1vsS2", "exploratory", "RQ2-secondary", "all", s1, s2))
        for rt in types:
            specs.append(ComparisonSpec(f"{model}-RQ2-S2vsS3-{rt}", "exploratory", "RQ2-by-type", f"rt:{rt}", s2, s3))
    return specs


def subset_qids(labels: Mapping[str, QuestionLabels], subset: str) -> list[str]:
    if subset == "all":
        return sorted(labels)
    if subset == "temporal":
        return sorted(q for q, lab in labels.items() if lab.temporal)
    if subset.startswith("rt:"):
        rt = subset[3:]
        return sorted(q for q, lab in labels.items() if rt in lab.reasoning_types)
    raise ValueError(f"unknown subset {subset!r}")


def assert_test_only(runs: Iterable[Mapping[str, object]], labels: Mapping[str, QuestionLabels]) -> None:
    """Confirmatory tests use the held-out set only (proposal §7.5; test + dev-check)."""
    bad_labels = sorted(q for q, lab in labels.items() if lab.split not in HELD_OUT_SPLITS)
    bad_runs = sorted({str(r["qid"]) for r in runs if str(r.get("split", TEST_SPLIT)) not in HELD_OUT_SPLITS or str(r["qid"]) not in labels})
    if bad_labels or bad_runs:
        raise AssertionError(
            f"confirmatory analysis is test-split only; non-test labels {bad_labels[:5]}, runs {bad_runs[:5]}"
        )


def run_comparisons(
    specs: Sequence[ComparisonSpec],
    maj: Mapping[Arm, Mapping[str, Majority]],
    labels: Mapping[str, QuestionLabels],
    *,
    level: float = 0.95,
    alpha: float = 0.05,
    require_complete: bool = True,
    n_repeats: int | None = None,
) -> list[dict[str, object]]:
    """Run each comparison; Holm-adjust within the confirmatory family only."""
    rows: list[dict[str, object]] = []
    for spec in specs:
        for arm in (spec.arm_a, spec.arm_b):
            if arm not in maj:
                raise ValueError(f"{spec.cid}: no runs for arm {arm}")
        question_ids = subset_qids(labels, spec.subset)
        if n_repeats is not None:
            short = [
                (arm.label(), q)
                for arm in (spec.arm_a, spec.arm_b)
                for q in question_ids
                if q in maj[arm] and maj[arm][q].n_runs != n_repeats
            ]
            if short:
                raise ValueError(f"{spec.cid}: expected {n_repeats} runs per question, wrong for {short[:5]}")
        result = compare(maj[spec.arm_a], maj[spec.arm_b], question_ids, level=level, require_complete=require_complete)
        rows.append(
            {
                "comparison": spec.cid,
                "family": spec.family,
                "rq": spec.rq,
                "model": spec.arm_a.model,
                "subset": spec.subset,
                "arm_a": spec.arm_a.label(),
                "arm_b": spec.arm_b.label(),
                **result,
            }
        )
    confirmatory = [r for r in rows if r["family"] == "confirmatory"]
    adjusted, reject = holm([float(r["p_value"]) for r in confirmatory], alpha)
    for row, p_adj, rej in zip(confirmatory, adjusted, reject):
        row["p_holm"] = p_adj
        row["reject_h0"] = rej
    for row in rows:
        if row["family"] != "confirmatory":
            row["p_holm"] = math.nan
            row["reject_h0"] = ""
    return rows


def explicit_s0_vs_t0_tables(
    runs: Sequence[Mapping[str, object]],
    labels: Mapping[str, QuestionLabels],
    *,
    models: Sequence[str] = ("A", "B"),
) -> list[dict[str, object]]:
    """Exploratory paired S0-versus-T0 comparisons on explicit-date questions."""
    explicit_ids = sorted(qid for qid, lab in labels.items() if lab.temporal and lab.temporal_scope == "explicit")
    final = majority_final_labels(runs)
    rows: list[dict[str, object]] = []
    raw_p: list[float] = []
    for model in models:
        arm_a = Arm(model, "S0", NO_TCOND)
        for system in ("S1", "S2", "S3"):
            arm_b = Arm(model, system, "T0")
            if arm_a not in final or arm_b not in final:
                continue
            pairs = [(final[arm_a][qid], final[arm_b][qid]) for qid in explicit_ids if qid in final[arm_a] and qid in final[arm_b]]
            a_flags = [a == "CORRECT" for a, _ in pairs]
            b_flags = [b == "CORRECT" for _, b in pairs]
            both = sum(a and b for a, b in zip(a_flags, b_flags))
            only_a = sum(a and not b for a, b in zip(a_flags, b_flags))
            only_b = sum(b and not a for a, b in zip(a_flags, b_flags))
            n = len(pairs)
            p_value = mcnemar(only_a, only_b).p_value
            raw_p.append(p_value)
            rows.append({
                "model": model, "arm_a": arm_a.label(), "arm_b": arm_b.label(), "n": n,
                "accuracy_a": (both + only_a) / n if n else math.nan,
                "accuracy_b": (both + only_b) / n if n else math.nan,
                "diff": (both + only_b) / n - (both + only_a) / n if n else math.nan,
                "only_a_correct": only_a, "only_b_correct": only_b,
                "p_mcnemar": p_value, "p_holm": math.nan,
            })
    adjusted, _ = holm(raw_p)
    for row, p_adj in zip(rows, adjusted):
        row["p_holm"] = p_adj
    return rows


def run_level_vs_s0_tables(
    runs: Sequence[Mapping[str, object]],
    labels: Mapping[str, QuestionLabels],
    *,
    models: Sequence[str] = ("A", "B"),
    n_repeats: int = 5,
) -> list[dict[str, object]]:
    """Exploratory per-question run-count comparison of S0 with every grounded cell."""
    heldout_ids = sorted(labels)
    grouped: dict[Arm, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    totals: Counter[Arm] = Counter()
    for row in runs:
        model = str(row.get("model", ""))
        system = str(row.get("system", ""))
        tcond = str(row.get("tcond", ""))
        arm = Arm(model, system, NO_TCOND if system == "S0" else tcond)
        grouped[arm][str(row["qid"])] += normalize_final_label(row.get("final_label", "")) == "CORRECT"
        totals[arm] += normalize_final_label(row.get("final_label", "")) == "CORRECT"
    def p_text(value: float) -> str:
        return f"{value:.4f}" if value >= 0.00005 else f"{value:.2e}"

    rows: list[dict[str, object]] = []
    raw_p: list[float] = []
    for model in models:
        s0 = Arm(model, "S0", NO_TCOND)
        for system in ("S1", "S2", "S3"):
            for tcond in ("T0", "T1", "T2"):
                arm = Arm(model, system, tcond)
                s0_counts = [grouped[s0].get(qid, 0) for qid in heldout_ids]
                arm_counts = [grouped[arm].get(qid, 0) for qid in heldout_ids]
                pairs = list(zip(s0_counts, arm_counts))
                n_up = sum(b > a for a, b in pairs)
                n_down = sum(b < a for a, b in pairs)
                n_same = sum(b == a for a, b in pairs)
                p_sign = mcnemar(n_up, n_down).p_value
                raw_p.append(p_sign)
                rows.append({
                    "model": model, "arm": arm.label(), "n": len(pairs),
                    "n_up": n_up, "n_down": n_down, "n_same": n_same,
                    "net_runs": sum(b - a for a, b in pairs),
                    "mean_run_accuracy_s0": totals[s0] / (len(pairs) * n_repeats) if pairs else math.nan,
                    "mean_run_accuracy_arm": totals[arm] / (len(pairs) * n_repeats) if pairs else math.nan,
                    "p_sign": p_text(p_sign), "p_holm": "",
                })
    adjusted, _ = holm(raw_p)
    for row, p_adj in zip(rows, adjusted):
        row["p_holm"] = p_text(p_adj)
    return rows


def run_level_s0_crosstab(
    runs: Sequence[Mapping[str, object]],
    labels: Mapping[str, QuestionLabels],
    *,
    model: str = "A",
    arm_label: str = "S1-T0",
) -> list[dict[str, object]]:
    """6×6 per-question run-correct-count crosstab for one S0/grounded pair."""
    system, tcond = arm_label.split("-", 1)
    s0 = Arm(model, "S0", NO_TCOND)
    arm = Arm(model, system, tcond)
    counts: dict[Arm, Counter[str]] = {s0: Counter(), arm: Counter()}
    for row in runs:
        current = Arm(str(row.get("model", "")), str(row.get("system", "")), NO_TCOND if str(row.get("system", "")) == "S0" else str(row.get("tcond", "")))
        if current not in counts:
            continue
        qid = str(row["qid"])
        counts[current][qid] += normalize_final_label(row.get("final_label", "")) == "CORRECT"
    matrix = Counter((counts[s0].get(qid, 0), counts[arm].get(qid, 0)) for qid in labels)
    return [{"s0_correct_runs": i, **{f"arm_{j}": matrix[(i, j)] for j in range(6)}} for i in range(6)]


def confirmatory_analysis(
    runs: Sequence[Mapping[str, object]],
    labels: Mapping[str, QuestionLabels],
    *,
    models: Sequence[str],
    rq12_tcond: str | None,
    temporal_conditions: Sequence[str],
    n_repeats: int,
    alpha: float = 0.05,
    level: float = 0.95,
    expected_family_size: int | None = 18,
) -> list[dict[str, object]]:
    """The 18 pre-registered comparisons (one Holm family). Test split only; every question
    must have all repeats and a resolved majority in both arms (MANUAL reviewed, errors re-run)."""
    assert_test_only(runs, labels)
    specs = confirmatory_specs(models, rq12_tcond, temporal_conditions)
    if expected_family_size is not None and len(specs) != expected_family_size:
        raise ValueError(f"confirmatory family has {len(specs)} comparisons, expected {expected_family_size}")
    return run_comparisons(
        specs, majorities(runs), labels, level=level, alpha=alpha,
        require_complete=True, n_repeats=n_repeats,
    )


def descriptive_by_label(
    maj: Mapping[Arm, Mapping[str, Majority]],
    labels: Mapping[str, QuestionLabels],
    by: str,
    level: float = 0.95,
) -> list[dict[str, object]]:
    """Descriptive table per arm × label value (no tests). `by` ∈ reasoning_type (multi-label:
    a question counts in each of its types), temporal_scope (Temporal questions only), subdomain."""
    groups: dict[str, list[str]] = defaultdict(list)
    for qid, lab in sorted(labels.items()):
        if by == "reasoning_type":
            values: Iterable[str] = lab.reasoning_types
        elif by == "temporal_scope":
            values = [lab.temporal_scope] if lab.temporal and lab.temporal_scope else []
        elif by == "subdomain":
            values = [lab.subdomain or "(none)"]
        else:
            raise ValueError(f"unknown descriptive label {by!r}")
        for value in values:
            groups[value].append(qid)
    rows: list[dict[str, object]] = []
    for arm, per_q in sorted(maj.items()):
        for value, question_ids in sorted(groups.items()):
            summary = summarize(per_q, question_ids, level)
            if summary["n"] == 0 and summary["n_unresolved"] == 0:
                continue
            rows.append({"model": arm.model, "arm": arm.label(), by: value, **summary})
    return rows


def arm_summaries(
    maj: Mapping[Arm, Mapping[str, Majority]],
    labels: Mapping[str, QuestionLabels] | None = None,
    level: float = 0.95,
) -> list[dict[str, object]]:
    """One row per arm over all its questions (restricted to `labels` when given)."""
    rows = []
    for arm, per_q in sorted(maj.items()):
        question_ids = sorted(labels) if labels is not None else None
        rows.append({"model": arm.model, "system": arm.system, "tcond": arm.tcond, "arm": arm.label(), **summarize(per_q, question_ids, level)})
    return rows


def majority_final_labels(runs: Iterable[Mapping[str, object]]) -> dict[Arm, dict[str, str]]:
    """Return the majority final label per arm × question.

    Final labels are reduced to the three locked top-level labels before the
    existing ``majority_outcome`` tie rule is applied.  This deliberately does
    not inspect support/DeepEval fields.
    """
    grouped: dict[Arm, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in runs:
        arm = Arm(str(row["model"]), str(row["system"]), str(row["tcond"]))
        grouped[arm][str(row["qid"])].append(normalize_final_label(row.get("final_label", "")))
    output: dict[Arm, dict[str, str]] = {}
    for arm, per_q in grouped.items():
        output[arm] = {}
        for qid, labels in per_q.items():
            representative = {
                "CORRECT": GROUNDED_CORRECT,
                "INCORRECT": DUAL,
                "JUSTIFIED_ABSTAIN": OUTCOME_ABSTAIN,
            }
            majority = majority_outcome([representative[label] for label in labels])
            if majority.outcome == OUTCOME_ABSTAIN:
                output[arm][qid] = "JUSTIFIED_ABSTAIN"
            elif majority.outcome in CORRECT_OUTCOMES:
                output[arm][qid] = "CORRECT"
            else:
                output[arm][qid] = "INCORRECT"
    return output


def s3_judge_final_labels(runs: Iterable[Mapping[str, object]]) -> dict[Arm, dict[str, str]]:
    """ S3 judge-grid majority labels (DeepEval PASS/FAIL for human JA runs)."""
    transformed: list[dict[str, object]] = []
    for row in runs:
        item = dict(row)
        if str(row.get("system", "")).upper() == "S3" and normalize_final_label(row.get("human_final_label", "")) == "JUSTIFIED_ABSTAIN":
            binary = str(row.get("deepeval_binary", "")).strip().upper()
            if binary not in {"PASS", "FAIL"}:
                raise ValueError(f"S3 judge grid requires DeepEval PASS/FAIL for {row.get('qid')}")
            item["final_label"] = "JUSTIFIED_ABSTAIN" if binary == "PASS" else "INCORRECT"
        transformed.append(item)
    return majority_final_labels(transformed)


def coverage_conditioned_per_question(
    maj: Mapping[Arm, Mapping[str, Majority]],
    final_labels: Mapping[Arm, Mapping[str, str]] | None = None,
) -> list[dict[str, object]]:
    """Return the per-question rows used for coverage-conditioned accuracy.

    Coverage here means that the majority final label was not
    JUSTIFIED_ABSTAIN.  An unjustified abstention is covered but incorrect.  The
    primary accuracy still uses all resolved questions; this table is a
    descriptive secondary view only.
    """
    rows: list[dict[str, object]] = []
    for arm, per_q in sorted(maj.items()):
        for qid, result in sorted(per_q.items()):
            resolved = result.correct is not None
            label = (final_labels or {}).get(arm, {}).get(qid)
            abstain = label == "JUSTIFIED_ABSTAIN" if label else result.outcome == OUTCOME_ABSTAIN
            non_abstaining = resolved and not abstain
            rows.append({
                "model": arm.model,
                "system": arm.system,
                "tcond": arm.tcond,
                "arm": arm.label(),
                "qid": qid,
                "majority_outcome": result.outcome,
                "resolved": resolved,
                "majority_correct": bool(result.correct) if resolved else "",
                "abstain": abstain,
                "non_abstaining": non_abstaining,
            })
    return rows


def coverage_conditioned_summary(
    maj: Mapping[Arm, Mapping[str, Majority]],
    final_labels: Mapping[Arm, Mapping[str, str]] | None = None,
) -> list[dict[str, object]]:
    """Summarize coverage-conditioned accuracy per model/system cell.

    ``coverage_conditioned_accuracy`` is correct / covered resolved questions,
    where only majority JUSTIFIED_ABSTAIN is uncovered.  ``accuracy`` remains
    correct / all resolved questions and is
    included so the secondary metric cannot be mistaken for the primary one.
    """
    rows: list[dict[str, object]] = []
    for arm, per_q in sorted(maj.items()):
        results = list(per_q.values())
        n_questions = len(results)
        n_resolved = sum(result.correct is not None for result in results)
        n_correct = sum(bool(result.correct) for result in results if result.correct is not None)
        n_abstain = sum(
            ((final_labels or {}).get(arm, {}).get(qid) == "JUSTIFIED_ABSTAIN")
            if final_labels and qid in final_labels.get(arm, {})
            else result.outcome == OUTCOME_ABSTAIN
            for qid, result in per_q.items() if result.correct is not None
        )
        n_non_abstaining = n_resolved - n_abstain
        rows.append({
            "model": arm.model,
            "system": arm.system,
            "tcond": arm.tcond,
            "arm": arm.label(),
            "n_questions": n_questions,
            "n_resolved": n_resolved,
            "n_unresolved": n_questions - n_resolved,
            "n_correct": n_correct,
            "n_abstain": n_abstain,
            "n_non_abstaining": n_non_abstaining,
            "accuracy": n_correct / n_resolved if n_resolved else math.nan,
            "coverage" + "_rate": n_non_abstaining / n_resolved if n_resolved else math.nan,
            "coverage" + "_conditioned_accuracy": n_correct / n_non_abstaining if n_non_abstaining else math.nan,
        })
    return rows


def s3_manual_grid(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build the separate S3 manual outcome grid from reviewed rows.

    Each input row must contain model, qid, tcond, repeat (optional),
    final_label and fact_covered.  This intentionally never reads a DeepEval
    field and keeps the manual Fact Covered value alongside the derived grid.
    """
    out: list[dict[str, object]] = []
    for row in rows:
        outcome, support = manual_s3_outcome(
            row.get("final_label", ""), row.get("fact_covered", ""),
            row.get("human_final_label", row.get("final_label", "")),
        )
        label = normalize_final_label(row.get("final_label", ""))
        correct = label == "CORRECT"
        if label == "JUSTIFIED_ABSTAIN" and str(row.get("fact_covered", "")).strip().lower() in {"yes", "partial"}:
            correct = False
        out.append({**dict(row), "manual_outcome": outcome, "manual_support": support, "manual_correct": correct})
    return out


def s3_manual_summary(rows: Iterable[Mapping[str, object]], *, include_stability: bool = False) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("model", "")), str(row.get("tcond", "")))].append(row)
    outcome_names = (GROUNDED_CORRECT, PURE_FAITHFULNESS, PURE_FACTUALITY, DUAL, OUTCOME_ABSTAIN, OUTCOME_UNJUSTIFIED_ABSTAIN)
    summaries: list[dict[str, object]] = []
    for (model, tcond), group in sorted(grouped.items()):
        counts = Counter(str(r["manual_outcome"]) for r in group)
        by_qid: dict[str, list[str]] = defaultdict(list)
        for row in group:
            by_qid[str(row.get("qid", ""))].append(str(row.get("manual_outcome", "")))
        all_agree = sum(len(values) == 5 and len(set(values)) == 1 for values in by_qid.values())
        agreement_rate = all_agree / len(by_qid) if by_qid else math.nan
        row = {"model": model, "system": "S3", "tcond": tcond, "n": len(group), "accuracy": sum(bool(r["manual_correct"]) for r in group) / len(group) if group else math.nan}
        if include_stability:
            row["all_runs_agree_rate_manual"] = agreement_rate
        row.update({f"n_{name}": counts[name] for name in outcome_names})
        summaries.append(row)
    return summaries


def s3_manual_majority_grid(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    """Return the S3 human/manual outcome grid after the locked repeat majority.

    ``rows`` must be the reviewed S3 run rows after :func:`s3_manual_grid`, so
    each row carries ``manual_outcome``.  The exact same ``majority_outcome``
    function (including its conservative tie rule) used by the primary judge
    grid is applied per model × temporal condition × QID.
    """
    majority_rows: list[dict[str, object]] = []
    for row in rows:
        outcome = str(row.get("manual_outcome", "")).strip()
        if not outcome:
            raise ValueError(f"S3 manual majority row has no manual_outcome: {row.get('qid')}")
        majority_rows.append({**dict(row), "outcome": outcome})
    major = majorities(majority_rows)
    names = (GROUNDED_CORRECT, PURE_FAITHFULNESS, PURE_FACTUALITY, DUAL, OUTCOME_ABSTAIN, OUTCOME_UNJUSTIFIED_ABSTAIN)
    out: list[dict[str, object]] = []
    for arm, per_q in sorted(major.items()):
        results = [result for result in per_q.values() if result.correct is not None]
        n = len(results)
        counts = Counter(result.outcome for result in results)
        row: dict[str, object] = {
            "model": arm.model,
            "cell": arm.label(),
            "n": n,
            "n_correct": sum(bool(result.correct) for result in results),
            "accuracy": sum(bool(result.correct) for result in results) / n if n else math.nan,
        }
        for name in names:
            row[f"n_{name}"] = counts[name]
            row[f"rate_{name}"] = counts[name] / n if n else math.nan
        out.append(row)
    return out


def d189_test_only_sensitivity(
    runs: Sequence[Mapping[str, object]],
    labels: Mapping[str, QuestionLabels],
    *,
    models: Sequence[str],
    rq12_tcond: str,
    temporal_conditions: Sequence[str],
    level: float = 0.95,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """ test-only sensitivity tables; synthetic fixtures should exercise this.

    This deliberately has no Holm adjustment and never changes the main tables.
    The caller must pass already-labelled rows; no review workbook or DeepEval
    field is read here.
    """
    test_labels = {qid: lab for qid, lab in labels.items() if lab.split == TEST_SPLIT}
    test_runs = [row for row in runs if str(row.get("split", TEST_SPLIT)) == TEST_SPLIT and str(row.get("qid")) in test_labels]
    specs = confirmatory_specs(models, rq12_tcond, temporal_conditions)
    maj = majorities(test_runs)
    comparisons: list[dict[str, object]] = []
    accuracy: list[dict[str, object]] = []
    for spec in specs:
        question_ids_local = subset_qids(test_labels, spec.subset)
        if spec.arm_a not in maj or spec.arm_b not in maj:
            continue
        result = compare(maj[spec.arm_a], maj[spec.arm_b], question_ids_local, level=level, require_complete=True)
        comparisons.append({"model": spec.arm_a.model, "rq": spec.rq, "comparison": spec.cid, "subset": spec.subset, "arm_a": spec.arm_a.label(), "arm_b": spec.arm_b.label(), "p_value_uncorrected": result["p_value"], **result})
        for arm in (spec.arm_a, spec.arm_b):
            summary = summarize(maj[arm], question_ids_local, level)
            accuracy.append({"model": arm.model, "rq": spec.rq, "comparison": spec.cid, "arm": arm.label(), "n": len(question_ids_local), "n_correct": summary["n_correct"], "accuracy": summary["n_correct"] / len(question_ids_local) if question_ids_local else math.nan, "ci_low": summary["ci_low"], "ci_high": summary["ci_high"]})
    return comparisons, accuracy


def evidence_delivered_sensitivity(
    runs: Sequence[Mapping[str, object]],
    labels: Mapping[str, QuestionLabels],
    *,
    models: Sequence[str],
    rq12_tcond: str,
    temporal_conditions: Sequence[str],
    level: float = 0.95,
    s3_abstention: str = "manual",
) -> list[dict[str, object]]:
    """ common evidence-delivered paired comparisons.

    A question is removed from a pair when either cell has at least one run
    whose *final_label* is JUSTIFIED_ABSTAIN.  No DeepEval/support field is
    consulted.  The returned rows contain both comparison rows and per-cell
    coverage on each comparison's base set; p-values are deliberately
    unadjusted and no Holm column is emitted.
    """
    if s3_abstention not in {"manual", "judge"}:
        raise ValueError("s3_abstention must be 'manual' or 'judge'")
    specs = confirmatory_specs(models, rq12_tcond, temporal_conditions)
    maj = majorities(runs)
    final_label_maj = majority_final_labels(runs)
    ja_by_arm: dict[Arm, set[str]] = defaultdict(set)
    manual_ja_by_arm: dict[Arm, set[str]] = defaultdict(set)
    for row in runs:
        arm = Arm(str(row["model"]), str(row["system"]), str(row["tcond"]))
        manual_label = normalize_final_label(row.get("final_label", ""))
        if manual_label == "JUSTIFIED_ABSTAIN":
            manual_ja_by_arm[arm].add(str(row["qid"]))
        if s3_abstention == "judge" and arm.system == "S3":
            binary = str(row.get("deepeval_binary", "")).strip().upper()
            # The reviewed human JA marks an abstention run; the judge grid
            # then uses only DeepEval PASS/FAIL to split JA vs UJA.
            label = "JUSTIFIED_ABSTAIN" if normalize_final_label(row.get("human_final_label", "")) == "JUSTIFIED_ABSTAIN" and binary == "PASS" else ""
        else:
            label = normalize_final_label(row.get("final_label", ""))
        if label == "JUSTIFIED_ABSTAIN":
            ja_by_arm[arm].add(str(row["qid"]))
    output: list[dict[str, object]] = []
    for spec in specs:
        base_qids = sorted(subset_qids(labels, spec.subset))
        removed = sorted((ja_by_arm.get(spec.arm_a, set()) | ja_by_arm.get(spec.arm_b, set())) & set(base_qids))
        kept = [qid for qid in base_qids if qid not in set(removed)]
        result = compare(maj[spec.arm_a], maj[spec.arm_b], kept, level=level, require_complete=True)
        comparison_row = {
            "row_type": "comparison", "comparison": spec.cid, "model": spec.arm_a.model,
            "rq": spec.rq, "arm_a": spec.arm_a.label(), "arm_b": spec.arm_b.label(),
            "n_base": len(base_qids), "n": len(kept), "n_removed": len(removed),
            "removed_qids": "|".join(removed), "accuracy_a": result["accuracy_a"],
            "accuracy_b": result["accuracy_b"], "diff": result["diff"],
            "diff_ci_low": result["diff_ci_low"], "diff_ci_high": result["diff_ci_high"],
            "only_a_correct": result["only_a_correct"], "only_b_correct": result["only_b_correct"],
            "p_value": result["p_value"], "subset": spec.subset, "cell": "", "coverage": "",
        }
        if s3_abstention == "judge":
            main_removed = sorted((manual_ja_by_arm.get(spec.arm_a, set()) | manual_ja_by_arm.get(spec.arm_b, set())) & set(base_qids))
            comparison_row["n_main_set"] = len(base_qids) - len(main_removed)
            comparison_row["n_diff_vs_main"] = len(kept) - comparison_row["n_main_set"]
        output.append(comparison_row)
        for arm in (spec.arm_a, spec.arm_b):
            majority_ja = {qid for qid in base_qids if final_label_maj.get(arm, {}).get(qid) == "JUSTIFIED_ABSTAIN"}
            ja = len(majority_ja)
            covered = len(base_qids) - ja
            coverage_row = {
                "row_type": "coverage", "comparison": "", "model": arm.model,
                "rq": spec.rq, "arm_a": "", "arm_b": "", "n_base": len(base_qids),
                "n": covered, "n_removed": ja, "removed_qids": "", "accuracy_a": "",
                "accuracy_b": "", "diff": "", "diff_ci_low": "", "diff_ci_high": "",
                "only_a_correct": "", "only_b_correct": "", "p_value": "",
                "subset": spec.subset, "cell": arm.label(),
                "coverage": covered / len(base_qids) if base_qids else math.nan,
            }
            if s3_abstention == "judge":
                main_ja = sum(final_label_maj.get(arm, {}).get(qid) == "JUSTIFIED_ABSTAIN" for qid in base_qids)
                coverage_row["n_main_set"] = len(base_qids) - main_ja
                coverage_row["n_diff_vs_main"] = covered - coverage_row["n_main_set"]
            output.append(coverage_row)
    return output


def model_comparison_tables(
    runs: Sequence[Mapping[str, object]],
    labels: Mapping[str, QuestionLabels],
    *,
    models: Sequence[str] = ("A", "B"),
    level: float = 0.95,
) -> list[dict[str, object]]:
    """Exploratory paired A/B majority-final-label comparisons per cell."""
    if len(models) != 2:
        raise ValueError("model comparison requires exactly two models")
    final = majority_final_labels(runs)
    systems = ("S0", "S1", "S2", "S3")
    rows: list[dict[str, object]] = []
    for system in systems:
        conditions = (NO_TCOND,) if system == "S0" else ("T0", "T1", "T2")
        for tcond in conditions:
            arm_a, arm_b = Arm(models[0], system, tcond), Arm(models[1], system, tcond)
            if arm_a not in final or arm_b not in final:
                continue
            cell = arm_a.label()
            for subset_name, question_ids in (("all", sorted(labels)), ("temporal", sorted(question_id for question_id, lab in labels.items() if lab.temporal))):
                pairs = [(final[arm_a].get(question_id), final[arm_b].get(question_id)) for question_id in question_ids if question_id in final[arm_a] and question_id in final[arm_b]]
                a_flags = [a == "CORRECT" for a, _ in pairs]
                b_flags = [b == "CORRECT" for _, b in pairs]
                both = sum(a and b for a, b in zip(a_flags, b_flags))
                only_a = sum(a and not b for a, b in zip(a_flags, b_flags))
                only_b = sum(b and not a for a, b in zip(a_flags, b_flags))
                n = len(pairs)
                diff_a_minus_b, lo_a_minus_b, hi_a_minus_b = paired_difference_ci(both, only_a, only_b, n - both - only_a - only_b, level)
                diff, lo, hi = -diff_a_minus_b, -hi_a_minus_b, -lo_a_minus_b
                test = mcnemar(only_a, only_b)
                rows.append({
                    "cell": cell, "subset": subset_name, "n": n,
                    "accuracy_A": (both + only_a) / n if n else math.nan,
                    "accuracy_B": (both + only_b) / n if n else math.nan,
                    "diff_B_minus_A": diff, "diff_ci_low": lo, "diff_ci_high": hi,
                    "only_A_correct": only_a, "only_B_correct": only_b,
                    "p_value": test.p_value,
                })
    return rows


def rq3_explicit_tables(
    runs: Sequence[Mapping[str, object]],
    labels: Mapping[str, QuestionLabels],
    *,
    models: Sequence[str] = ("A", "B"),
    temporal_conditions: Sequence[str] = ("T0", "T1", "T2"),
    systems: Sequence[str] = ("S2", "S3"),
    level: float = 0.95,
) -> list[dict[str, object]]:
    """Exploratory RQ3 comparisons restricted to explicit-temporal questions."""
    if len(models) != 2:
        raise ValueError("RQ3 comparison requires exactly two models")
    final = majority_final_labels(runs)
    explicit_ids = sorted(qid for qid, lab in labels.items() if lab.temporal and lab.temporal_scope == "explicit")
    rows: list[dict[str, object]] = []
    for model in models:
        for system in systems:
            for i, first in enumerate(temporal_conditions):
                for second in temporal_conditions[i + 1:]:
                    arm_a, arm_b = Arm(model, system, first), Arm(model, system, second)
                    if arm_a not in final or arm_b not in final:
                        continue
                    pairs = [(final[arm_a][qid], final[arm_b][qid]) for qid in explicit_ids if qid in final[arm_a] and qid in final[arm_b]]
                    a_flags = [a == "CORRECT" for a, _ in pairs]
                    b_flags = [b == "CORRECT" for _, b in pairs]
                    both = sum(a and b for a, b in zip(a_flags, b_flags))
                    only_a = sum(a and not b for a, b in zip(a_flags, b_flags))
                    only_b = sum(b and not a for a, b in zip(a_flags, b_flags))
                    n = len(pairs)
                    diff, lo, hi = paired_difference_ci(both, only_a, only_b, n - both - only_a - only_b, level)
                    test = mcnemar(only_a, only_b)
                    rows.append({
                        "comparison": f"{model}-RQ3-{system}-{first}vs{second}", "model": model,
                        "arm_a": arm_a.label(), "arm_b": arm_b.label(), "n": n,
                        "accuracy_a": (both + only_a) / n if n else math.nan,
                        "accuracy_b": (both + only_b) / n if n else math.nan,
                        "diff": diff, "diff_ci_low": lo, "diff_ci_high": hi,
                        "only_a_correct": only_a, "only_b_correct": only_b, "p_value": test.p_value,
                    })
    return rows


def s0_temporal_group_tables(
    runs: Sequence[Mapping[str, object]],
    labels: Mapping[str, QuestionLabels],
    *,
    models: Sequence[str] = ("A", "B"),
    level: float = 0.95,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Exploratory held-out S0 accuracy by non-temporal/explicit/current group."""
    if len(models) != 2:
        raise ValueError("S0 temporal-group table requires exactly two models")
    final = majority_final_labels(runs)
    groups = {
        "non-temporal": sorted(qid for qid, lab in labels.items() if not lab.temporal),
        "explicit": sorted(qid for qid, lab in labels.items() if lab.temporal and lab.temporal_scope == "explicit"),
        "current": sorted(qid for qid, lab in labels.items() if lab.temporal and lab.temporal_scope == "current"),
    }
    arm_by_model = {model: Arm(model, "S0", NO_TCOND) for model in models}
    group_rows: list[dict[str, object]] = []
    counts: dict[tuple[str, str], tuple[int, int]] = {}
    for model in models:
        arm = arm_by_model[model]
        for group, group_ids in groups.items():
            correct = sum(final.get(arm, {}).get(qid) == "CORRECT" for qid in group_ids)
            n = len(group_ids)
            lo, hi = wilson_ci(correct, n, level)
            counts[(model, group)] = (correct, n)
            group_rows.append({"model": model, "group": group, "n": n, "n_correct": correct, "accuracy": correct / n if n else math.nan, "wilson_ci_low": lo, "wilson_ci_high": hi})
    comparison_rows: list[dict[str, object]] = []
    pairs = (("non-temporal", "explicit"), ("non-temporal", "current"), ("current", "explicit"))
    raw_p: list[float] = []
    for model in models:
        for group_a, group_b in pairs:
            correct_a, n_a = counts[(model, group_a)]
            correct_b, n_b = counts[(model, group_b)]
            p = fisher_exact_two_sided(correct_a, n_a - correct_a, correct_b, n_b - correct_b)
            raw_p.append(p)
            comparison_rows.append({"model": model, "group_a": group_a, "group_b": group_b, "diff": 100 * (correct_b / n_b - correct_a / n_a), "p_fisher": p, "p_holm": math.nan})
    adjusted, _ = holm(raw_p)
    for row, p_adj in zip(comparison_rows, adjusted):
        row["p_holm"] = p_adj
    return group_rows, comparison_rows
