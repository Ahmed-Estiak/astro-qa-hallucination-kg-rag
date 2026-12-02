"""split freeze: constrained rerandomization at question level.

Inputs are labels only (qid, reasoning_types, temporal, temporal_scope, fact_cluster,
subdomain) — never gold, wording or model outputs. Candidates are seeded random
assignments of individual questions (this overrides an earlier fact-cluster grouping);
candidates that break a hard constraint are rejected; the valid candidate with the
lowest Mahalanobis distance between dev and test indicator means wins (Morgan & Rubin
2012, Annals of Statistics 40(2)); ties go to the lowest seed. Fact-cluster overlap
between dev and test is reported, never enforced. adds (1) a coverage constraint on the dev-vs-test stage (every raw sub-domain has
≥ `min_dev_per_subdomain` questions in dev) and (2) a second, dev-internal
rerandomization: the chosen dev set is re-split into dev-check / dev-tune by its own
seeded shuffles (seeds `inner_seed` … +`n_inner_candidates`−1), with its own hard
constraints and the same 16 indicators (covariance over the dev questions only).
"""
from __future__ import annotations

import csv
import hashlib
import io
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from src.benchmark import SPLITS, parse_multi

REQUIRED_COLUMNS = ("qid", "reasoning_types", "temporal", "temporal_scope", "fact_cluster", "subdomain")
# The six reasoning-type labels (docs/label_definitions.md); Temporal counts once.
RT_LABELS = (
    "Single-Entity Lookup",
    "Comparison",
    "Filtering",
    "List/Ranking",
    "False Premise",
    "Temporal",
)
TEMPORAL_LABEL = "Temporal"
TEMPORAL_SCOPES = ("explicit", "current")
OTHER_SUBDOMAIN = "Other"
OUTPUT_COLUMNS = ("qid", "fact_cluster", "split")
# Any input column whose name contains one of these is refused (no gold in the split).
GOLD_LIKE_TOKENS = ("gold", "alias", "match_rule", "answer", "validity", "provenance", "coverage", "question")

_QID_RE = re.compile(r"^Q([1-9][0-9]*)$")
_TIE_TOLERANCE = 1e-12


class SplitInputError(ValueError):
    """Raised when the split input breaks the input contract."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("Split input invalid:\n- " + "\n- ".join(self.errors))


@dataclass(frozen=True)
class SplitQuestion:
    """One question's labels as used by the split (no text, no gold)."""

    qid: str
    reasoning_types: tuple[str, ...]
    temporal: bool
    temporal_scope: str
    fact_cluster: str
    subdomain: str

    @property
    def number(self) -> int:
        return int(self.qid[1:])


@dataclass(frozen=True)
class SplitSettings:
    """Rerandomization settings from `config.yaml` `split:`."""

    dev_frac: float = 0.30
    dev_check_frac_of_dev: float = 1 / 3
    seed: int = 42
    n_candidates: int = 1000
    dev_frac_tolerance: float = 0.02
    dev_check_tolerance: float = 0.03
    test_temporal_tolerance: float = 0.03
    rt_large_label_min_questions: int = 10
    rt_large_label_min_dev_tune: int = 3
    rt_small_label_min_dev: int = 1
    subdomain_min_questions: int = 5
    # every raw sub-domain needs this many questions in dev.
    min_dev_per_subdomain: int = 1
    # dev-internal rerandomization (dev-check vs dev-tune).
    inner_seed: int = 42
    n_inner_candidates: int = 10000
    inner_rt_min_dev_check: int = 1

    @classmethod
    def from_config(cls, split_cfg: Mapping[str, object]) -> "SplitSettings":
        defaults = cls()
        values = {}
        for name in cls.__dataclass_fields__:
            raw = split_cfg.get(name, getattr(defaults, name))
            values[name] = type(getattr(defaults, name))(raw)
        return cls(**values)


@dataclass
class Candidate:
    """One seeded assignment with its constraint check and balance score."""

    seed: int
    assignments: dict[str, str]
    violations: list[str] = field(default_factory=list)
    score: float | None = None

    @property
    def valid(self) -> bool:
        return not self.violations


@dataclass
class InnerResult:
    """Stage 2: chosen dev-internal candidate (dev-check vs dev-tune)."""

    chosen: Candidate
    n_candidates: int
    n_valid_candidates: int
    rejection_counts: dict[str, int]
    constraint_values: dict[str, object]


@dataclass
class SplitResult:
    """Chosen candidates of both stages plus everything the report and manifest need.

    `chosen` is the stage-1 (dev vs test) candidate with its own shuffle's dev-check;
    `assignments` is the final split: stage-1 dev/test with stage-2 dev-check/dev-tune."""

    questions: list[SplitQuestion]
    settings: SplitSettings
    chosen: Candidate
    n_candidates: int
    n_valid_candidates: int
    rejection_counts: dict[str, int]
    indicator_names: list[str]
    reference_subdomain: str
    constraint_values: dict[str, object]
    inner: InnerResult | None = None

    @property
    def assignments(self) -> dict[str, str]:
        return self.inner.chosen.assignments if self.inner is not None else self.chosen.assignments


# ---------------------------------------------------------------- input


def parse_split_rows(rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str] | None = None) -> list[SplitQuestion]:
    """Validate split-input rows and return them in numeric qid order."""
    errors: list[str] = []
    columns = list(fieldnames) if fieldnames is not None else (list(rows[0].keys()) if rows else [])
    gold_like = [c for c in columns if any(token in c.strip().lower() for token in GOLD_LIKE_TOKENS)]
    if gold_like:
        errors.append(f"gold-like or text columns are not allowed in the split input: {', '.join(gold_like)}")
    missing = [c for c in REQUIRED_COLUMNS if c not in columns]
    if missing:
        errors.append(f"missing required columns: {', '.join(missing)}")
    if errors:
        raise SplitInputError(errors)
    if not rows:
        raise SplitInputError(["split input has no rows"])

    questions: list[SplitQuestion] = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=2):
        qid = str(row.get("qid") or "").strip()
        label = f"row {index} {qid or '?'}"
        if not _QID_RE.fullmatch(qid):
            errors.append(f"{label}: invalid qid; expected Q<number>")
        elif qid in seen:
            errors.append(f"{label}: duplicate qid")
        seen.add(qid)

        try:
            labels = parse_multi(row.get("reasoning_types", ""))
        except ValueError as exc:
            errors.append(f"{label}: reasoning_types {exc}")
            labels = []
        if not labels:
            errors.append(f"{label}: reasoning_types is empty")
        unknown = [item for item in labels if item not in RT_LABELS]
        if unknown:
            errors.append(f"{label}: unknown reasoning-type labels: {', '.join(unknown)}")

        temporal_text = str(row.get("temporal") or "").strip()
        if temporal_text not in ("Yes", "No"):
            errors.append(f"{label}: temporal must be Yes or No")
        temporal = temporal_text == "Yes"
        if temporal_text in ("Yes", "No") and temporal != (TEMPORAL_LABEL in labels):
            errors.append(f"{label}: temporal flag must equal 'Temporal in reasoning_types'")

        scope = str(row.get("temporal_scope") or "").strip()
        if temporal and scope not in TEMPORAL_SCOPES:
            errors.append(f"{label}: temporal_scope must be explicit or current for a Temporal question")
        if temporal_text == "No" and scope:
            errors.append(f"{label}: temporal_scope must be empty for a non-Temporal question")

        cluster = str(row.get("fact_cluster") or "").strip()
        if not cluster:
            errors.append(f"{label}: fact_cluster is empty")
        subdomain = str(row.get("subdomain") or "").strip()
        if not subdomain:
            errors.append(f"{label}: subdomain is empty")

        questions.append(SplitQuestion(qid, tuple(labels), temporal, scope, cluster, subdomain))

    if errors:
        raise SplitInputError(errors)
    return sorted(questions, key=lambda q: q.number)


def load_split_input(path: str | Path) -> list[SplitQuestion]:
    """Read and validate `data/raw/split_input.csv`."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
        return parse_split_rows(rows, reader.fieldnames or [])


# ---------------------------------------------------------------- candidates


def split_sizes(n: int, settings: SplitSettings) -> tuple[int, int]:
    """(n_dev, n_dev_check): round(dev_frac·N) and round(dev_check_frac·n_dev)."""
    n_dev = round(settings.dev_frac * n)
    return n_dev, round(settings.dev_check_frac_of_dev * n_dev)


def candidate_assignment(questions: Sequence[SplitQuestion], seed: int, settings: SplitSettings) -> dict[str, str]:
    """ exact rule: shuffle qids (numeric order) with `random.Random(seed)`;
    first n_dev = dev, of those the first n_dev_check = dev-check, the rest dev-tune."""
    order = [q.qid for q in sorted(questions, key=lambda q: q.number)]
    random.Random(seed).shuffle(order)
    n_dev, n_check = split_sizes(len(order), settings)
    assignments: dict[str, str] = {}
    for position, qid in enumerate(order):
        if position < n_check:
            assignments[qid] = "dev-check"
        elif position < n_dev:
            assignments[qid] = "dev-tune"
        else:
            assignments[qid] = "test"
    return assignments


def is_dev(split: str) -> bool:
    return split in ("dev-tune", "dev-check")


def constraint_values(
    questions: Sequence[SplitQuestion], assignments: Mapping[str, str], settings: SplitSettings
) -> dict[str, object]:
    """Measured values for each hard constraint."""
    n = len(questions)
    dev = [q for q in questions if is_dev(assignments[q.qid])]
    check = [q for q in dev if assignments[q.qid] == "dev-check"]
    tune = [q for q in dev if assignments[q.qid] == "dev-tune"]
    test = [q for q in questions if assignments[q.qid] == "test"]
    totals = Counter(label for q in questions for label in q.reasoning_types)
    tune_counts = Counter(label for q in tune for label in q.reasoning_types)
    dev_counts = Counter(label for q in dev for label in q.reasoning_types)
    overall_temporal = sum(q.temporal for q in questions) / n
    test_temporal = sum(q.temporal for q in test) / len(test) if test else 0.0
    dev_subdomains = Counter(q.subdomain for q in dev)
    subdomain_coverage = {
        subdomain: {"rule": f"dev >= {settings.min_dev_per_subdomain}", "value": dev_subdomains[subdomain],
                    "ok": dev_subdomains[subdomain] >= settings.min_dev_per_subdomain}
        for subdomain in sorted({q.subdomain for q in questions})
    }
    rt_minimums = {}
    for label in RT_LABELS:
        if totals[label] == 0:
            continue
        if totals[label] >= settings.rt_large_label_min_questions:
            rt_minimums[label] = {"rule": f"dev-tune >= {settings.rt_large_label_min_dev_tune}", "value": tune_counts[label],
                                  "ok": tune_counts[label] >= settings.rt_large_label_min_dev_tune}
        else:
            rt_minimums[label] = {"rule": f"dev >= {settings.rt_small_label_min_dev}", "value": dev_counts[label],
                                  "ok": dev_counts[label] >= settings.rt_small_label_min_dev}
    return {
        "dev_share": len(dev) / n,
        "dev_check_share_of_dev": len(check) / len(dev) if dev else 0.0,
        "overall_temporal_share": overall_temporal,
        "test_temporal_share": test_temporal,
        "rt_minimums": rt_minimums,
        "subdomain_coverage": subdomain_coverage,
    }


def constraint_violations(values: Mapping[str, object], settings: SplitSettings) -> list[str]:
    """Names of broken hard constraints; empty list = valid candidate."""
    violations: list[str] = []
    if abs(float(values["dev_share"]) - settings.dev_frac) > settings.dev_frac_tolerance + _TIE_TOLERANCE:
        violations.append("dev_share")
    if abs(float(values["dev_check_share_of_dev"]) - 1 / 3) > settings.dev_check_tolerance + _TIE_TOLERANCE:
        violations.append("dev_check_share")
    if abs(float(values["test_temporal_share"]) - float(values["overall_temporal_share"])) > (
        settings.test_temporal_tolerance + _TIE_TOLERANCE
    ):
        violations.append("test_temporal_share")
    for label, check in values["rt_minimums"].items():  # type: ignore[union-attr]
        if not check["ok"]:
            violations.append(f"rt_min:{label}")
    for subdomain, check in values.get("subdomain_coverage", {}).items():  # type: ignore[union-attr]
        if not check["ok"]:
            violations.append(f"subdomain_min_dev:{subdomain}")
    return violations


# ---------------------------------------------------------------- stage 2


def inner_assignment(
    questions: Sequence[SplitQuestion], dev_qids: Sequence[str], seed: int, settings: SplitSettings
) -> dict[str, str]:
    """ exact rule: shuffle the dev qids (numeric order) with `random.Random(seed)`;
    the first n_dev_check = dev-check, the rest dev-tune; test questions keep "test"."""
    order = sorted(dev_qids, key=lambda qid: int(qid[1:]))
    random.Random(seed).shuffle(order)
    _, n_check = split_sizes(len(questions), settings)
    assignments = {q.qid: "test" for q in questions}
    for position, qid in enumerate(order):
        assignments[qid] = "dev-check" if position < n_check else "dev-tune"
    return assignments


def inner_constraint_values(
    questions: Sequence[SplitQuestion], assignments: Mapping[str, str], settings: SplitSettings
) -> dict[str, object]:
    """Measured values for the dev-internal hard constraints: every RT label
    with ≥ `rt_large_label_min_questions` questions overall has ≥ `rt_large_label_min_dev_tune`
    in dev-tune and ≥ `inner_rt_min_dev_check` in dev-check; every sub-domain with ≥ 2 dev
    questions has ≥ 1 in each part; a sub-domain with exactly 1 dev question is in dev-tune."""
    totals = Counter(label for q in questions for label in q.reasoning_types)
    tune = Counter(label for q in questions if assignments[q.qid] == "dev-tune" for label in q.reasoning_types)
    check = Counter(label for q in questions if assignments[q.qid] == "dev-check" for label in q.reasoning_types)
    rt = {}
    for label in RT_LABELS:
        if totals[label] >= settings.rt_large_label_min_questions:
            rt[label] = {
                "rule": f"dev-tune >= {settings.rt_large_label_min_dev_tune}, dev-check >= {settings.inner_rt_min_dev_check}",
                "dev_tune": tune[label], "dev_check": check[label],
                "ok_tune": tune[label] >= settings.rt_large_label_min_dev_tune,
                "ok_check": check[label] >= settings.inner_rt_min_dev_check,
            }
    sub_tune = Counter(q.subdomain for q in questions if assignments[q.qid] == "dev-tune")
    sub_check = Counter(q.subdomain for q in questions if assignments[q.qid] == "dev-check")
    subdomains = {}
    for subdomain in sorted(set(sub_tune) | set(sub_check)):
        n_dev = sub_tune[subdomain] + sub_check[subdomain]
        if n_dev >= 2:
            rule, ok = "dev-tune >= 1, dev-check >= 1", sub_tune[subdomain] >= 1 and sub_check[subdomain] >= 1
        else:
            rule, ok = "single dev question in dev-tune", sub_tune[subdomain] == 1
        subdomains[subdomain] = {"rule": rule, "dev_tune": sub_tune[subdomain], "dev_check": sub_check[subdomain], "ok": ok}
    return {"rt_minimums": rt, "subdomains": subdomains}


def inner_constraint_violations(values: Mapping[str, object]) -> list[str]:
    """Names of broken dev-internal constraints; empty list = valid inner candidate."""
    violations: list[str] = []
    for label, check in values["rt_minimums"].items():  # type: ignore[union-attr]
        if not check["ok_tune"]:
            violations.append(f"inner_rt_min_dev_tune:{label}")
        if not check["ok_check"]:
            violations.append(f"inner_rt_min_dev_check:{label}")
    for subdomain, check in values["subdomains"].items():  # type: ignore[union-attr]
        if not check["ok"]:
            kind = "both_parts" if check["dev_tune"] + check["dev_check"] >= 2 else "single_in_tune"
            violations.append(f"inner_subdomain_{kind}:{subdomain}")
    return violations


def rerandomize_inner(
    questions: Sequence[SplitQuestion], outer: Mapping[str, str], x: np.ndarray, settings: SplitSettings
) -> InnerResult:
    """Stage 2: seeds inner_seed … inner_seed+n_inner_candidates−1 over the frozen
    dev set; M = dev-check vs dev-tune with covariance over the dev questions (`pinv`);
    min M, tie → lowest seed. Raises ValueError if no inner candidate is valid."""
    dev_index = [i for i, q in enumerate(questions) if is_dev(outer[q.qid])]
    dev_qids = [questions[i].qid for i in dev_index]
    x_dev = x[dev_index]
    s_pinv = np.linalg.pinv(np.atleast_2d(np.cov(x_dev, rowvar=False)))
    best: Candidate | None = None
    n_valid = 0
    rejections: Counter[str] = Counter()
    for seed in range(settings.inner_seed, settings.inner_seed + settings.n_inner_candidates):
        assignments = inner_assignment(questions, dev_qids, seed, settings)
        candidate = Candidate(seed, assignments)
        candidate.violations = inner_constraint_violations(inner_constraint_values(questions, assignments, settings))
        if not candidate.valid:
            rejections.update(candidate.violations)
            continue
        n_valid += 1
        check_mask = np.array([assignments[qid] == "dev-check" for qid in dev_qids])
        candidate.score = mahalanobis_score(x_dev, check_mask, s_pinv)
        if best is None or candidate.score < best.score - _TIE_TOLERANCE:  # type: ignore[operator]
            best = candidate
    if best is None:
        raise ValueError(
            f"No valid dev-internal candidate among {settings.n_inner_candidates} inner seeds; "
            f"rejections: {dict(sorted(rejections.items()))}"
        )
    return InnerResult(
        chosen=best,
        n_candidates=settings.n_inner_candidates,
        n_valid_candidates=n_valid,
        rejection_counts=dict(sorted(rejections.items())),
        constraint_values=inner_constraint_values(questions, best.assignments, settings),
    )


# ---------------------------------------------------------------- Mahalanobis


def pooled_subdomains(questions: Sequence[SplitQuestion], settings: SplitSettings) -> dict[str, str]:
    """qid -> sub-domain, with sub-domains of < `subdomain_min_questions` pooled as Other."""
    counts = Counter(q.subdomain for q in questions)
    return {
        q.qid: q.subdomain if counts[q.subdomain] >= settings.subdomain_min_questions else OTHER_SUBDOMAIN
        for q in questions
    }


def indicator_matrix(
    questions: Sequence[SplitQuestion], settings: SplitSettings
) -> tuple[np.ndarray, list[str], str]:
    """0/1 indicators per question: the RT labels present (Temporal once),
    temporal_scope=current, and pooled sub-domains minus one reference (the most
    frequent; alphabetical on ties). Returns (X, column names, reference sub-domain)."""
    present_labels = [label for label in RT_LABELS if any(label in q.reasoning_types for q in questions)]
    pooled = pooled_subdomains(questions, settings)
    sub_counts = Counter(pooled.values())
    reference = sorted(sub_counts, key=lambda s: (-sub_counts[s], s))[0]
    subdomains = sorted(s for s in sub_counts if s != reference)
    names = [f"RT={label}" for label in present_labels] + ["scope=current"] + [f"subdomain={s}" for s in subdomains]
    rows = []
    for q in questions:
        row = [1.0 if label in q.reasoning_types else 0.0 for label in present_labels]
        row.append(1.0 if q.temporal_scope == "current" else 0.0)
        row.extend(1.0 if pooled[q.qid] == s else 0.0 for s in subdomains)
        rows.append(row)
    return np.asarray(rows, dtype=float), names, reference


def mahalanobis_score(x: np.ndarray, dev_mask: np.ndarray, s_pinv: np.ndarray) -> float:
    """M = dᵀ·[(1/n_dev + 1/n_test)·S]⁻¹·d, d = mean(dev) − mean(test) (Morgan & Rubin 2012).
    Stage 2 calls it with the dev rows only and mask = dev-check."""
    n_dev = int(dev_mask.sum())
    n_test = int((~dev_mask).sum())
    d = x[dev_mask].mean(axis=0) - x[~dev_mask].mean(axis=0)
    return float(d @ s_pinv @ d) / (1.0 / n_dev + 1.0 / n_test)


# ---------------------------------------------------------------- rerandomization


def rerandomize(questions: Sequence[SplitQuestion], settings: SplitSettings) -> SplitResult:
    """Stage 1: evaluate seeds seed … seed+n_candidates−1; keep the valid minimum-M
    candidate (tie → lowest seed); stage 2 then re-splits its dev set.
    Raises ValueError if either stage has no valid candidate (never relaxes)."""
    ordered = sorted(questions, key=lambda q: q.number)
    x, names, reference = indicator_matrix(ordered, settings)
    covariance = np.atleast_2d(np.cov(x, rowvar=False))
    s_pinv = np.linalg.pinv(covariance)
    qids = [q.qid for q in ordered]

    best: Candidate | None = None
    n_valid = 0
    rejections: Counter[str] = Counter()
    for seed in range(settings.seed, settings.seed + settings.n_candidates):
        assignments = candidate_assignment(ordered, seed, settings)
        candidate = Candidate(seed, assignments)
        candidate.violations = constraint_violations(constraint_values(ordered, assignments, settings), settings)
        if not candidate.valid:
            rejections.update(candidate.violations)
            continue
        n_valid += 1
        dev_mask = np.array([is_dev(assignments[qid]) for qid in qids])
        candidate.score = mahalanobis_score(x, dev_mask, s_pinv)
        # Seeds rise, so a later candidate wins only when strictly better (tie → lowest seed).
        if best is None or candidate.score < best.score - _TIE_TOLERANCE:  # type: ignore[operator]
            best = candidate
    if best is None:
        raise ValueError(
            f"No valid candidate among {settings.n_candidates} seeds; rejections: {dict(sorted(rejections.items()))}"
        )
    inner = rerandomize_inner(ordered, best.assignments, x, settings)
    return SplitResult(
        questions=ordered,
        settings=settings,
        chosen=best,
        n_candidates=settings.n_candidates,
        n_valid_candidates=n_valid,
        rejection_counts=dict(sorted(rejections.items())),
        indicator_names=names,
        reference_subdomain=reference,
        constraint_values=constraint_values(ordered, inner.chosen.assignments, settings),
        inner=inner,
    )


# ---------------------------------------------------------------- outputs


def cluster_overlap(questions: Sequence[SplitQuestion], assignments: Mapping[str, str]) -> tuple[int, list[str]]:
    """(test questions whose fact_cluster also has a dev question, those clusters) — report only."""
    dev_clusters = {q.fact_cluster for q in questions if is_dev(assignments[q.qid])}
    overlapping = [q for q in questions if assignments[q.qid] == "test" and q.fact_cluster in dev_clusters]
    return len(overlapping), sorted({q.fact_cluster for q in overlapping})


def assignments_csv(questions: Sequence[SplitQuestion], assignments: Mapping[str, str]) -> str:
    """`qid,fact_cluster,split` in numeric qid order, LF line endings."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(OUTPUT_COLUMNS)
    for q in sorted(questions, key=lambda item: item.number):
        writer.writerow((q.qid, q.fact_cluster, assignments[q.qid]))
    return buffer.getvalue()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f} %" if whole else "–"


def _count_table(title: str, keys: Sequence[str], groups: Mapping[str, Sequence[SplitQuestion]], has) -> list[str]:
    columns = ("all", *SPLITS, "dev")
    lines = [f"### {title}", "", "| | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for key in keys:
        cells = []
        for column in columns:
            subset = groups[column]
            count = sum(1 for q in subset if has(q, key))
            cells.append(f"{count} ({_pct(count, len(subset))})")
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def render_report(result: SplitResult, input_sha256: str, output_sha256: str) -> str:
    """Markdown split report (both stages, constraints, counts per split, indicator shares, overlap)."""
    questions = result.questions
    assignments = result.assignments
    settings = result.settings
    groups: dict[str, list[SplitQuestion]] = {"all": list(questions)}
    for split in SPLITS:
        groups[split] = [q for q in questions if assignments[q.qid] == split]
    groups["dev"] = groups["dev-tune"] + groups["dev-check"]
    n = len(questions)
    values = result.constraint_values
    n_dev, n_check = split_sizes(n, settings)

    lines = [
        "# split report",
        "",
        "Question-level constrained rerandomization; balance = Mahalanobis distance (Morgan & Rubin 2012).",
        "Generated by `scripts/freeze_split.py` from labels only (no gold, no question text).",
        "",
        f"- Input sha256: `{input_sha256}`",
        f"- Output (`split_assignments.csv`) sha256: `{output_sha256}`",
        f"- Questions: {n}; fact clusters: {len({q.fact_cluster for q in questions})}",
        f"- Indicators ({len(result.indicator_names)}): {', '.join(result.indicator_names)}; "
        f"reference sub-domain (dropped): {result.reference_subdomain}",
        "",
        "## Stage 1 — dev vs test",
        "",
        f"- Seeds: {settings.seed}…{settings.seed + result.n_candidates - 1} ({result.n_candidates} candidates)",
        f"- n_valid_candidates: {result.n_valid_candidates}",
        f"- Rejections by constraint (a candidate can break several): {result.rejection_counts or 'none'}",
        f"- **Chosen outer seed: {result.chosen.seed}**; Mahalanobis M (dev vs test) = {result.chosen.score:.6f}",
        "",
    ]
    if result.inner is not None:
        inner = result.inner
        lines += [
            "## Stage 2 — dev-check vs dev-tune inside dev",
            "",
            f"- Inner seeds: {settings.inner_seed}…{settings.inner_seed + inner.n_candidates - 1} ({inner.n_candidates} candidates)",
            f"- n_valid_candidates: {inner.n_valid_candidates}",
            f"- Rejections by constraint (a candidate can break several): {inner.rejection_counts or 'none'}",
            f"- **Chosen inner seed: {inner.chosen.seed}**; Mahalanobis M (dev-check vs dev-tune, covariance over dev) = "
            f"{inner.chosen.score:.6f}",
            "",
            "| Constraint | Rule | dev-tune | dev-check | OK |",
            "|---|---|---|---|---|",
        ]
        for label, check in inner.constraint_values["rt_minimums"].items():  # type: ignore[union-attr]
            ok = check["ok_tune"] and check["ok_check"]
            lines.append(f"| RT: {label} | {check['rule']} | {check['dev_tune']} | {check['dev_check']} | {'yes' if ok else 'NO'} |")
        for subdomain, check in inner.constraint_values["subdomains"].items():  # type: ignore[union-attr]
            lines.append(
                f"| sub-domain: {subdomain} | {check['rule']} | {check['dev_tune']} | {check['dev_check']} | "
                f"{'yes' if check['ok'] else 'NO'} |"
            )
        lines.append("")
    lines += [
        "## Hard constraints (final split)",
        "",
        "| Constraint | Rule | Value | OK |",
        "|---|---|---|---|",
        f"| dev share | {settings.dev_frac:.0%} ± {settings.dev_frac_tolerance * 100:.0f} pp | "
        f"{float(values['dev_share']) * 100:.2f} % | yes |",
        f"| dev-check share of dev | 1/3 ± {settings.dev_check_tolerance * 100:.0f} pp | "
        f"{float(values['dev_check_share_of_dev']) * 100:.2f} % | yes |",
        f"| test temporal share | overall {float(values['overall_temporal_share']) * 100:.2f} % ± "
        f"{settings.test_temporal_tolerance * 100:.0f} pp | {float(values['test_temporal_share']) * 100:.2f} % | yes |",
    ]
    for label, check in values["rt_minimums"].items():  # type: ignore[union-attr]
        lines.append(f"| RT minimum: {label} | {check['rule']} | {check['value']} | {'yes' if check['ok'] else 'NO'} |")
    for subdomain, check in values["subdomain_coverage"].items():  # type: ignore[union-attr]
        lines.append(
            f"| sub-domain coverage: {subdomain} | {check['rule']} | {check['value']} | {'yes' if check['ok'] else 'NO'} |"
        )
    lines += [
        "",
        "## Target vs actual fractions",
        "",
        "| Split | Target | Actual |",
        "|---|---|---|",
        f"| dev-tune | {(n_dev - n_check) / n * 100:.2f} % ({n_dev - n_check}) | {_pct(len(groups['dev-tune']), n)} ({len(groups['dev-tune'])}) |",
        f"| dev-check | {n_check / n * 100:.2f} % ({n_check}) | {_pct(len(groups['dev-check']), n)} ({len(groups['dev-check'])}) |",
        f"| test | {(n - n_dev) / n * 100:.2f} % ({n - n_dev}) | {_pct(len(groups['test']), n)} ({len(groups['test'])}) |",
        "",
        "## Counts per split",
        "",
        "Cells: count (share of the column's questions). `dev` = dev-tune + dev-check.",
        "",
        "| | " + " | ".join(("all", *SPLITS, "dev")) + " |",
        "|---|" + "---|" * 5,
        "| questions | " + " | ".join(str(len(groups[c])) for c in ("all", *SPLITS, "dev")) + " |",
        "",
    ]
    labels = [label for label in RT_LABELS if any(label in q.reasoning_types for q in questions)]
    lines += _count_table("By reasoning type (multi-label)", labels, groups, lambda q, k: k in q.reasoning_types)
    lines += _count_table("By temporal flag", ["Yes", "No"], groups, lambda q, k: q.temporal == (k == "Yes"))
    lines += _count_table(
        "By temporal_scope", ["explicit", "current", "(empty)"], groups,
        lambda q, k: q.temporal_scope == ("" if k == "(empty)" else k),
    )
    sub_counts = Counter(q.subdomain for q in questions)
    raw_subdomains = sorted(sub_counts, key=lambda s: (-sub_counts[s], s))
    lines += _count_table("By sub-domain", raw_subdomains, groups, lambda q, k: q.subdomain == k)

    pooled = pooled_subdomains(questions, settings)
    x, names, _ = indicator_matrix(questions, settings)
    dev_mask = np.array([is_dev(assignments[q.qid]) for q in questions])
    lines += [
        "## Balance indicators (dev vs test share)",
        "",
        f"Sub-domains with < {settings.subdomain_min_questions} questions pooled as Other: "
        f"{', '.join(sorted(s for s in sub_counts if pooled_count_is_other(s, pooled, questions))) or 'none'}.",
        "",
        "| Indicator | all | dev | test | dev − test (pp) |",
        "|---|---|---|---|---|",
    ]
    for column, name in enumerate(names):
        overall = x[:, column].mean()
        dev_share = x[dev_mask, column].mean()
        test_share = x[~dev_mask, column].mean()
        lines.append(
            f"| {name} | {overall * 100:.1f} % | {dev_share * 100:.1f} % | {test_share * 100:.1f} % | "
            f"{(dev_share - test_share) * 100:+.1f} |"
        )
    ref = result.reference_subdomain
    ref_all = sum(1 for q in questions if pooled[q.qid] == ref)
    ref_dev = sum(1 for q in groups["dev"] if pooled[q.qid] == ref)
    ref_test = sum(1 for q in groups["test"] if pooled[q.qid] == ref)
    lines.append(
        f"| subdomain={ref} (reference, not in M) | {_pct(ref_all, n)} | {_pct(ref_dev, len(groups['dev']))} | "
        f"{_pct(ref_test, len(groups['test']))} | "
        f"{(ref_dev / len(groups['dev']) - ref_test / len(groups['test'])) * 100:+.1f} |"
    )

    overlap_count, overlap_clusters = cluster_overlap(questions, assignments)
    lines += [
        "",
        "## Fact-cluster overlap (reported, not enforced)",
        "",
        f"- Test questions whose fact_cluster also has a dev question: **{overlap_count}** of {len(groups['test'])}",
        f"- Test questions with no dev cluster-mate: {len(groups['test']) - overlap_count}",
        f"- Overlapping clusters ({len(overlap_clusters)}): {', '.join(overlap_clusters) or 'none'}",
        "",
    ]
    return "\n".join(lines)


def pooled_count_is_other(subdomain: str, pooled: Mapping[str, str], questions: Sequence[SplitQuestion]) -> bool:
    """True when this raw sub-domain was pooled into Other."""
    return any(q.subdomain == subdomain and pooled[q.qid] == OTHER_SUBDOMAIN for q in questions)
