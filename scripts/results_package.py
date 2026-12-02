"""results package: tables (CSV + LaTeX), figures (matplotlib) and README in `results/`.

Inputs (all from config.yaml unless overridden): the final scored runs after the MANUAL
review import (paths.scored_runs_final) and the benchmark labels (paths.questions; only
qid/split/reasoning_types/temporal/temporal_scope|date_mentioned/subdomain are used).
Deterministic: same inputs → byte-identical tables; no timestamps are written.

  python scripts/results_package.py                 # test split, confirmatory + descriptive
  python scripts/results_package.py --split dev-check --out results/dev_check   # descriptive only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.outcomes import RESOLVED_OUTCOMES  # noqa: E402
from src.analysis.outcomes import d191_final_label, normalize_final_label  # noqa: E402
from src.analysis.stats import (  # noqa: E402
    HELD_OUT_SPLITS,
    TEST_SPLIT,
    arm_summaries,
    confirmatory_analysis,
    coverage_conditioned_per_question,
    coverage_conditioned_summary,
    confirmatory_specs,
    descriptive_by_label,
    d189_test_only_sensitivity,
    exploratory_specs,
    load_labels,
    labels_from_rows,
    majorities,
    run_comparisons,
    evidence_delivered_sensitivity,
    majority_final_labels,
    s3_judge_final_labels,
    model_comparison_tables,
    rq3_explicit_tables,
    explicit_s0_vs_t0_tables,
    run_level_vs_s0_tables,
    run_level_s0_crosstab,
    s0_temporal_group_tables,
    s3_manual_grid,
    s3_manual_majority_grid,
    s3_manual_summary,
)
from src.config import load_config  # noqa: E402

OUTCOME_NAMES = {
    "grounded_correct": "Grounded Correct",
    "pure_faithfulness": "Pure Faithfulness",
    "pure_factuality": "Pure Factuality",
    "dual": "Dual",
    "abstain": "Abstain",
    "correct_no_evidence": "Correct (no evidence)",
    "incorrect_no_evidence": "Incorrect (no evidence)",
}
S3_TEST_FACT_COVERED_DEFAULT = ROOT / "data" / "audit" / "s3_test_fact_covered_decisions.csv"
SET_SPLITS = {
    "heldout": HELD_OUT_SPLITS,
    "test": (TEST_SPLIT,),
    "dev-check": ("dev-check",),
    "dev-tune": ("dev-tune",),
}
SET_STATUS = {
    "heldout": "MAIN RESULTS — confirmatory",
    "test": "Inspection only — test split alone, not confirmatory",
    "dev-check": "Inspection only — dev-check alone, not confirmatory; very small n",
    "dev-tune": "Inspection only — dev-tune was used for tuning; accuracy is optimistic",
}
LABEL_COLUMNS = ("CORRECT", "INCORRECT", "JUSTIFIED_ABSTAIN")
OUTCOME_ALIASES = {
    "GROUNDED_CORRECT": "grounded_correct", "PURE_FAITHFULNESS_HALLUCINATION": "pure_faithfulness",
    "PURE_FACTUALITY_HALLUCINATION": "pure_factuality", "DUAL_HALLUCINATION": "dual",
    "JUSTIFIED_ABSTAIN": "abstain", "UNJUSTIFIED_ABSTAIN": "unjustified_abstain",
    "CORRECT_NO_EVIDENCE": "correct_no_evidence", "INCORRECT_NO_EVIDENCE": "incorrect_no_evidence",
}
# Reference categorical palette (fixed order, light mode) and chart ink.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"


def read_runs(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return ingest_review_rows(list(csv.DictReader(handle)))


def load_labels_with_temporal_scope(labels_path: Path, split_input_path: Path) -> dict[str, object]:
    """Load frozen question labels and join explicit/current scope by QID.

    ``data/questions.csv`` intentionally has no scope column.  The split-input
    snapshot is the authoritative source for this descriptive field.
    """
    with labels_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with split_input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        scope_rows = list(csv.DictReader(handle))
    scopes: dict[str, str] = {}
    for row in scope_rows:
        qid = str(row.get("qid", "")).strip()
        scope = str(row.get("temporal_scope", "")).strip().lower()
        if qid and scope:
            if qid in scopes and scopes[qid] != scope:
                raise ValueError(f"conflicting temporal_scope for {qid}: {scopes[qid]!r} vs {scope!r}")
            scopes[qid] = scope
    for row in rows:
        temporal = str(row.get("temporal", "")).strip().lower() in {"true", "yes", "1"}
        if temporal:
            qid = str(row.get("qid", "")).strip()
            scope = scopes.get(qid, "")
            if scope not in {"explicit", "current"}:
                raise ValueError(f"Temporal question {qid} has no valid temporal_scope in split_input.csv")
            row["temporal_scope"] = scope
    return labels_from_rows(rows)


def ingest_review_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, str]]:
    """Apply when an ingested row carries review and DeepEval fields.

    Ordinary scored-run CSVs do not contain these workbook fields and pass
    through unchanged.  When present, S1/S2 abstention rows use only the
    DeepEval binary label; missing/invalid labels fail closed.
    """
    out: list[dict[str, str]] = []
    for row in rows:
        item = {str(k): "" if v is None else str(v) for k, v in row.items()}
        system = item.get("system", item.get("System", ""))
        answer = item.get("answer", item.get("LLM Answer", ""))
        binary = next((item.get(key, "") for key in ("deepeval_binary", "deep_eval_binary", "DeepEval Binary", "Binary Label") if key in item), None)
        fact = next((item.get(key, "") for key in ("fact_covered", "Fact Covered") if key in item), None)
        human_key = next((key for key in ("final_label", "human_final_label", "Human Final Label", "Final Label") if key in item), None)
        if human_key is None or not item.get(human_key, "").strip():
            raise ValueError(f" requires a nonblank Human Final Label for {system}; got {item.get(human_key, '')!r}")
        effective = d191_final_label(system, answer, item[human_key], binary, fact)
        item["final_label"] = effective
        out.append(item)
    return out


def read_reviewed_s3_coverage(path: Path, *, strict_test_decisions: bool = False) -> tuple[dict[tuple[str, str, str, str], str], list[dict[str, object]]]:
    """Read reviewed S3 Fact Covered values, collapsing repeated rows per question.

    A question is usable only when its nonblank reviewed values agree across
    repeats. Conflicting or blank groups are excluded rather than guessed.
    """
    grouped: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    missing_decisions: list[str] = []
    invalid_values: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            decision = str(row.get("my_decision", "")).strip().lower()
            prefill = str(row.get("prefill", row.get("fact_covered", ""))).strip().lower()
            review_required = str(row.get("review_required", "")).strip().lower()
            qid = str(row.get("qid", "")).strip()
            tcond = str(row.get("tcond", "")).strip()
            system = str(row.get("system", "S3")).strip() or "S3"
            models = [str(row.get("model", "")).strip()] if str(row.get("model", "")).strip() else ["Gemini", "GPT"]
            if strict_test_decisions:
                if review_required == "yes":
                    if decision not in {"yes", "no"}:
                        missing_decisions.append(f"{qid}/{tcond}: my_decision={decision or '<blank>'}")
                        continue
                    value = decision
                elif review_required == "no":
                    if prefill != "yes":
                        invalid_values.append(f"{qid}/{tcond}: review_required=no but prefill={prefill or '<blank>'}")
                        continue
                    value = "yes"
                else:
                    invalid_values.append(f"{qid}/{tcond}: invalid review_required={review_required or '<blank>'}")
                    continue
                if value == "partial":
                    invalid_values.append(f"{qid}/{tcond}: partial is not allowed in final analysis")
                    continue
            else:
                value = decision if decision in {"yes", "partial", "no"} else prefill
            for model in models:
                key = (model, system, tcond, qid)
                if all(key):
                    grouped[key]  # retain an all-blank group for the exclusion audit
                    if value in {"yes", "partial", "no"}:
                        grouped[key].add(value)
    if strict_test_decisions and missing_decisions:
        raise ValueError("S3 Fact Covered decisions missing for review_required=yes:\n" + "\n".join(sorted(missing_decisions)))
    if strict_test_decisions and invalid_values:
        raise ValueError("Invalid S3 test Fact Covered decisions:\n" + "\n".join(sorted(invalid_values)))
    usable = {key: next(iter(values)) for key, values in grouped.items() if len(values) == 1}
    exclusions: list[dict[str, object]] = []
    for (model, system, tcond, qid), values in sorted(grouped.items()):
        if not values:
            exclusions.append({"model": model, "system": system, "tcond": tcond, "cell": f"{system}-{tcond}", "reason": "blank", "qid": qid})
        elif len(values) > 1:
            exclusions.append({"model": model, "system": system, "tcond": tcond, "cell": f"{system}-{tcond}", "reason": "conflicting", "qid": qid})
    return usable, exclusions


def load_s3_test_fact_covered(path: Path | None = None, *, tcond: str | None = None) -> dict[str, str]:
    """Return the strict compact S3-test Fact Covered source by QID.

    The compact decisions CSV is shared by results ingestion, ``cell_summary``
    and the consolidated workbook aid. ``partial`` is never returned.
    """
    source = path or S3_TEST_FACT_COVERED_DEFAULT
    reviewed, _ = read_reviewed_s3_coverage(source, strict_test_decisions=True)
    values: dict[str, set[str]] = defaultdict(set)
    for (model, system, condition, qid), value in reviewed.items():
        if system.upper() == "S3" and (tcond is None or condition.upper() == tcond.upper()):
            values[qid].add(value)
    conflicts = sorted(qid for qid, vals in values.items() if len(vals) != 1 or next(iter(vals)) not in {"yes", "no"})
    if conflicts:
        raise ValueError(f"Conflicting or unresolved S3 test Fact Covered values: {conflicts[:20]}")
    return {qid: next(iter(vals)) for qid, vals in values.items()}


def require_complete_s3_coverage(
    reviewed: Mapping[tuple[str, str, str, str], str],
    labels: Mapping[str, object],
    *,
    tconds: Sequence[str] = ("T0", "T1", "T2"),
    splits: Sequence[str] = ("test",),
) -> None:
    """Fail closed unless every S3 test QID × T cell has a resolved value."""
    models = sorted({str(key[0]) for key in reviewed if str(key[1]).upper() == "S3"}) or ["A", "B"]
    expected = {(model, "S3", tcond, qid) for model in models for tcond in tconds for qid, lab in labels.items() if getattr(lab, "split", "") in set(splits)}
    missing = sorted(key for key in expected if key not in reviewed or reviewed[key] not in {"yes", "partial", "no"})
    if missing:
        raise ValueError(f"S3 Fact Covered review is incomplete: {len(missing)} missing/undecided cells; first={missing[:10]}")


def reviewed_s3_from_runs(runs: Sequence[Mapping[str, object]]) -> tuple[dict[tuple[str, str, str, str], str], list[dict[str, str]]]:
    """Build the read-only S3 coverage view for dev-tune from scored runs."""
    values: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    rows: list[dict[str, str]] = []
    for row in runs:
        if str(row.get("system", "")).upper() != "S3":
            continue
        value = str(row.get("fact_covered", "")).strip().lower()
        if value not in {"yes", "no"}:
            raise ValueError(f"S3 dev-tune Fact Covered must be yes/no: {row.get('qid')}/{row.get('tcond')}")
        model = str(row.get("model", "")).strip()
        key = (model, "S3", str(row.get("tcond", "")).strip(), str(row.get("qid", "")).strip())
        values[key].add(value)
        rows.append({**{str(k): "" if v is None else str(v) for k, v in row.items()}, "my_decision": value, "prefill": value, "review_required": "no"})
    conflicts = sorted(key for key, vals in values.items() if len(vals) != 1)
    if conflicts:
        raise ValueError(f"S3 dev-tune Fact Covered conflicts: {conflicts[:20]}")
    return {key: next(iter(vals)) for key, vals in values.items()}, rows


def read_reviewed_s3_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def s3_fact_coverage_exclusion_summary(exclusions: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in exclusions:
        key = (str(row["model"]), str(row["system"]), str(row["tcond"]), str(row["cell"]))
        grouped[key][str(row["reason"])].append(str(row["qid"]))
    rows: list[dict[str, object]] = []
    for (model, system, tcond, cell), reasons in sorted(grouped.items()):
        rows.append({
            "model": model, "system": system, "tcond": tcond, "cell": cell,
            "blank_n": len(reasons.get("blank", [])),
            "blank_qids": "|".join(sorted(reasons.get("blank", []))),
            "conflicting_n": len(reasons.get("conflicting", [])),
            "conflicting_qids": "|".join(sorted(reasons.get("conflicting", []))),
        })
    return rows


def s3_fact_coverage_accuracy(
    maj: Mapping[object, Mapping[str, object]],
    reviewed: Mapping[tuple[str, str, str, str], str],
) -> list[dict[str, object]]:
    """Per S3 cell and reviewed Fact Covered group, with majority-correct rate."""
    grouped: dict[tuple[str, str, str], dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for arm, per_q in maj.items():
        if getattr(arm, "system", "") != "S3":
            continue
        for qid, result in per_q.items():
            value = reviewed.get((arm.model, arm.system, arm.tcond, qid))
            if value in {"yes", "partial", "no"} and result.correct is not None:
                grouped[(arm.model, arm.tcond, value)][qid].append(bool(result.correct))
    rows: list[dict[str, object]] = []
    for (model, tcond, value), qids in sorted(grouped.items()):
        flags = [flag for values in qids.values() for flag in values]
        n = len(flags)
        k = sum(flags)
        rows.append({"model": model, "system": "S3", "tcond": tcond, "arm": f"S3-{tcond}", "fact_covered": value, "n": n, "n_correct": k, "majority_correct_rate": k / n if n else math.nan})
    return rows


def _outcome_code(value: object) -> str:
    text = str(value or "").strip()
    return OUTCOME_ALIASES.get(text.upper(), text.lower())


def run_level_summary(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Descriptive run-level labels and outcome grids, with S3 grids separated."""
    grouped: dict[tuple[str, str, str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        system = str(row.get("system", "")).strip()
        grid_names = ("deepeval", "manual") if system.upper() == "S3" else ("effective",)
        for grid in grid_names:
            grouped[(str(row.get("model", "")), system, str(row.get("tcond", "")), grid)].append(row)
    out: list[dict[str, object]] = []
    for (model, system, tcond, grid), group in sorted(grouped.items()):
        n = len(group)
        labels = Counter(normalize_final_label(row.get("final_label", "")) for row in group)
        outcome_values = [row.get("manual_outcome", "") if grid == "manual" else row.get("outcome", "") for row in group]
        outcomes = Counter(_outcome_code(value) for value in outcome_values)
        row: dict[str, object] = {"grid": grid, "model": model, "system": system, "tcond": tcond, "arm": system if system == "S0" else f"{system}-{tcond}", "n": n}
        for label in LABEL_COLUMNS:
            row[f"n_label_{label.lower()}"] = labels[label]
            row[f"pct_label_{label.lower()}"] = labels[label] / n if n else math.nan
        for outcome in RESOLVED_OUTCOMES:
            row[f"n_{outcome}"] = outcomes[outcome]
            row[f"pct_{outcome}"] = outcomes[outcome] / n if n else math.nan
        faith = sum(outcomes[name] for name in ("pure_faithfulness", "dual"))
        factual = sum(outcomes[name] for name in ("pure_factuality", "dual"))
        row["n_faithfulness_hallucination"] = faith
        row["pct_faithfulness_hallucination"] = faith / n if n else math.nan
        row["n_factuality_hallucination"] = factual
        row["pct_factuality_hallucination"] = factual / n if n else math.nan
        out.append(row)
    return out


def s3_deepeval_manual_agreement(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """S3 DeepEval support versus the manual support rule (Fact Covered + correctness), excluding abstention rows."""
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        if str(row.get("system", "")).upper() != "S3":
            continue
        if normalize_final_label(row.get("human_final_label", row.get("final_label", ""))) == "JUSTIFIED_ABSTAIN":
            continue
        verdict = str(row.get("deepeval_binary", "")).strip().upper()
        fact = str(row.get("fact_covered", "")).strip().lower()
        if verdict not in {"PASS", "FAIL"} or fact not in {"yes", "no"}:
            raise ValueError(f"S3 agreement requires DeepEval PASS/FAIL and Fact Covered yes/no: {row.get('qid')}")
        model = str(row.get("model", ""))
        # Manual support by the rule of thesis Table 4.1: supported only when the
        # sent facts are sufficient AND the answer is correct; an incorrect answer is unsupported.
        correct = normalize_final_label(row.get("human_final_label", row.get("final_label", ""))) == "CORRECT"
        supported = fact == "yes" and correct
        grouped[model][f"{verdict.lower()}_{'supported' if supported else 'unsupported'}"] += 1
    out: list[dict[str, object]] = []
    for model, counts in sorted(grouped.items()):
        ps = counts["pass_supported"]
        pu = counts["pass_unsupported"]
        fs = counts["fail_supported"]
        fu = counts["fail_unsupported"]
        n = ps + pu + fs + fu
        agreement = (ps + fu) / n if n else math.nan
        expected = (((ps + pu) * (ps + fs)) + ((fs + fu) * (pu + fu))) / (n * n) if n else math.nan
        kappa = (agreement - expected) / (1 - expected) if n and expected != 1 else math.nan
        out.append({"model": model, "n": n, "pass_supported": ps, "pass_unsupported": pu, "fail_supported": fs, "fail_unsupported": fu, "agreement_pct": agreement, "cohen_kappa": kappa})
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4f}"
    return str(value)


def write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: _fmt(v) for k, v in row.items()} for row in rows)


def _tex(text: object) -> str:
    out = str(text)
    for char, repl in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$")):
        out = out.replace(char, repl)
    return out


def write_latex(rows: Sequence[Mapping[str, object]], columns: Sequence[str], path: Path, caption: str) -> None:
    """A plain booktabs table of the selected columns (floats to 3 decimals)."""
    def cell(value: object) -> str:
        if isinstance(value, float):
            return "--" if math.isnan(value) else f"{value:.3f}"
        if isinstance(value, bool):
            return "yes" if value else "no"
        return _tex(value)

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        rf"\caption{{{_tex(caption)}}}",
        r"\begin{tabular}{" + "l" * len(columns) + "}",
        r"\toprule",
        " & ".join(_tex(c) for c in columns) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(cell(row.get(c, "")) for c in columns) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def cross_model_agreement(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Do the two models agree in direction and significance on each confirmatory comparison?"""
    by_name: dict[str, dict[str, Mapping[str, object]]] = defaultdict(dict)
    for row in rows:
        by_name[str(row["comparison"]).split("-", 1)[1]][str(row["model"])] = row
    out = []
    for name, per_model in sorted(by_name.items()):
        models = sorted(per_model)
        signs = {m: (0 if per_model[m]["diff"] == 0 else (1 if per_model[m]["diff"] > 0 else -1)) for m in models}
        rejects = {m: bool(per_model[m]["reject_h0"]) for m in models}
        out.append({
            "comparison": name,
            "models": "|".join(models),
            "same_direction": len(set(signs.values())) == 1,
            "same_decision": len(set(rejects.values())) == 1,
            **{f"diff_{m}": per_model[m]["diff"] for m in models},
            **{f"reject_{m}": rejects[m] for m in models},
        })
    return out


def _style(plt) -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK, "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "svg.hashsalt": "astro-qa", "pdf.fonttype": 42,
    })


def _save(fig, path_stem: Path) -> None:
    fig.savefig(path_stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    fig.savefig(path_stem.with_suffix(".png"), dpi=200, metadata={"Software": None})


def figure_accuracy(summary: Sequence[Mapping[str, object]], path_stem: Path, level: float) -> None:
    """Majority accuracy per arm with Wilson CI; one panel per model (single series)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    models = sorted({str(r["model"]) for r in summary})
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.0), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        rows = [r for r in summary if r["model"] == model and r["n"]]
        y = list(range(len(rows)))[::-1]
        acc = [float(r["accuracy"]) for r in rows]
        err = [[a - float(r["ci_low"]) for a, r in zip(acc, rows)], [float(r["ci_high"]) - a for a, r in zip(acc, rows)]]
        ax.errorbar(acc, y, xerr=err, fmt="o", color=SERIES[0], ecolor=SERIES[0], elinewidth=2, capsize=0, markersize=6)
        ax.set_yticks(y, [str(r["arm"]) for r in rows])
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"Model {model}", color=INK, fontsize=9, loc="left")
        ax.set_xlabel(f"Majority accuracy ({level:.0%} Wilson CI)")
    fig.tight_layout()
    _save(fig, path_stem)
    plt.close(fig)


def figure_outcomes(summary: Sequence[Mapping[str, object]], path_stem: Path) -> None:
    """Stacked majority-outcome distribution per arm (proposal §8.1.2); one panel per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    models = sorted({str(r["model"]) for r in summary})
    present = [o for o in RESOLVED_OUTCOMES if any(float(r[f"rate_{o}"] or 0) > 0 for r in summary if r["n"])]
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.2), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        rows = [r for r in summary if r["model"] == model and r["n"]]
        y = list(range(len(rows)))[::-1]
        left = [0.0] * len(rows)
        for index, outcome in enumerate(present):
            widths = [float(r[f"rate_{outcome}"]) for r in rows]
            ax.barh(y, widths, left=left, color=SERIES[RESOLVED_OUTCOMES.index(outcome)], height=0.6,
                    edgecolor=SURFACE, linewidth=1.5, label=OUTCOME_NAMES[outcome] if ax is axes[0][0] else None)
            left = [a + b for a, b in zip(left, widths)]
        ax.set_yticks(y, [str(r["arm"]) for r in rows])
        ax.set_xlim(0, 1)
        ax.set_title(f"Model {model}", color=INK, fontsize=9, loc="left")
        ax.set_xlabel("Share of questions (majority outcome)")
    fig.legend(loc="lower center", ncol=min(4, len(present)), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    _save(fig, path_stem)
    plt.close(fig)


def figure_differences(rows: Sequence[Mapping[str, object]], path_stem: Path, level: float) -> None:
    """Paired accuracy differences (arm A − arm B) with CI for the confirmatory family."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    y = list(range(len(rows)))[::-1]
    diff = [float(r["diff"]) for r in rows]
    err = [[d - float(r["diff_ci_low"]) for d, r in zip(diff, rows)], [float(r["diff_ci_high"]) - d for d, r in zip(diff, rows)]]
    fig, ax = plt.subplots(figsize=(5.2, 0.28 * len(rows) + 1.0))
    ax.axvline(0, color=INK_MUTED, linewidth=1)
    ax.errorbar(diff, y, xerr=err, fmt="o", color=SERIES[0], elinewidth=2, capsize=0, markersize=5)
    ax.set_yticks(y, [f"{r['model']}: {r['arm_a']} − {r['arm_b']}{' *' if r['reject_h0'] else ''}" for r in rows])
    ax.set_xlim(-1, 1)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"Paired accuracy difference ({level:.0%} CI); * = Holm-significant")
    fig.tight_layout()
    _save(fig, path_stem)
    plt.close(fig)


SUMMARY_TEX = ["arm", "n", "accuracy", "ci_low", "ci_high", "mean_run_accuracy", "all_runs_agree_rate"]
COMPARISON_TEX = ["comparison", "n", "accuracy_a", "accuracy_b", "diff", "diff_ci_low", "diff_ci_high", "p_value", "p_holm", "reject_h0"]


def build_package(
    runs: Sequence[Mapping[str, str]],
    labels_path: Path,
    out: Path,
    config: Mapping[str, object],
    split: str,
    input_files: Mapping[str, Path],
    s3_reviewed_coverage_path: Path | None = None,
    s1s2_judge: str = "v2",
) -> list[Path]:
    """Write all tables, figures and the README; returns the written files."""
    analysis = config["analysis"]
    level, alpha = float(analysis["ci_level"]), float(analysis["alpha"])
    split_input_path = ROOT / str(config["paths"]["split_input"])
    all_labels = load_labels_with_temporal_scope(labels_path, split_input_path)
    scope_counts = Counter(lab.temporal_scope for lab in all_labels.values() if lab.temporal)
    if len(all_labels) == 220 and (scope_counts["explicit"], scope_counts["current"]) != (110, 24):
        raise ValueError(f"unexpected temporal_scope counts over 220 questions: {dict(scope_counts)}")
    print(f"Temporal scope counts (all): explicit={scope_counts['explicit']} current={scope_counts['current']}")
    if split not in SET_SPLITS:
        raise ValueError(f"unknown results set {split!r}; choose heldout, test, dev-check, or dev-tune")
    wanted = SET_SPLITS[split]
    labels = {q: lab for q, lab in all_labels.items() if lab.split in wanted}
    if split == "heldout":
        heldout_scopes = Counter(lab.temporal_scope for lab in labels.values() if lab.temporal)
        print(f"Temporal scope counts (held-out): explicit={heldout_scopes['explicit']} current={heldout_scopes['current']}")
    selected = [r for r in runs if r["qid"] in labels]
    if not selected:
        raise ValueError(f"no scored runs for split {split!r}")
    maj = majorities(selected)
    final_label_maj = majority_final_labels(selected)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def table(name: str, rows: Sequence[Mapping[str, object]], tex_cols: Sequence[str] | None, caption: str) -> None:
        write_csv(rows, out / f"{name}.csv")
        written.append(out / f"{name}.csv")
        if tex_cols and rows:
            write_latex(rows, tex_cols, out / f"{name}.tex", caption)
            written.append(out / f"{name}.tex")

    summary = arm_summaries(maj, labels, level)
    caption_split = "test" if split == "heldout" else split
    table("arm_summary", summary, ["model", *SUMMARY_TEX], f"Majority accuracy per system/condition ({caption_split})")

    def write_s3_manual_majority(review_rows: Sequence[Mapping[str, object]]) -> None:
        grid = s3_manual_majority_grid(review_rows)
        if not grid:
            stale_tex = out / "s3_manual_majority_grid.tex"
            if stale_tex.exists():
                stale_tex.unlink()
        table("s3_manual_majority_grid", grid, [
            "model", "cell", "n", "n_correct", "accuracy",
            "n_grounded_correct", "rate_grounded_correct",
            "n_pure_faithfulness", "rate_pure_faithfulness",
            "n_pure_factuality", "rate_pure_factuality",
            "n_dual", "rate_dual", "n_abstain", "rate_abstain",
            "n_unjustified_abstain", "rate_unjustified_abstain",
        ], "S3 human/manual majority outcome grid")
        judge_by_arm = {(str(row["model"]), str(row["system"]), str(row["tcond"])): row for row in summary if str(row["system"]).upper() == "S3"}
        for row in grid:
            model, _, tcond = str(row["model"]), str(row["cell"]).split("-", 1)[0], str(row["cell"]).split("-", 1)[1]
            judge = judge_by_arm.get((model, "S3", tcond))
            if judge is None:
                raise ValueError(f"missing S3 judge majority arm for manual grid: {model}/S3/{tcond}")
            manual_accuracy = float(row["accuracy"])
            judge_accuracy = float(judge["accuracy"])
            if not math.isclose(manual_accuracy, judge_accuracy, rel_tol=0.0, abs_tol=1e-12):
                message = f"S3 manual/judge majority accuracy mismatch for {model}/S3/{tcond}: {manual_accuracy} vs {judge_accuracy}"
                # The locked equality check is for the held-out analysis grid.
                # Inspection splits can contain independently reviewed labels;
                # retain both grids rather than mutating either one.
                if split == "heldout":
                    raise ValueError(message)
                print(f"Warning: {message}")
    # secondary descriptive view.  This is intentionally separate from
    # primary accuracy and from evidence-ID coverage in S3 review workbooks.
    table("coverage_conditioned_per_question", coverage_conditioned_per_question(maj, final_label_maj), None, "")
    table("coverage_conditioned_summary", coverage_conditioned_summary(maj, final_label_maj), None, "")
    if split == "heldout":
        s3_arms = {arm: per_q for arm, per_q in maj.items() if arm.system == "S3"}
        s3_judge_labels = {arm: values for arm, values in s3_judge_final_labels(selected).items() if arm.system == "S3"}
        table("coverage_conditioned_summary_s3judge", coverage_conditioned_summary(s3_arms, s3_judge_labels), [
            "model", "system", "tcond", "arm", "n_questions", "n_resolved", "n_unresolved", "n_correct",
            "n_abstain", "n_non_abstaining", "accuracy", "coverage_rate", "coverage_conditioned_accuracy",
        ], "S3 judge-grid coverage-conditioned summary (exploratory)")
    if split == "dev-tune" and not s3_reviewed_coverage_path:
        reviewed, reviewed_rows = reviewed_s3_from_runs(selected)
        table("s3_fact_coverage_accuracy", s3_fact_coverage_accuracy(maj, reviewed), None, "")
        table("s3_fact_coverage_exclusions", [], None, "")
        manual_rows = s3_manual_grid(reviewed_rows)
        table("s3_manual_grid", manual_rows, None, "")
        table("s3_manual_summary", s3_manual_summary(manual_rows, include_stability=split == "heldout"), None, "")
        write_s3_manual_majority(manual_rows)
    elif s3_reviewed_coverage_path and s3_reviewed_coverage_path.exists():
        reviewed_rows = read_reviewed_s3_rows(s3_reviewed_coverage_path)
        reviewed, exclusions = read_reviewed_s3_coverage(
            s3_reviewed_coverage_path, strict_test_decisions=(split in {"heldout", "test", "dev-check"})
        )
        if split in {"heldout", "test", "dev-check"}:
            require_complete_s3_coverage(reviewed, labels, splits=wanted)
        if split != "heldout":
            selected_qids = set(labels)
            reviewed = {key: value for key, value in reviewed.items() if key[3] in selected_qids}
            reviewed_rows = [row for row in reviewed_rows if str(row.get("split", "")).strip() in wanted]
        s3_rows = s3_fact_coverage_accuracy(maj, reviewed)
        table("s3_fact_coverage_accuracy", s3_rows, None, "")
        exclusion_rows = s3_fact_coverage_exclusion_summary(
            exclusions if split == "heldout" else [row for row in exclusions if str(row.get("qid", "")) in set(labels)]
        )
        table("s3_fact_coverage_exclusions", exclusion_rows, None, "")
        manual_input: list[dict[str, str]] = []
        for row in reviewed_rows:
            if str(row.get("system", "S3")).upper() != "S3":
                continue
            normalized = dict(row)
            # Review workbooks historically mix `Correct`/`CORRECT` (and the
            # corresponding other labels).  Accept case variation only; fail
            # closed on blank or unknown Final Label values.
            normalized["final_label"] = normalize_final_label(row.get("final_label", ""))
            manual_input.append(normalized)
        manual_rows = s3_manual_grid(manual_input)
        table("s3_manual_grid", manual_rows, None, "")
        table("s3_manual_summary", s3_manual_summary(manual_rows, include_stability=split == "heldout"), None, "")
        write_s3_manual_majority(manual_rows)
        input_files = {**input_files, "reviewed S3 Fact Covered": s3_reviewed_coverage_path}
        print("S3 Fact Covered exclusions:")
        for row in exclusion_rows:
            print(f"  {row['model']} {row['cell']}: blank={row['blank_n']} [{row['blank_qids']}]; conflicting={row['conflicting_n']} [{row['conflicting_qids']}]")
    outcome_cols = ["model", "arm", "n", *[f"rate_{o}" for o in RESOLVED_OUTCOMES]]
    table("outcome_distribution", [{k: r[k] for k in outcome_cols} for r in summary], None, "")
    table("model_comparison", model_comparison_tables(selected, labels, models=analysis["models"], level=level), [
        "cell", "subset", "n", "accuracy_A", "accuracy_B", "diff_B_minus_A",
        "diff_ci_low", "diff_ci_high", "only_A_correct", "only_B_correct", "p_value",
    ], "Exploratory model comparison by cell (unadjusted; not pre-specified)")
    table("rq3_explicit", rq3_explicit_tables(selected, labels, models=analysis["models"], temporal_conditions=analysis["temporal_conditions"], systems=("S1", "S2", "S3") if split == "heldout" else ("S2", "S3"), level=level), [
        "comparison", "model", "arm_a", "arm_b", "n", "accuracy_a", "accuracy_b", "diff",
        "diff_ci_low", "diff_ci_high", "only_a_correct", "only_b_correct", "p_value",
    ], "Exploratory RQ3 explicit-temporal comparisons (unadjusted; not pre-specified)")
    if split == "heldout":
        table("explicit_s0_vs_t0", explicit_s0_vs_t0_tables(selected, labels, models=analysis["models"]), [
            "model", "arm_a", "arm_b", "n", "accuracy_a", "accuracy_b", "diff",
            "only_a_correct", "only_b_correct", "p_mcnemar", "p_holm",
        ], "Exploratory explicit-date S0 versus T0 comparisons (post hoc)")
        table("run_level_vs_s0", run_level_vs_s0_tables(selected, labels, models=analysis["models"], n_repeats=int(config["runs"]["n_repeats_test"])), [
            "model", "arm", "n", "n_up", "n_down", "n_same", "net_runs",
            "mean_run_accuracy_s0", "mean_run_accuracy_arm", "p_sign", "p_holm",
        ], "Exploratory run-level comparison of S0 with grounded cells (post hoc)")
        table("run_level_s0_s1t0_A_crosstab", run_level_s0_crosstab(selected, labels), [
            "s0_correct_runs", "arm_0", "arm_1", "arm_2", "arm_3", "arm_4", "arm_5",
        ], "Gemini S0 versus S1-T0 per-question run-correct-count crosstab")
    if split == "heldout":
        s0_groups, s0_comparisons = s0_temporal_group_tables(
            selected, labels, models=analysis["models"], level=level
        )
        table("s0_by_temporal_group", s0_groups, [
            "model", "group", "n", "n_correct", "accuracy", "wilson_ci_low", "wilson_ci_high",
        ], "Exploratory S0 accuracy by temporal group (post hoc)")
        table("s0_by_temporal_group_comparisons", s0_comparisons, [
            "model", "group_a", "group_b", "diff", "p_fisher", "p_holm",
        ], "Exploratory S0 temporal-group comparisons (post hoc)")
    run_rows = run_level_summary(selected)
    table("run_level_summary", run_rows, list(run_rows[0]) if run_rows else None, "Run-level descriptive summary")
    agreement_rows = s3_deepeval_manual_agreement(selected)
    table("s3_deepeval_manual_agreement", agreement_rows, None, "S3 DeepEval versus manual Fact Covered agreement")
    for by in ("reasoning_type", "temporal_scope", "subdomain"):
        rows = descriptive_by_label(maj, labels, by, level)
        table(f"by_{by}", rows, ["model", "arm", by, "n", "accuracy", "ci_low", "ci_high"], f"Descriptive accuracy by {by} ({caption_split})")

    confirmatory: list[dict[str, object]] = []
    if split in SET_SPLITS:
        specs = confirmatory_specs(analysis["models"], analysis["rq12_tcond"], analysis["temporal_conditions"])
        comparison_rows = run_comparisons(
            specs, maj, labels, level=level, alpha=alpha, require_complete=True,
            n_repeats=int(config["runs"]["n_repeats_test"]),
        )
        if split == "heldout":
            confirmatory = comparison_rows
            table("confirmatory", confirmatory, COMPARISON_TEX, "Confirmatory comparisons (McNemar, Holm over 18)")
            table("cross_model_agreement", cross_model_agreement(confirmatory), None, "")
        else:
            table("comparisons_inspection", comparison_rows, COMPARISON_TEX, SET_STATUS[split])
        specs = [s for s in exploratory_specs(analysis["models"], analysis["rq12_tcond"], labels) if s.arm_a in maj and s.arm_b in maj]
        exploratory = run_comparisons(specs, maj, labels, level=level, alpha=alpha, require_complete=False)
        table("exploratory", exploratory, COMPARISON_TEX[:-2], "Exploratory comparisons (unadjusted)")
        evidence_rows = evidence_delivered_sensitivity(
            selected, labels, models=analysis["models"], rq12_tcond=analysis["rq12_tcond"],
            temporal_conditions=analysis["temporal_conditions"], level=level,
        )
        table("sensitivity_evidence_delivered", evidence_rows, [
            "row_type", "comparison", "model", "rq", "arm_a", "arm_b", "n_base", "n", "n_removed",
            "removed_qids", "accuracy_a", "accuracy_b", "diff", "diff_ci_low", "diff_ci_high",
            "only_a_correct", "only_b_correct", "p_value", "subset", "cell", "coverage",
        ], "Common evidence-delivered sensitivity (unadjusted)")
        if split == "heldout":
            judge_evidence_rows = evidence_delivered_sensitivity(
                selected, labels, models=analysis["models"], rq12_tcond=analysis["rq12_tcond"],
                temporal_conditions=analysis["temporal_conditions"], level=level, s3_abstention="judge",
            )
            table("sensitivity_evidence_delivered_s3judge", judge_evidence_rows, [
                "row_type", "comparison", "model", "rq", "arm_a", "arm_b", "n_base", "n", "n_removed",
                "removed_qids", "accuracy_a", "accuracy_b", "diff", "diff_ci_low", "diff_ci_high",
                "only_a_correct", "only_b_correct", "p_value", "subset", "cell", "coverage",
                "n_main_set", "n_diff_vs_main",
            ], "S3 judge-grid evidence-delivered sensitivity (exploratory; unadjusted)")
            # descriptive sensitivity restricted to test questions only.
            sensitivity_comparisons, sensitivity_accuracy = d189_test_only_sensitivity(
                selected, labels, models=analysis["models"], rq12_tcond=analysis["rq12_tcond"],
                temporal_conditions=analysis["temporal_conditions"], level=level,
            )
            table("sensitivity_test_only_comparisons", sensitivity_comparisons, None, " test-only sensitivity analysis (descriptive, uncorrected)")
            table("sensitivity_test_only_accuracy", sensitivity_accuracy, None, " test-only sensitivity accuracy (descriptive)")

    def optional_figure(function, *args) -> bool:
        try:
            function(*args)
            return True
        except ModuleNotFoundError as exc:
            if exc.name == "matplotlib":
                print("Figures skipped: matplotlib is not installed")
                return False
            raise

    if optional_figure(figure_accuracy, summary, out / "fig_accuracy", level):
        written += [out / f"fig_accuracy.{e}" for e in ("pdf", "png")]
    if optional_figure(figure_outcomes, summary, out / "fig_outcomes"):
        written += [out / f"fig_outcomes.{e}" for e in ("pdf", "png")]
    if confirmatory:
        if optional_figure(figure_differences, confirmatory, out / "fig_confirmatory_differences", level):
            written += [out / f"fig_confirmatory_differences.{e}" for e in ("pdf", "png")]

    readme = out / "README.md"
    n_questions = len(labels)
    n_temporal = sum(1 for lab in labels.values() if lab.temporal)
    readme.write_text(_readme(split, input_files, written, analysis, bool(confirmatory), n_questions, n_temporal, s1s2_judge), encoding="utf-8")
    written.append(readme)
    return written


def _readme(split: str, inputs: Mapping[str, Path], written: Sequence[Path], analysis: Mapping[str, object], confirmatory: bool, n_questions: int, n_temporal: int, s1s2_judge: str = "v2") -> str:
    # Keep the established held-out README byte-for-byte compatible with the earlier output;
    # the three inspection packages use the richer set/status header below.
    if split == "heldout":
        lines = [
            "# Results package — split `test`",
            "",
            "Generated by `scripts/results_package.py` (docs/analysis_plan.md). Re-run the same command",
            "on the same inputs to reproduce every table byte for byte.",
            "",
            "## Inputs (sha256)",
            *[f"- {name}: `{path.name}` `{sha256(path)}`" for name, path in sorted(inputs.items())],
            "",
            "## Rules",
            "- Unit: question × system × condition × model; the majority over the repeats is used for every metric (proposal §7.5).",
            "- Accuracy = majority correctness: correct when more than half of the runs are CORRECT (5 runs: ≥ 3); abstentions count as not correct.",
            "- Majority outcome: the most frequent category on the majority side; ties go to the more conservative category",
            "  (unsupported before supported; hallucination before abstention).",
            "- Outcome categories (proposal §8.1.2): Grounded Correct, Pure Faithfulness, Pure Factuality, Dual; abstain separate;",
            "  S0 has no evidence, so its runs are Correct/Incorrect (no evidence).",
            "- Confirmatory: two-sided exact binomial McNemar test, Holm–Bonferroni over the 18 comparisons,",
            f"  α = {analysis['alpha']}; paired difference with Newcombe hybrid-score CI;",
            "  Wilson CI for single accuracies (descriptive). Test split only.",
            "- Reasoning type, temporal_scope and sub-domain tables are descriptive; `exploratory.csv` p-values are unadjusted.",
            "- coverage is the share of questions whose majority final label is not JUSTIFIED_ABSTAIN;",
            "  `coverage_conditioned_summary.csv` reports correct / covered questions and `coverage_conditioned_per_question.csv` is the audit trail.",
            "- When supplied, `s3_fact_coverage_accuracy.csv` uses only reviewed S3 Fact Covered values (yes/partial/no);",
            "  blank or conflicting question-cell reviews are excluded.",
            "- `s3_fact_coverage_exclusions.csv` lists the excluded blank/conflicting QIDs per S3 cell for correction before the final run.",
            "- `sensitivity_evidence_delivered.csv` reports paired comparisons after removing questions with any run labelled JUSTIFIED_ABSTAIN in either cell; p-values are unadjusted and no Holm adjustment is applied.",
            "- `model_comparison.csv` is an exploratory, descriptive, unadjusted A/B comparison by cell; it was added after the main results and is not pre-specified.",
            "- `rq3_explicit.csv` is exploratory and unadjusted, was added after the main results, and compares only explicit Temporal questions; current-state questions (n = 20 in held-out) receive no test.",
            "- `explicit_s0_vs_t0.csv` is an exploratory, post hoc, unadjusted comparison of S0 versus S1/S2/S3-T0 on the 88 explicit-date questions; Holm is applied only across these six tests.",
            "- `run_level_vs_s0.csv` and `run_level_s0_s1t0_A_crosstab.csv` are exploratory, post hoc run-level analyses; the question is the unit for the exact sign tests, with Holm over 18 comparisons.",
            "- `s3_manual_summary.csv` includes `all_runs_agree_rate_manual`, the share of held-out S3 questions whose five manual-outcome runs all agree; this does not alter `arm_summary.csv`.",
            *( ["- dev_tune support/outcome columns use the v1 S1/S2 judge criterion (not reported in the thesis)."] if s1s2_judge == "v2" else [] ),
            "- `s0_by_temporal_group.csv` and `s0_by_temporal_group_comparisons.csv` are exploratory, post hoc, unadjusted S0 analyses; `diff` is group_b − group_a in percentage points and Holm covers these six tests.",
            "- `sensitivity_test_only_comparisons.csv` and `sensitivity_test_only_accuracy.csv` are descriptive test-only sensitivity tables (154 questions for RQ1/RQ2; 95 Temporal for RQ3); p-values are uncorrected and no Holm adjustment is applied.",
            "",
            "## Files",
            *[f"- `{p.name}`" for p in written],
            "",
        ]
        return "\n".join(lines)
    lines = [
        SET_STATUS[split],
        f"# Results package — set `{split}` ({n_questions} questions; {n_temporal} Temporal)",
        "",
        "Generated by `scripts/results_package.py` (docs/analysis_plan.md). Re-run the same command",
        "on the same inputs to reproduce every table byte for byte.",
        "",
        "## Inputs (sha256)",
        *[f"- {name}: `{path.name}` `{sha256(path)}`" for name, path in sorted(inputs.items())],
        "",
        "## Rules",
        "- Unit: question × system × condition × model; the majority over the repeats is used for every metric (proposal §7.5).",
        "- Accuracy = majority correctness: correct when more than half of the runs are CORRECT (5 runs: ≥ 3); abstentions count as not correct.",
        "- Majority outcome: the most frequent category on the majority side; ties go to the more conservative category",
        "  (unsupported before supported; hallucination before abstention).",
        "- Outcome categories (proposal §8.1.2): Grounded Correct, Pure Faithfulness, Pure Factuality, Dual; abstain separate;",
        "  S0 has no evidence, so its runs are Correct/Incorrect (no evidence).",
        "- Comparisons: two-sided exact binomial McNemar test with uncorrected `p_value` and Holm–Bonferroni `p_holm` over the 18 comparisons,",
        f"  α = {analysis['alpha']}; paired difference with Newcombe hybrid-score CI;",
        "  Wilson CI for single accuracies (descriptive). Test split only.",
        "- Reasoning type, temporal_scope and sub-domain tables are descriptive; `exploratory.csv` p-values are unadjusted.",
        "- coverage is the share of questions whose majority final label is not JUSTIFIED_ABSTAIN;",
        "  `coverage_conditioned_summary.csv` reports correct / covered questions and `coverage_conditioned_per_question.csv` is the audit trail.",
        "- When supplied, `s3_fact_coverage_accuracy.csv` uses only reviewed S3 Fact Covered values (yes/partial/no);",
        "  blank or conflicting question-cell reviews are excluded.",
        "- `s3_fact_coverage_exclusions.csv` lists the excluded blank/conflicting QIDs per S3 cell for correction before the final run.",
        "- `sensitivity_evidence_delivered.csv` reports paired comparisons after removing questions with any run labelled JUSTIFIED_ABSTAIN in either cell; p-values are unadjusted and no Holm adjustment is applied.",
        "- `model_comparison.csv` is an exploratory, descriptive, unadjusted A/B comparison by cell; it was added after the main results and is not pre-specified.",
        "- `rq3_explicit.csv` is exploratory and unadjusted, was added after the main results, and compares only explicit Temporal questions; current-state questions (n = 20 in held-out) receive no test.",
        "- `sensitivity_test_only_comparisons.csv` and `sensitivity_test_only_accuracy.csv` are descriptive test-only sensitivity tables (154 questions for RQ1/RQ2; 95 Temporal for RQ3); p-values are uncorrected and no Holm adjustment is applied.",
        "",
        "## Files",
        *[f"- `{p.name}`" for p in written],
        "",
    ]
    if not confirmatory:
        lines.insert(4, "**Descriptive only: no confirmatory tests on this split.**\n")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the results package.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--scored", default=None, help="default: paths.scored_runs_final")
    parser.add_argument("--benchmark", default=None, help="default: paths.questions (labels only)")
    parser.add_argument("--split", default="heldout", choices=tuple(SET_SPLITS))
    parser.add_argument("--out", default=None, help="default: paths.results")
    parser.add_argument("--s3-reviewed-coverage", default=None, help="final compact reviewed S3 Fact Covered CSV")
    parser.add_argument("--s1s2-judge", choices=("v1", "v2"), default="v2")
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()
    root = config_path.parent
    config = load_config(config_path)

    def resolve(value: str | None, default: str) -> Path:
        path = Path(value or default)
        return path if path.is_absolute() else root / path

    scored_default = config["paths"].get("scored_runs_devtune") if args.split == "dev-tune" else config["paths"]["scored_runs_final"]
    if not scored_default:
        raise ValueError("paths.scored_runs_devtune is required for --split dev-tune")
    scored = resolve(args.scored, scored_default)
    bench = resolve(args.benchmark, config["paths"]["questions"])
    out = resolve(args.out, config["paths"]["results"])
    if args.s3_reviewed_coverage:
        reviewed = resolve(args.s3_reviewed_coverage, "data/audit/s3_reviewed_fact_covered_final.csv")
    elif args.split == "dev-tune":
        reviewed = None
    else:
        reviewed = resolve("data/audit/s3_reviewed_fact_covered_final.csv", "data/audit/s3_reviewed_fact_covered_final.csv")
    written = build_package(read_runs(scored), bench, out, config, args.split, {"scored runs": scored, "benchmark labels": bench}, reviewed, args.s1s2_judge)
    print(f"Wrote {len(written)} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
