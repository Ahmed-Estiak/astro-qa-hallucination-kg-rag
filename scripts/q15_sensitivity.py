"""Sensitivity: Q15 with the gold answer 12 instead of the frozen 13.

Q15 (test): "How many moons does Jupiter have as of September, 1974?" Frozen gold 13.
Under the dating rule for moon counts (a moon counts from the reported confirmation),
the answer is 12: Leda (Jupiter XIII) was still reported only as a "probable new
satellite" at the end of September 1974 (IAUC 2702, 20 Sep; IAUC 2703, 1 Oct).

Frozen files are not changed and no model is called. The script reads the frozen
scored runs, recomputes the 18 confirmatory comparisons (a) on the 176 evaluation
questions and (b) on the 154 test questions alone, first with the frozen labels and
then with a Q15 run counted as correct only when its number is 12. Before writing, it
checks that the frozen recomputation reproduces the committed results exactly
(results/confirmatory.csv, results/test_only/comparisons_inspection.csv); if not, it stops.

Usage:  python scripts/q15_sensitivity.py
Output: results/q15_sensitivity_comparisons.csv  (both sets, 18 comparisons each)
        results/q15_sensitivity_cells.csv         (accuracy per cell, both sets)
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.stats import holm, mcnemar, paired_difference_ci  # noqa: E402

RUNS = ROOT / "outputs" / "scored" / "scored_runs_final.csv"
QUESTIONS = ROOT / "data" / "questions.csv"
SETS = {  # name -> (splits, committed comparison file)
    "evaluation": (("test", "dev-check"), ROOT / "results" / "confirmatory.csv"),
    "test": (("test",), ROOT / "results" / "test_only" / "comparisons_inspection.csv"),
}
OUT_CMP = ROOT / "results" / "q15_sensitivity_comparisons.csv"
OUT_CELLS = ROOT / "results" / "q15_sensitivity_cells.csv"
QID, CORRECTED_GOLD = "Q15", "12"
TOL = 5e-5  # committed files have 4 decimals


def arm(row):
    return row["system"] if row["system"] == "S0" else f"{row['system']}-{row['tcond']}"


def load():
    questions = {r["qid"]: r for r in csv.DictReader(open(QUESTIONS, encoding="utf-8"))}
    votes = defaultdict(lambda: [0, 0])  # (model, arm, qid) -> [frozen correct runs, corrected]
    with open(RUNS, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            frozen = r["final_label"] == "CORRECT"
            corrected = frozen
            if r["qid"] == QID:
                m = re.match(r"\s*(\d+)", r["answer"])
                corrected = bool(m) and m.group(1) == CORRECTED_GOLD
            k = (r["model"], arm(r), r["qid"])
            votes[k][0] += frozen
            votes[k][1] += corrected
    majority = {k: (v[0] >= 3, v[1] >= 3) for k, v in votes.items()}
    return questions, majority


def qids_for(questions, splits, subset):
    return [q for q, r in questions.items()
            if r["split"] in splits and (subset == "all" or r["temporal"].strip().lower() == "true")]


def run_set(name, questions, majority):
    splits, committed_path = SETS[name]
    specs = list(csv.DictReader(open(committed_path, encoding="utf-8")))
    results = {}
    for version in (0, 1):  # 0 = frozen, 1 = Q15 gold 12
        rows = []
        for s in specs:
            qs = qids_for(questions, splits, s["subset"])
            a = b = c = d = 0
            for q in qs:
                x = majority[(s["model"], s["arm_a"], q)][version]
                y = majority[(s["model"], s["arm_b"], q)][version]
                a += x and y
                b += x and not y
                c += y and not x
                d += not x and not y
            diff, lo, hi = paired_difference_ci(a, b, c, d)
            rows.append({"comparison": s["comparison"], "n": len(qs), "only_a": b, "only_b": c,
                         "acc_a": (a + b) / len(qs), "acc_b": (a + c) / len(qs),
                         "diff": diff, "lo": lo, "hi": hi, "p": mcnemar(b, c).p_value})
        adjusted, _ = holm([r["p"] for r in rows])
        for r, p_holm in zip(rows, adjusted):
            r["p_holm"] = p_holm
        results[version] = rows
    # self-check: frozen recomputation must reproduce the committed file
    for s, r in zip(specs, results[0]):
        for key_file, key_mine in (("diff", "diff"), ("diff_ci_low", "lo"), ("diff_ci_high", "hi"),
                                   ("p_value", "p"), ("p_holm", "p_holm")):
            if abs(float(s[key_file]) - r[key_mine]) > TOL:
                sys.exit(f"[{name}] {s['comparison']}: {key_file} {s[key_file]} != {r[key_mine]:.4f} — stop")
        if int(s["n"]) != r["n"] or int(s["only_a_correct"]) != r["only_a"] or int(s["only_b_correct"]) != r["only_b"]:
            sys.exit(f"[{name}] {s['comparison']}: counts differ from {committed_path.name} — stop")
    return results


def main():
    questions, majority = load()
    out_rows, cell_rows = [], []
    for name in SETS:
        res = run_set(name, questions, majority)
        for f, q in zip(res[0], res[1]):
            out_rows.append({
                "set": name, "comparison": f["comparison"], "n": f["n"],
                "frozen_only_a": f["only_a"], "frozen_only_b": f["only_b"],
                "frozen_diff": f"{f['diff']:.4f}", "frozen_ci_low": f"{f['lo']:.4f}", "frozen_ci_high": f"{f['hi']:.4f}",
                "frozen_p": f"{f['p']:.4f}", "frozen_p_holm": f"{f['p_holm']:.4f}",
                "q15_only_a": q["only_a"], "q15_only_b": q["only_b"],
                "q15_diff": f"{q['diff']:.4f}", "q15_ci_low": f"{q['lo']:.4f}", "q15_ci_high": f"{q['hi']:.4f}",
                "q15_p": f"{q['p']:.4f}", "q15_p_holm": f"{q['p_holm']:.4f}",
                "frozen_reject": f["p_holm"] <= 0.05, "q15_reject": q["p_holm"] <= 0.05,
                "decision_changed": (f["p_holm"] <= 0.05) != (q["p_holm"] <= 0.05),
            })
        splits = SETS[name][0]
        qs = qids_for(questions, splits, "all")
        cells = sorted({(m, a) for (m, a, _) in majority})
        for m, a in cells:
            fr = sum(majority[(m, a, q)][0] for q in qs)
            co = sum(majority[(m, a, q)][1] for q in qs)
            cell_rows.append({"set": name, "model": m, "cell": a, "n": len(qs),
                              "correct_frozen": fr, "accuracy_frozen": f"{fr / len(qs):.4f}",
                              "correct_q15_gold12": co, "accuracy_q15_gold12": f"{co / len(qs):.4f}",
                              "difference_pp": f"{100 * (co - fr) / len(qs):+.1f}"})
    for path, rows in ((OUT_CMP, out_rows), (OUT_CELLS, cell_rows)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    changed = sum(r["decision_changed"] for r in out_rows)
    print(f"self-check passed (frozen values = committed files); wrote {OUT_CMP.relative_to(ROOT)} and {OUT_CELLS.relative_to(ROOT)}")
    print(f"comparisons whose Holm decision changes with Q15 = 12: {changed} of {len(out_rows)}")


if __name__ == "__main__":
    main()
