"""S3: judge vs manual support, split by correctness and evidence sufficiency.

The manual S3 support label is derived: supported = facts sufficient AND answer correct
(thesis Table 4.x). Overall agreement with it is therefore close to the agreement of a
judge that checked correctness only. This script reports both, and the agreement per
cell of correctness x sufficiency, for the S3 runs of the held-out questions without the justified
abstentions (same selection as results/s3_deepeval_manual_agreement.csv).

Usage: python scripts/s3_judge_agreement_split.py
Output: results/s3_judge_agreement_split.csv
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "scored" / "scored_runs_final.csv"
OUT = ROOT / "results" / "s3_judge_agreement_split.csv"


def final_label(r):
    # same as scripts/results_package.py s3_deepeval_manual_agreement: manual label first
    return (r.get("human_final_label") or r.get("final_label") or "").strip().upper()


def main():
    cells = defaultdict(Counter)  # model -> Counter((correct, sufficient, judge_pass))
    with RUNS.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            # Same selection as the thesis agreement (results_package.py): justified abstentions are left out.
            if r["system"] != "S3" or final_label(r) == "JUSTIFIED_ABSTAIN":
                continue
            correct = final_label(r) == "CORRECT"
            sufficient = r["fact_covered"] == "yes"
            judge = r["deepeval_binary"] == "PASS"
            cells[r["model"]][(correct, sufficient, judge)] += 1

    rows = []
    for model in sorted(cells):
        c = cells[model]
        n = sum(c.values())
        agree_rule = sum(v for (co, su, j), v in c.items() if j == (co and su))
        # agreement_with_correctness_only_pct = how often the real judge's verdict equals the
        # correctness label (pass for correct, fail for incorrect). It is NOT the agreement of a
        # judge that checks only correctness with the manual rule; that equals
        # (n_runs - runs in the group 'correct, facts not sufficient') / n_runs.
        agree_correct = sum(v for (co, su, j), v in c.items() if j == co)
        rows.append([model, "all runs except justified abstentions", n, "", "",
                     f"{100 * agree_rule / n:.1f}", f"{100 * agree_correct / n:.1f}"])
        for co, su, label in [(True, True, "correct, facts sufficient (manual: supported)"),
                              (True, False, "correct, facts not sufficient (manual: unsupported)"),
                              (False, True, "incorrect, facts sufficient (manual: unsupported)"),
                              (False, False, "incorrect, facts not sufficient (manual: unsupported)")]:
                p, fl = c[(co, su, True)], c[(co, su, False)]
                k = p + fl
                agree = p if (co and su) else fl
                rows.append([model, label, k, p, fl,
                             f"{100 * agree / k:.1f}" if k else "", ""])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "group", "n_runs", "judge_pass", "judge_fail",
                    "agreement_with_manual_rule_pct", "agreement_with_correctness_only_pct"])
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
