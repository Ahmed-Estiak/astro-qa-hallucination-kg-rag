"""Dev-tune sensitivity: Q27 with the gold corrected from 8 to 6.

The frozen gold of Q27 ("How many confirmed natural satellites did Neptune
have as of August, 1989?") is 8. Under the dating rule for moon counts
(a moon counts from the reported confirmation) it is 6: N1 on 1989-07-07,
N2-N4 on 1989-08-02/03, N5-N6 only on 1989-09-29 (IAUC 4867).

Frozen files are not changed. This script re-reads the frozen dev-tune runs,
treats a Q27 answer as correct only when its number is 6, and writes the
per-cell majority accuracy next to the frozen value.

Usage: python scripts/dev_tune_q27_sensitivity.py
Output: results/dev_tune_q27_sensitivity.csv

Needs outputs/scored/scored_runs_devtune.csv, which is not in this repository; the output is included in results/.
"""
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "scored" / "scored_runs_devtune.csv"
OUT = ROOT / "results" / "dev_tune_q27_sensitivity.csv"
QID, CORRECTED_GOLD = "Q27", "6"


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    votes = defaultdict(lambda: [0, 0])  # (model, system, tcond, qid) -> [frozen, corrected]
    with RUNS.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            frozen = r["final_label"] == "CORRECT"
            corrected = frozen
            if r["qid"] == QID:
                m = re.match(r"\s*(\d+)", r["answer"])
                corrected = bool(m) and m.group(1) == CORRECTED_GOLD
            k = (r["model"], r["system"], r["tcond"], r["qid"])
            votes[k][0] += frozen
            votes[k][1] += corrected

    cells = defaultdict(lambda: [0, 0, 0])  # (model, system, tcond) -> [n, frozen, corrected]
    for (model, system, tcond, _), (fr, co) in votes.items():
        c = cells[(model, system, tcond)]
        c[0] += 1
        c[1] += fr >= 3
        c[2] += co >= 3

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "system", "tcond", "n", "n_correct_frozen", "accuracy_frozen",
                    "n_correct_q27_gold6", "accuracy_q27_gold6", "ci_low_q27_gold6",
                    "ci_high_q27_gold6", "difference_pp"])
        for (model, system, tcond), (n, fr, co) in sorted(cells.items()):
            lo, hi = wilson(co, n)
            w.writerow([model, system, tcond, n, fr, f"{fr / n:.4f}", co, f"{co / n:.4f}",
                        f"{lo:.4f}", f"{hi:.4f}", f"{100 * (co - fr) / n:+.1f}"])
    print(f"wrote {OUT.relative_to(ROOT)} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
