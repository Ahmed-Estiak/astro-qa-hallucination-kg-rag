"""How much the evidence changes between T0 and T1/T2, per system.

Evidence selection does not depend on the model or the repeat, so one run (model A,
repeat 0) is read per system, condition and question of the evaluation set. For each
pair T0->T1 and T0->T2 it counts the questions whose set of evidence items changed and
the mean number of items added and removed, by question group (Temporal with an
explicit date, Temporal current-state, non-Temporal; temporal_scope from the split input).

Usage: python scripts/evidence_change_by_tcond.py
Output: results/evidence_change_by_tcond.csv
"""
import csv
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "evidence_change_by_tcond.csv"


def main():
    questions = {q["qid"]: q for q in csv.DictReader(open(ROOT / "data" / "questions.csv", encoding="utf-8"))}
    scope = {r["qid"]: r["temporal_scope"] for r in csv.DictReader(open(ROOT / "data" / "raw" / "split_input.csv", encoding="utf-8"))}
    ev = {}
    for r in csv.DictReader(open(ROOT / "outputs" / "scored" / "scored_runs_final.csv", encoding="utf-8")):
        if r["model"] == "A" and r["repeat_index"] in ("0", "") and r["system"] in ("S1", "S2", "S3"):
            ev[(r["system"], r["tcond"], r["qid"])] = set(re.findall(r'"([^"]+)"', r["evidence_ids"]))
    qids = sorted({k[2] for k in ev}, key=lambda q: int(q[1:]))

    def group(q):
        if questions[q]["temporal"].lower() not in ("true", "yes", "1"):
            return "non-Temporal"
        return "Temporal, current state" if scope.get(q) == "current" else "Temporal, explicit date"

    rows = []
    for system in ("S1", "S2", "S3"):
        for g in ("Temporal, explicit date", "Temporal, current state", "non-Temporal", "all"):
            qs = [q for q in qids if g == "all" or group(q) == g]
            for other in ("T1", "T2"):
                changed = sum(ev[(system, "T0", q)] != ev[(system, other, q)] for q in qs)
                added = [len(ev[(system, other, q)] - ev[(system, "T0", q)]) for q in qs]
                removed = [len(ev[(system, "T0", q)] - ev[(system, other, q)]) for q in qs]
                rows.append([system, g, len(qs), f"T0->{other}", changed,
                             f"{st.mean(added):.1f}", f"{st.mean(removed):.1f}"])
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "group", "n", "pair", "n_questions_changed", "mean_items_added", "mean_items_removed"])
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
