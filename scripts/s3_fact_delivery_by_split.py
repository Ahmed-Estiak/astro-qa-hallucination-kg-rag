"""S3 fact delivery on dev-tune versus the evaluation set.

For every question and temporal condition the S3 evidence is the same in all runs and for
both models, so one run (model A, first repeat) is read per question and condition.
Reported per split: manual evidence sufficiency (Fact Covered), the share of questions for
which every fact of the required-fact mapping was sent, and the mean share of mapped facts
that were sent.

Usage: python scripts/s3_fact_delivery_by_split.py
Output: results/s3_fact_delivery_by_split.csv

Needs outputs/scored/scored_runs_devtune.csv, which is not in this repository; the output is included in results/.
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "s3_fact_delivery_by_split.csv"
FILES = [ROOT / "outputs" / "scored" / "scored_runs_devtune.csv",
         ROOT / "outputs" / "scored" / "scored_runs_final.csv"]


def main():
    questions = {q["qid"]: q for q in csv.DictReader(open(ROOT / "data" / "questions.csv", encoding="utf-8"))}
    rows = {}
    for path in FILES:
        for r in csv.DictReader(open(path, encoding="utf-8")):
            if r["system"] == "S3" and r["model"] == "A" and r["repeat_index"] in ("0", ""):
                rows[(r["tcond"], r["qid"])] = r
    groups = [("dev-tune", {"dev-tune"}), ("evaluation set", {"test", "dev-check"}),
              ("test", {"test"}), ("dev-check", {"dev-check"})]
    out = []
    for tcond in ("T0", "T1", "T2"):
        for name, splits in groups:
            sel = [(q, r) for (t, q), r in rows.items() if t == tcond and questions[q]["split"] in splits]
            n = len(sel)
            sufficient = sum(r["fact_covered"] == "yes" for _, r in sel)
            all_sent, recall = 0, 0.0
            for q, r in sel:
                need = set(json.loads(questions[q]["mapped_fact_ids"] or "[]"))
                sent = set(re.findall(r"[A-Z][A-Za-z0-9]+", r["evidence_ids"]))
                all_sent += need <= sent
                recall += len(need & sent) / len(need) if need else 1.0
            out.append([tcond, name, n, sufficient, f"{100 * sufficient / n:.1f}",
                        all_sent, f"{100 * all_sent / n:.1f}", f"{100 * recall / n:.1f}"])
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tcond", "questions", "n", "n_sufficient", "pct_sufficient",
                    "n_all_mapped_facts_sent", "pct_all_mapped_facts_sent", "mean_mapped_fact_recall_pct"])
        w.writerows(out)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
