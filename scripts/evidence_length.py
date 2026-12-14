"""Length of the evidence sent per evaluation question (thesis Table "Length of the evidence", tab:res-evidence).

The word counts of the evidence are stored in the raw run files (`budget_used` = words of the
evidence block, `n_evidence` = number of chunks or facts), which are not in the public
repository, and the chunk texts cannot be redistributed. This script extracts the two numbers
per question, system and temporal condition into a CSV without any text, and summarises them
per cell as in the thesis table. The evidence is the same in all five runs and for both
models, so model A, repeat 0 is read. Only runs listed in outputs/scored/scored_runs_final.csv
(the canonical runs) are used. Before writing, the summary is compared with the values printed
in the thesis table; if any differs, the script stops. No model is called.

Usage:  python scripts/evidence_length.py
Output: results/evidence_length_per_question.csv  (qid, split, system, tcond, n_items, n_words)
        results/evidence_length_summary.csv       (per cell: mean/median/max of items and words)
"""
import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "outputs" / "scored" / "scored_runs_final.csv"
RAW_GLOB = str(ROOT / "outputs" / "A" / "*.jsonl")
OUT_Q = ROOT / "results" / "evidence_length_per_question.csv"
OUT_S = ROOT / "results" / "evidence_length_summary.csv"
# thesis table (items mean, median, max; words mean, median, max)
THESIS = {
    "S1-T0": (40.0, 40, 40, 5129, 5141, 5340), "S1-T1": (40.0, 40, 40, 5121, 5131, 5352),
    "S1-T2": (40.0, 40, 40, 5128, 5134, 5340), "S2-T0": (40.0, 40, 40, 5131, 5142, 5322),
    "S2-T1": (40.0, 40, 40, 5143, 5148, 5319), "S2-T2": (40.0, 40, 40, 5136, 5147, 5322),
    "S3-T0": (31.5, 22, 265, 205, 112.5, 1783), "S3-T1": (26.3, 20, 229, 163, 105.5, 1494),
    "S3-T2": (25.9, 20, 229, 159, 102, 1494),
}


def main():
    canonical = {}  # (run_id, qid) -> split, for model A repeat 0 grounded rows
    for r in csv.DictReader(open(FINAL, encoding="utf-8")):
        if r["model"] == "A" and r["repeat_index"] == "0" and r["system"] != "S0":
            canonical[(r["run_id"], r["qid"])] = r["split"]
    rows = {}
    for f in sorted(glob.glob(RAW_GLOB)):
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            if d.get("model_key", "A") != "A" or d.get("repeat_index") != 0:
                continue
            key = (d.get("run_id"), d.get("qid"))
            if key in canonical:
                rows[(d["qid"], d["system"].upper(), d["tcond"].upper())] = {
                    "qid": d["qid"], "split": canonical[key], "system": d["system"].upper(), "tcond": d["tcond"].upper(),
                    "n_items": d["n_evidence"], "n_words": d["budget_used"]}
    cells = {}
    for r in rows.values():
        cells.setdefault(f"{r['system']}-{r['tcond']}", []).append(r)
    if len(cells) != 9 or any(len(v) != 176 for v in cells.values()):
        sys.exit(f"expected 9 cells x 176 questions, got {[(k, len(v)) for k, v in sorted(cells.items())]} — stop")
    summary = []
    for cell in sorted(cells):
        it = [r["n_items"] for r in cells[cell]]
        wd = [r["n_words"] for r in cells[cell]]
        mine = (round(st.mean(it), 1), st.median(it), max(it), round(st.mean(wd)), st.median(wd), max(wd))
        if tuple(float(x) for x in mine) != tuple(float(x) for x in THESIS[cell]):
            sys.exit(f"{cell}: computed {mine} != thesis {THESIS[cell]} — stop")
        summary.append(dict(zip(["cell", "n", "items_mean", "items_median", "items_max",
                                 "words_mean", "words_median", "words_max"], [cell, len(it), *mine])))
    with open(OUT_Q, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "split", "system", "tcond", "n_items", "n_words"])
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: (r["system"], r["tcond"], r["qid"])))
    with open(OUT_S, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"check against the thesis table passed; wrote {OUT_Q.relative_to(ROOT)} and {OUT_S.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
