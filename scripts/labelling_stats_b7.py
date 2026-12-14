"""Labelling statistics for the held-out runs.

Re-applies the rule-based scorer (correctness only, current config) to every held-out answer in
outputs/scored/scored_runs_final.csv and compares its label with the manual label
(human_final_label). Abstention is mapped to JUSTIFIED_ABSTAIN as in the review workbooks.
No model is called; no frozen file is changed.

Usage: python scripts/labelling_stats_b7.py
Output: results/labelling_stats_b7.csv (per system and split) and a printed summary.
"""
import collections
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.score_runs import load_benchmark  # noqa: E402
from src.eval.scorer import Scorer  # noqa: E402
from src.config import load_config  # noqa: E402


def main():
    cfg = load_config(ROOT / "config.yaml")
    bench = load_benchmark(ROOT / cfg["paths"]["questions"])
    sc = Scorer(cfg["scoring"])
    agg = collections.defaultdict(collections.Counter)
    trans = collections.Counter()
    for r in csv.DictReader(open(ROOT / "outputs/scored/scored_runs_final.csv", encoding="utf-8")):
        spec = bench[r["qid"]]
        c, _ = sc.score_correctness(r["answer"], spec.gold, spec.gold_type, aliases=spec.aliases,
                                    match_rule_code=spec.match_rule_code)
        auto = {"CORRECT": "CORRECT", "INCORRECT": "INCORRECT", "ABSTAIN": "JUSTIFIED_ABSTAIN"}.get(c, c)
        man = r["human_final_label"]
        for k in ((r["system"], r["split"]), ("all", r["split"]), ("all", "all")):
            a = agg[k]
            a["runs"] += 1
            if auto == "MANUAL":
                a["scorer_undecided"] += 1
            else:
                a["scorer_decided"] += 1
                if auto != man:
                    a["changed"] += 1
        if auto not in ("MANUAL",) and auto != man:
            trans[(auto, man)] += 1
    with open(ROOT / "results/labelling_stats_b7.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "split", "runs", "scorer_undecided", "scorer_decided", "changed_by_manual_check"])
        for k in sorted(agg):
            a = agg[k]
            w.writerow([k[0], k[1], a["runs"], a["scorer_undecided"], a["scorer_decided"], a["changed"]])
    for k in sorted(agg):
        print(k, dict(agg[k]))
    print("changes (scorer -> manual):", trans.most_common())


if __name__ == "__main__":
    main()
