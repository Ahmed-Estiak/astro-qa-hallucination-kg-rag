"""List the judge's verdict and reason for every S1/S2 abstention.

Reads the held-out S1/S2 judge outputs and writes one row per
unique judgement of an "insufficient evidence" answer (model, system, condition,
question, evidence hash), so that it can be read how the judge treated abstentions.

Usage: python scripts/judge_abstention_reasons.py
Output: results/judge_abstention_reasons_s1s2.csv

Needs the raw outputs of the judge model, which are not in this repository because they quote the evidence; the output is not included either.
"""
import csv
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "judge_abstention_reasons_s1s2.csv"
JUDGE = {"A": "GPT-5.6 Luna", "B": "Gemini 3.5 Flash-Lite"}
ANSWER = {"A": "Gemini 3.5 Flash-Lite", "B": "GPT-5.6 Luna"}


def main():
    seen, rows = set(), []
    for path in sorted(glob.glob(str(ROOT / "data" / "audit" / "deepeval_v2_[AB]_S[12]-T[012].out.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "insufficient" not in str(r["llm_answer"]).lower():
                    continue
                key = (r["model"], r["system"], r["t_condition"], r["qid"], r["evidence_sha256"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append([r["model"], ANSWER[r["model"]], JUDGE[r["model"]], r["system"], r["t_condition"],
                             r["qid"], r["question"], r["llm_answer"], "PASS" if r["deepeval_pass"] else "FAIL",
                             r["deepeval_score"], r["deepeval_reason"]])
    rows.sort(key=lambda x: (x[0], x[3], x[4], int(x[5][1:])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "answer_model", "judge_model", "system", "tcond", "qid", "question", "answer",
                    "judge_verdict", "judge_score", "judge_reason"])
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rows)} abstention judgements)")


if __name__ == "__main__":
    main()
