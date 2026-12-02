"""Build exact per-run held-out S1/S2 inputs for the v2 judge."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evidence import evidence_sha256, evidence_text  # noqa: E402


def main() -> int:
    chunks = {}
    for line in (ROOT / "data" / "corpus" / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            chunks[str(row["chunk_id"])] = str(row.get("text", ""))
    scored = []
    with (ROOT / "outputs" / "scored" / "scored_runs_final.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") in {"test", "dev-check"} and row.get("system", "") in {"S1", "S2"}:
                scored.append(row)
    if len(scored) != 10560:
        raise ValueError(f"expected 10560 held-out S1/S2 rows, got {len(scored)}")
    cache = {}
    out = {"A": [], "B": []}
    for row in scored:
        source = ROOT / row["source_file"]
        if source not in cache:
            cache[source] = {}
            for line in source.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    item = json.loads(line)
                    cache[source][(str(item.get("qid")), int(item.get("repeat_index", 0)))] = item
        item = cache[source][(row["qid"], int(row["repeat_index"]))]
        ids = [str(x) for x in item.get("evidence_ids", [])]
        if any(x not in chunks for x in ids):
            raise ValueError(f"{row['qid']}: missing chunk evidence")
        texts = [chunks[x] for x in ids]
        actual = evidence_sha256(texts)
        if actual != str(item.get("evidence_sha256", "")):
            raise ValueError(f"{row['qid']}: evidence hash mismatch")
        model = str(row["model"])
        out[model].append({
            "qid": row["qid"], "form": "original", "model": model, "system": row["system"],
            "t_condition": row["tcond"], "cell": f"{row['system']}-{row['tcond']}",
            "old_label": row.get("deepeval_binary", ""), "question": "",
            "llm_answer": str(item.get("answer") or ""),
            "prompt_evidence_text": evidence_text([{"id": x, "text": chunks[x]} for x in ids]),
            "evidence_sha256": actual, "evidence_hash_matches": True,
            "run_id": item.get("run_id"), "answer_repeat_index": int(row["repeat_index"]),
        })
    # Questions are not needed in the judge input for the hash stage, but are
    # required by DeepEval; join them after the exact run selection.
    questions = {}
    with (ROOT / "data" / "questions.csv").open(encoding="utf-8-sig", newline="") as handle:
        questions = {r["qid"]: r["question"] for r in csv.DictReader(handle)}
    for rows in out.values():
        for row in rows:
            row["question"] = questions[row["qid"]]
    for model, rows in out.items():
        path = ROOT / "data" / "audit" / f"deepeval_v2_s1s2_heldout_input_{model}.jsonl"
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(json.dumps({"total": len(scored), "A": len(out["A"]), "B": len(out["B"]), "hash_checked": len(scored)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
