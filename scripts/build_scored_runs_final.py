"""Build the final reviewed run table from frozen JSONL runs and workbooks.

This is deliberately a read-only importer for review workbooks: it writes only
the CSV configured as ``paths.scored_runs_final`` (or the explicit output).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import cell_summary as cs  # noqa: E402
from scripts.results_package import load_s3_test_fact_covered  # noqa: E402
from src.analysis.outcomes import d191_deepeval_label, d191_final_label  # noqa: E402
from src.analysis.stats import HELD_OUT_SPLITS  # noqa: E402
from src.config import load_config  # noqa: E402

MODELS = {"A": "Gemini", "B": "GPT"}
ARMS = [("S0", "none"), *[(s, f"T{i}") for s in ("S1", "S2", "S3") for i in range(3)]]
REQUIRED = ("qid", "split", "model", "system", "tcond", "repeat_index", "answer", "final_label", "outcome")
OUTCOME_CODES = {
    "GROUNDED_CORRECT": "grounded_correct", "PURE_FAITHFULNESS_HALLUCINATION": "pure_faithfulness",
    "PURE_FACTUALITY_HALLUCINATION": "pure_factuality", "DUAL_HALLUCINATION": "dual",
    "JUSTIFIED_ABSTAIN": "abstain", "UNJUSTIFIED_ABSTAIN": "unjustified_abstain",
    "CORRECT_NO_EVIDENCE": "correct_no_evidence", "INCORRECT_NO_EVIDENCE": "incorrect_no_evidence",
}


def norm_answer(value: Any) -> str:
    return " ".join(str(value or "").split())


def json_text(value: Any) -> str:
    return json.dumps(value if value is not None else [], ensure_ascii=False, separators=(",", ":"))


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def test_sources(root: Path) -> dict[tuple[str, str, str], list[Path]]:
    manifest = load_manifest(root / "outputs/run_manifests/dev_test_20261104_canonical.json")
    out: dict[tuple[str, str, str], list[Path]] = {}
    for arm, models in manifest["canonical"].items():
        system, tcond = arm.split(":", 1)
        for key, info in models.items():
            out[(system.upper(), tcond, key)] = [root / p for p in info["outputs"]]
    return out


def split_sources(root: Path, system: str, tcond: str, split: str, model_key: str) -> list[Path]:
    low = system.lower()
    cond = "none" if tcond == "none" else tcond
    if split == "test":
        return test_sources(root)[(system, tcond, model_key)]
    if split == "dev-check":
        pattern = f"{low}_{cond}_dev-check*.jsonl"
        paths = sorted((root / "outputs" / model_key).glob(pattern))
        if not paths:
            raise ValueError(f"no dev-check JSONL for {system}-{tcond} model {model_key}")
        return paths
    # Dev-tune is optional and is never mixed into the final held-out file.
    pattern = f"{low}_{cond}_dev-tune*.jsonl"
    paths = sorted((root / "outputs" / model_key).glob(pattern))
    if system == "S0":
        paths = [p for p in paths if "S0-" in p.name and "v4-r" in p.name]
    else:
        canonical = [p for p in paths if "devtune_AB_v4" in p.name]
        if canonical:
            paths = canonical
    if not paths:
        raise ValueError(f"no dev-tune JSONL for {system}-{tcond} model {model_key}")
    return paths


def load_run_rows(paths: list[Path], root: Path, system: str, tcond: str, split: str, model_key: str) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for path in paths:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if str(item.get("split", "")) != split or str(item.get("system", "")).upper() != system.lower().upper():
                    raise ValueError(f"{path.name}:{line_no}: unexpected split/system")
                if str(item.get("model_key", "")) != model_key:
                    raise ValueError(f"{path.name}:{line_no}: model_key mismatch")
                qid = str(item.get("qid", "")).strip()
                repeat = int(item.get("repeat_index"))
                key = (qid, repeat)
                if key in out:
                    raise ValueError(f"duplicate run row {system}-{tcond} {model_key} {key}")
                evidence = item.get("evidence_ids", [])
                answer = item.get("answer", item.get("text", ""))
                out[key] = {
                    "answer": str(answer),
                    "run_id": str(item.get("run_id", "")),
                    "evidence_ids": json_text(evidence),
                    "evidence_hash": str(item.get("evidence_hash", item.get("evidence_sha256", ""))),
                    "status": str(item.get("status", "")),
                    "source_file": str(path.relative_to(root)).replace("\\", "/"),
                }
    return out


def fact_values(rows: list[dict[str, Any]], system: str, tcond: str, split: str, root: Path) -> dict[str, str]:
    if system != "S3":
        return {}
    if split == "test":
        return load_s3_test_fact_covered(tcond=tcond)
    values: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        value = str(row.get("fact_covered", "")).strip().lower()
        if value not in {"yes", "no"}:
            raise ValueError(f"S3 {split} {tcond} has blank/partial Fact Covered for {row['qid']}/{row['repeat']}")
        values[row["qid"]].add(value)
    conflicts = sorted(qid for qid, vals in values.items() if len(vals) != 1)
    if conflicts:
        raise ValueError(f"S3 {split} {tcond} Fact Covered conflicts: {conflicts}")
    return {qid: next(iter(vals)) for qid, vals in values.items()}


def read_cell(folder: Path, root: Path, system: str, tcond: str, split: str) -> list[dict[str, Any]]:
    reviews, de_path = cs.source_files(folder)
    if len(reviews) != 2:
        raise ValueError(f"{folder.name}: expected two review workbooks, found {[p.name for p in reviews]}")
    review_rows = [r for path in reviews for r in cs.read_review(path, system)]
    by_key = {(r["model"], r["qid"], r["repeat"]): r for r in review_rows}
    if len(by_key) != len(review_rows):
        raise ValueError(f"{folder.name}: duplicate review keys")
    de = cs.read_deepeval(de_path)
    fact = fact_values(review_rows, system, tcond, split, root)
    output: list[dict[str, Any]] = []
    for model_key, model in MODELS.items():
        run = load_run_rows(split_sources(root, system, tcond, split, model_key), root, system, tcond, split, model_key)
        for (qid, repeat), meta in sorted(run.items(), key=lambda x: (x[0][0], x[0][1])):
            review = by_key.get((model, qid, repeat))
            if review is None:
                raise ValueError(f"{folder.name}: missing review row {model}/{qid}/{repeat}")
            if norm_answer(review["answer"]) != norm_answer(meta["answer"]):
                raise ValueError(f"answer mismatch {folder.name} {model}/{qid}/{repeat}")
            de_row = de.get((model, qid, repeat))
            if system != "S0" and de_row is None:
                raise ValueError(f"missing DeepEval {folder.name} {model}/{qid}/{repeat}")
            binary = de_row["label"] if de_row else None
            covered = fact.get(qid, "") if system == "S3" else ""
            human = review["final"]
            final = d191_final_label(system, meta["answer"], human, binary, covered)
            deep_final = d191_deepeval_label(system, meta["answer"], human, binary) if system != "S0" else human
            outcome = OUTCOME_CODES[cs.deep_outcome(deep_final, binary if binary in {"PASS", "FAIL"} else None, meta["answer"], human)]
            manual = cs.manual_s3_outcome(final, covered, human) if system == "S3" else ""
            output.append({
                "qid": qid, "split": split, "model": model_key, "system": system, "tcond": tcond,
                "repeat_index": repeat, "answer": norm_answer(meta["answer"]), "final_label": final, "outcome": outcome,
                "human_final_label": human, "deepeval_binary": binary or "", "deepeval_score": de_row.get("score", "") if de_row else "",
                "fact_covered": covered, "manual_outcome": manual, "run_id": meta["run_id"],
                "evidence_ids": meta["evidence_ids"], "evidence_hash": meta["evidence_hash"], "status": meta["status"],
                "label_source": "manual", "source_file": meta["source_file"],
            })
    return output


def read_v2_deepeval(path: Path) -> dict[tuple[str, str, str, str, int], dict[str, Any]]:
    out: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row.get("model", "")), str(row.get("system", "")).upper(), str(row.get("t_condition", row.get("tcond", ""))), str(row.get("qid", "")), int(row.get("answer_repeat_index", row.get("repeat_index", 0))))
            if key in out:
                raise ValueError(f"duplicate v2 DeepEval row {key}")
            if str(row.get("deepeval_label", "")) not in {"PASS", "FAIL"}:
                raise ValueError(f"invalid v2 DeepEval label for {key}")
            if not row.get("evidence_hash_matches", False):
                raise ValueError(f"v2 DeepEval evidence hash failed for {key}")
            out[key] = row
    return out


def cell_folder(root: Path, system: str, tcond: str, split: str) -> Path:
    if system == "S0":
        return root.parent / ("s0devtest" if split == "test" else "s0devcheck")
    return root.parent / f"locks{system[1:]}t{tcond[1:]}{'test' if split == 'test' else 'check'}"


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_model_keys(rows: list[dict[str, Any]], allowed_models: set[str]) -> None:
    invalid_models = sorted({str(r.get("model", "")) for r in rows if str(r.get("model", "")) not in allowed_models})
    if invalid_models:
        raise ValueError(f"model values not in config analysis.models: {invalid_models}")


def validate(rows: list[dict[str, Any]], split: str, *, n_questions: int | None = None, allowed_models: set[str] | None = None) -> None:
    expected_qids = n_questions if n_questions is not None else (154 if split == "test" else 22)
    expected = 10 * 2 * expected_qids * 5
    if len(rows) != expected:
        raise ValueError(f"expected {expected} rows, got {len(rows)}")
    keys = [(r["model"], f"{r['system']}-{r['tcond']}", r["qid"], int(r["repeat_index"])) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (model, arm, QID, repeat) rows")
    if allowed_models is not None:
        validate_model_keys(rows, allowed_models)
    for arm in ARMS:
        for model in MODELS:
            subset = [r for r in rows if (r["model"], r["system"], r["tcond"]) == (model, *arm)]
            if len(subset) != expected_qids * 5:
                raise ValueError(f"{model} {arm}: expected {expected_qids * 5} rows, got {len(subset)}")
            if any(r["status"] != "ok" for r in subset):
                raise ValueError(f"{model} {arm}: non-ok status")
    print(f"rows={len(rows)} arms=10 models=2 qids={expected_qids} repeats=5 validation=PASS")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-dev-tune", action="store_true")
    parser.add_argument("--s1s2-judge", choices=("v1", "v2"), default="v2")
    parser.add_argument("--deepeval-v2", type=Path, default=None, help="combined v2 S1/S2 DeepEval JSONL")
    args = parser.parse_args()
    root = args.root.resolve()
    config = load_config(root / "config.yaml")
    allowed_models = {str(value) for value in config.get("analysis", {}).get("models", [])}
    splits = ["test", "dev-check"]
    output = args.output.resolve() if args.output else root / "outputs/scored/scored_runs_final.csv"
    v2 = read_v2_deepeval(args.deepeval_v2.resolve()) if args.s1s2_judge == "v2" and args.deepeval_v2 else {}
    if args.s1s2_judge == "v2" and not v2:
        raise ValueError("--s1s2-judge v2 requires --deepeval-v2")
    rows: list[dict[str, Any]] = []
    for split in splits:
        for system, tcond in ARMS:
            cell_rows = read_cell(cell_folder(root, system, tcond, split), root, system, tcond, split)
            if args.s1s2_judge == "v2" and system in {"S1", "S2"}:
                for row in cell_rows:
                    key = (row["model"], system, tcond, row["qid"], int(row["repeat_index"]))
                    de = v2.get(key)
                    if de is None:
                        raise ValueError(f"missing v2 DeepEval row {key}")
                    row["deepeval_binary"] = de["deepeval_label"]
                    row["deepeval_score"] = de.get("deepeval_score", "")
                    row["deepeval_policy"] = de.get("deepeval_policy", "v2-s3-aligned-binary-pair-dedup-borderline")
                    row["final_label"] = d191_final_label(system, row["answer"], row["human_final_label"], row["deepeval_binary"], "")
                    deep_final = d191_deepeval_label(system, row["answer"], row["human_final_label"], row["deepeval_binary"])
                    row["outcome"] = OUTCOME_CODES[cs.deep_outcome(deep_final, row["deepeval_binary"], row["answer"], row["human_final_label"])]
                
            rows.extend(cell_rows)
    validate(rows, "test", n_questions=176, allowed_models=allowed_models)
    if args.s1s2_judge == "v2":
        for row in rows:
            row.setdefault("deepeval_policy", "")
    write_rows(rows, output)
    print(f"wrote={output}")
    if args.include_dev_tune:
        tune_rows: list[dict[str, Any]] = []
        for system, tcond in ARMS:
            tune_folder = root.parent / ("locks0" if system == "S0" else f"locks{system[1:]}t{tcond[1:]}")
            tune_rows.extend(read_cell(tune_folder, root, system, tcond, "dev-tune"))
        validate(tune_rows, "dev-tune", n_questions=44, allowed_models=allowed_models)
        tune_out = root / "outputs/scored/scored_runs_devtune.csv"
        write_rows(tune_rows, tune_out)
        print(f"devtune_rows={len(tune_rows)} wrote={tune_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
