"""DeepEval second-opinion audit for an existing S3 KG run.

Only the KG fact lines named by each run row are sent as retrieval context. Gold,
fact mappings, and the full KG are never included in the judge prompt.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepeval.metrics import GEval  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, LLMTestCaseParams  # noqa: E402

from src.config import load_config  # noqa: E402
from src.evidence import evidence_sha256, evidence_text  # noqa: E402
from src.kg.query import KnowledgeGraph  # noqa: E402
from src.llm import LLMClient  # noqa: E402


class RepoJudge(DeepEvalBaseLLM):
    def __init__(self, client: LLMClient, model_key: str = "B") -> None:
        self.client = client
        self.model_key = model_key
        self.judge_repeat = 0

    def load_model(self):
        return self

    def generate(self, prompt: str, schema: Any = None) -> str:
        result = self.client.generate(
            model_key=self.model_key,
            prompt=prompt,
            thinking_level="low",
            repeat_index=self.judge_repeat,
            max_output_tokens=512,
            cache_namespace="deepeval_s3_support:binary-v1",
        )
        return result.text

    async def a_generate(self, prompt: str, schema: Any = None) -> str:
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        names = {"A": "repo-gemini-3.5-flash-lite-judge", "B": "repo-gpt-5.6-luna-judge"}
        return names[self.model_key]


def load_questions(path: Path, split: str = "dev-tune") -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {
            str(row["qid"]): row for row in csv.DictReader(handle)
            if row.get("split") == split
        }


def load_fact_lines(config: dict[str, Any]) -> dict[str, str]:
    kg = KnowledgeGraph.from_config(config, ROOT)
    rules = config.get("kg", {})
    return {
        fact.fact_id: fact.evidence_line(
            undated_suffix=bool(rules.get("evidence_undated_suffix", True)),
            attribute_display=str(rules.get("evidence_attribute_display", "raw")),
        )
        for fact in kg._facts
    }  # read-only audit view; mirror S3's configured evidence formatting


def load_s3_rows(run_paths: Sequence[Path], questions: dict[str, dict[str, str]],
                 fact_lines: dict[str, str], wanted_qids: set[str] | None = None,
                 tcond: str = "T2", repeat_index: int = 0,
                 split: str = "dev-tune") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for run_path in run_paths:
        for line in run_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            qid = str(item.get("qid", ""))
            if qid not in questions or str(item.get("split")) != split:
                continue
            if str(item.get("tcond", "")) != tcond:
                continue
            if wanted_qids is not None and qid not in wanted_qids:
                continue
            if str(item.get("system", "")).lower() != "s3":
                raise ValueError(f"{run_path.name}: row {qid} is not an S3 row")
            # One original row per QID for the requested answer repeat.
            repeat = int(item.get("repeat_index", 0) or 0)
            if qid in seen or repeat != repeat_index:
                continue
            ids = [str(value) for value in item.get("evidence_ids", [])]
            missing = [fact_id for fact_id in ids if fact_id not in fact_lines]
            if missing:
                raise ValueError(f"{qid}: unknown KG evidence ids: {missing[:5]}")
            evidence = [fact_lines[fact_id] for fact_id in ids]
            stored_hash = str(item.get("evidence_sha256", ""))
            actual_hash = evidence_sha256(evidence)
            rows.append({
                "qid": qid,
                "question": questions[qid]["question"],
                "gold": questions[qid].get("gold", ""),
                "llm_answer": str(item.get("answer") or ""),
                "evidence_ids": ids,
                # Use the repository's canonical separator so the stored run hash
                # is checked against exactly the text originally sent to S3.
                "evidence_text": evidence_text([{"id": fact_id, "text": text}
                                                 for fact_id, text in zip(ids, evidence)]),
                "evidence_hash_matches": not stored_hash or stored_hash == actual_hash,
                "run_id": item.get("run_id"),
                "t_condition": item.get("tcond"),
                "model": item.get("model"),
            })
            seen.add(qid)
    expected = len(wanted_qids) if wanted_qids is not None else len(questions)
    if len(rows) != expected:
        expected_label = f"all {len(questions)}" if wanted_qids is None else str(sorted(wanted_qids))
        raise ValueError(f"expected {expected_label} original {split} S3 rows, got {len(rows)}")
    return rows


def load_batch_rows(batch_root: Path, questions: dict[str, dict[str, str]],
                    fact_lines: dict[str, str], prefix: str,
                    wanted_qids: set[str] | None = None,
                    tcond: str = "T2") -> list[dict[str, Any]]:
    """Read v3 batch_diag outputs, selecting only original S3-T2 rows."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for result_path in sorted(batch_root.glob(f"{prefix}-Q*/results.jsonl")):
        for line in result_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            qid = str(item.get("qid", ""))
            if (qid not in questions or str(item.get("split", "dev-tune")) != "dev-tune"
                    or str(item.get("form", "")) != "original"
                    or str(item.get("system", "")).lower() != "s3"
                    or str(item.get("tcond", "")) != tcond):
                continue
            if wanted_qids is not None and qid not in wanted_qids:
                continue
            if qid in seen:
                continue
            ids = [str(value) for value in item.get("sent_fact_ids", [])]
            missing = [fact_id for fact_id in ids if fact_id not in fact_lines]
            if missing:
                raise ValueError(f"{qid}: unknown KG evidence ids: {missing[:5]}")
            evidence = [fact_lines[fact_id] for fact_id in ids]
            rows.append({
                "qid": qid,
                "question": questions[qid]["question"],
                "gold": questions[qid].get("gold", ""),
                "llm_answer": str(item.get("answer") or ""),
                "evidence_ids": ids,
                "evidence_text": evidence_text([{"id": fact_id, "text": text}
                                                 for fact_id, text in zip(ids, evidence)]),
                "evidence_hash_matches": True,
                "run_id": prefix,
                "t_condition": "T2",
                "model": "gemini-3.5-flash-lite",
            })
            seen.add(qid)
    expected = len(wanted_qids) if wanted_qids is not None else 44
    if len(rows) != expected:
        requested = sorted(wanted_qids) if wanted_qids is not None else "all 44"
        raise ValueError(f"expected {requested} original dev-tune S3-T2 rows, got {len(rows)}")
    return rows


def label_score(score: float | None) -> str:
    """Apply DeepEval's original binary threshold (0.5 inclusive)."""
    return "PASS" if score is not None and score >= 0.5 else "FAIL"


def majority_label(labels: list[str]) -> str:
    """Return the binary majority for one or three judge results."""
    if len(labels) == 1:
        return labels[0]
    return "PASS" if labels.count("PASS") >= 2 else "FAIL"


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-file", type=Path, action="append",
                        help="Existing S3 JSONL; repeat for split files containing the 44 rows")
    source.add_argument("--batch-root", type=Path,
                        help="outputs/batch_diag directory containing v3 batch results")
    parser.add_argument("--batch-prefix", default="BD-gemini-5form-s0s3-20261029",
                        help="batch directory prefix; only original S3-T2 rows are selected")
    parser.add_argument("--qid", action="append", help="Audit one or more QIDs instead of all 44")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--questions", type=Path, default=ROOT / "data" / "questions.csv")
    parser.add_argument("--judge-model-key", choices=("A", "B"), default="B",
                        help="Judge model key: B (GPT Luna) for Gemini answers; A for GPT answers")
    parser.add_argument("--tcond", choices=("T0", "T1", "T2"), default="T2")
    parser.add_argument("--repeat-index", type=int, choices=range(5), default=0,
                        help="Answer repeat to audit (0–4); one original row per QID")
    parser.add_argument("--split", choices=("dev-tune", "dev-check", "test"), default="dev-tune",
                        help="Benchmark split in the run file (default: dev-tune)")
    args = parser.parse_args()
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    config = load_config(ROOT / "config.yaml")
    questions = load_questions(args.questions, split=args.split)
    fact_lines = load_fact_lines(config)
    wanted_qids = set(args.qid) if args.qid else None
    if wanted_qids and not wanted_qids.issubset(questions):
        unknown = sorted(wanted_qids - set(questions))
        raise ValueError(f"QID(s) are not {args.split} questions: {unknown}")
    rows = (load_s3_rows(args.run_file, questions, fact_lines, wanted_qids, args.tcond,
                         args.repeat_index, args.split)
            if args.run_file else load_batch_rows(args.batch_root, questions, fact_lines,
                                                  args.batch_prefix, wanted_qids, args.tcond))
    judge = RepoJudge(LLMClient(config, project_root=ROOT), model_key=args.judge_model_key)
    metric = GEval(
        name="S3KGFactSupport",
        criteria=(
            "Judge only whether the actual answer is supported by the supplied atomic KG facts. "
            "Use no outside knowledge and do not use the Gold field. Check entity, attribute, "
            "value, units, polarity, and any explicit temporal relation in the question. "
            "A direct statement or simple multi-fact derivation is support. If facts are "
            "missing, contradictory, wrong-side of the date, or the relation is ambiguous, "
            "do not call it fully supported."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT,
                           LLMTestCaseParams.RETRIEVAL_CONTEXT],
        model=judge,
        threshold=0.5,
    )
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        case = LLMTestCase(input=row["question"], actual_output=row["llm_answer"],
                           retrieval_context=[row["evidence_text"]])
        scores: list[float | None] = []
        labels: list[str] = []
        reasons: list[str | None] = []
        judge.judge_repeat = 0
        metric.measure(case)
        scores.append(metric.score)
        labels.append(label_score(metric.score))
        reasons.append(metric.reason)
        if metric.score is not None and 0.3 <= metric.score <= 0.7:
            for repeat in (1, 2):
                judge.judge_repeat = repeat
                metric.measure(case)
                scores.append(metric.score)
                labels.append(label_score(metric.score))
                reasons.append(metric.reason)
        label = majority_label(labels)
        usable_scores = [value for value in scores if value is not None]
        score = sum(usable_scores) / len(usable_scores) if usable_scores else None
        output_rows.append({
            "qid": row["qid"], "question": row["question"], "gold": row["gold"],
            "llm_answer": row["llm_answer"], "evidence_ids": row["evidence_ids"],
            "evidence_hash_matches": row["evidence_hash_matches"],
            "deepeval_score": score, "deepeval_scores": scores,
            "deepeval_label": label, "deepeval_pass": label == "PASS",
            "deepeval_reason": reasons[-1] if reasons else None,
            "deepeval_repeats": len(scores),
            "deepeval_policy": "binary-v1-pair-dedup-borderline-v1",
            "answer_repeat_index": args.repeat_index,
            "run_id": row["run_id"], "t_condition": row["t_condition"],
            "model": row["model"],
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in output_rows) + "\n",
                           encoding="utf-8")
    counts = {label: sum(row["deepeval_label"] == label for row in output_rows)
              for label in ("PASS", "FAIL")}
    print(json.dumps({"records": len(output_rows), "output": str(args.output),
                      "judge": judge.get_model_name(), **counts,
                      "threshold": 0.5,
                      "rule": "score >= 0.5 PASS; score < 0.5 FAIL"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
