"""Optional six-row DeepEval second opinion; never writes benchmark labels."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepeval import evaluate
from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from src.config import load_config
from src.evidence import EVIDENCE_SEPARATOR, evidence_sha256, evidence_text
from src.llm import LLMClient
DEFAULT_QIDS = ["Q28:p2", "Q53:original", "Q114:p1", "Q137:original", "Q148:original", "Q220:p2"]


def label_score(score: float | None) -> str:
    """Apply DeepEval's original binary threshold (0.5 inclusive).

    A missing score is fail-closed.  Judge JSON is retried and validated before
    this point, so ``None`` means the record did not obtain a usable judgment;
    it must not create a third outcome category.
    """
    return "PASS" if score is not None and score >= 0.5 else "FAIL"


def majority_label(labels: list[str]) -> str:
    """Return the binary majority for one or three judge results."""
    if len(labels) == 1:
        return labels[0]
    return "PASS" if labels.count("PASS") >= 2 else "FAIL"


class RepoJudge(DeepEvalBaseLLM):
    def __init__(self, client: LLMClient, model_key: str = "B",
                 cache_namespace: str = "deepeval_support_pilot") -> None:
        self.client = client
        self.model_key = model_key
        self.cache_namespace = cache_namespace
        self.judge_repeat = 0
        self.call_stats: list[dict[str, float | int]] = []

    def load_model(self):
        return self

    @staticmethod
    def _normalise_json(text: str, schema: Any = None) -> str:
        """Return strict JSON for DeepEval, accepting each requested schema."""
        candidate = str(text or "").strip()
        if candidate.startswith("```"):
            lines = candidate.splitlines()
            if lines and lines[0].lstrip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            candidate = "\n".join(lines).strip()
        start, end = candidate.find("{"), candidate.rfind("}")
        if start >= 0 and end > start:
            candidate = candidate[start:end + 1]
        payload = json.loads(candidate)
        if not isinstance(payload, dict):
            raise ValueError("judge JSON must be an object")
        fields = getattr(schema, "model_fields", None) or getattr(schema, "__fields__", None) or {}
        wants_steps = "steps" in fields and "score" not in fields
        if wants_steps:
            if "steps" not in payload or not isinstance(payload["steps"], list):
                raise ValueError("judge JSON must be an object containing steps")
            return json.dumps(payload, ensure_ascii=False)
        if "score" not in payload:
            raise ValueError("judge JSON must be an object containing score")
        try:
            score = float(payload["score"])
        except (TypeError, ValueError) as exc:
            raise ValueError("judge JSON score must be numeric") from exc
        # DeepEval GEval consumes the judge's raw 0–10 score and normalises it
        # to 0–1 internally before exposing metric.score.
        if not 0 <= score <= 10:
            raise ValueError("judge JSON score must be between 0 and 10")
        if "reason" in payload and not isinstance(payload["reason"], str):
            payload["reason"] = str(payload["reason"])
        return json.dumps(payload, ensure_ascii=False)

    def generate(self, prompt: str, schema: Any = None) -> str:
        last_error: Exception | None = None
        for attempt in range(2):
            retry_prompt = prompt
            namespace = self.cache_namespace
            if attempt:
                retry_prompt += (
                    "\n\nRETRY: Return only one valid JSON object with numeric score "
                    "between 0 and 10 and a string reason. Do not use Markdown fences or extra text."
                )
                namespace = f"{self.cache_namespace}:json-retry"
            result = self.client.generate(
                model_key=self.model_key,
                prompt=retry_prompt,
                thinking_level="low",
                repeat_index=self.judge_repeat * 2 + attempt,
                max_output_tokens=512,
                cache_namespace=namespace,
            )
            self.call_stats.append({
                "input_tokens": int(result.usage.get("input_tokens", 0)),
                "output_tokens": int(result.usage.get("output_tokens", 0)),
                "total_tokens": int(result.usage.get("total_tokens", 0)),
                "estimated_cost_usd": float(result.estimated_cost_usd),
            })
            try:
                return self._normalise_json(result.text, schema)
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = exc
        raise ValueError(f"judge returned invalid JSON after retry: {last_error}")

    async def a_generate(self, prompt: str, schema: Any = None) -> str:
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        names = {"A": "repo-gemini-3.5-flash-lite-judge", "B": "repo-gpt-5.6-luna-judge"}
        return names[self.model_key]


def load_rows(path: Path, wanted: set[str]) -> list[dict[str, Any]]:
    rows = []
    # PowerShell's Windows UTF-8 writer may include a BOM; accept both forms.
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = f"{row['qid']}:{row['form']}"
        if key in wanted:
            rows.append(row)
    return rows


def load_s2_run(path: Path, chunks_path: Path, questions_path: Path,
                repeat_index: int = 0, split: str = "dev-tune") -> list[dict[str, Any]]:
    questions: dict[str, str] = {}
    with questions_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == split:
                questions[str(row["qid"])] = str(row["question"])
    chunks: dict[str, str] = {}
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            chunks[str(item["chunk_id"])] = str(item.get("text") or item.get("body") or "")
    out = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        qid = str(item["qid"])
        if qid not in questions or str(item.get("split")) != split:
            continue
        if int(item.get("repeat_index", 0) or 0) != repeat_index:
            continue
        evidence_ids = [str(cid) for cid in item.get("evidence_ids", [])]
        missing = [cid for cid in evidence_ids if cid not in chunks]
        if missing:
            raise ValueError(f"{qid}: unknown evidence ids: {missing[:5]}")
        evidence_items = [{"id": cid, "text": chunks[cid]} for cid in evidence_ids]
        evidence = [chunks[cid] for cid in evidence_ids]
        stored_hash = str(item.get("evidence_sha256", ""))
        actual_hash = evidence_sha256(evidence)
        if not stored_hash or stored_hash != actual_hash:
            raise ValueError(f"{qid}: evidence sha256 mismatch (stored={stored_hash}, rebuilt={actual_hash})")
        out.append({
            "qid": qid,
            "form": "original",
            "question": questions[qid],
            "llm_answer": str(item.get("answer") or ""),
            "prompt_evidence_text": evidence_text(evidence_items),
            "evidence_sha256": actual_hash,
            "evidence_hash_matches": True,
            "deterministic_support": "",
            "run_id": item.get("run_id"),
            "system": item.get("system"),
            "t_condition": item.get("tcond"),
            "model": item.get("model"),
            "evidence_count": len(evidence),
            "answer_repeat_index": repeat_index,
        })
    # The questions file is the source of truth for every supported split.
    expected = len(questions)
    if len(out) != expected:
        raise ValueError(f"expected {expected} original {split} rows, got {len(out)}")
    return out


def load_input_rows(path: Path) -> list[dict[str, Any]]:
    """Load preselected, already rebuilt rows for a pilot/full audit."""
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            if not row.get("evidence_hash_matches", False):
                raise ValueError(f"{row.get('qid')}: input row failed evidence hash check")
            rows.append(row)
    return rows


V1_CRITERIA = (
    "Decide whether the actual answer's factual claim is supported by the supplied retrieval context. "
    "Use only the context, not outside knowledge. Direct statements and simple derivations are support. "
    "If the context is contradictory or insufficient, score it as not fully supported."
)
V2_CRITERIA = (
    "Judge only whether the actual answer is supported by the supplied evidence passages. "
    "Use no outside knowledge and do not use the Gold field. Check entity, attribute, "
    "value, units, polarity, and any explicit temporal relation in the question. "
    "A direct statement or simple multi-fact derivation is support. If facts are "
    "missing, contradictory, wrong-side of the date, or the relation is ambiguous, "
    "do not call it fully supported."
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qforms", nargs="*", default=DEFAULT_QIDS)
    parser.add_argument("--run-file", type=Path, help="Existing S1/S2 run JSONL; evaluates original rows")
    parser.add_argument("--input-file", type=Path, help="Preselected rows with rebuilt evidence (pilot/full audit)")
    parser.add_argument("--split", choices=("dev-tune", "dev-check", "test"), default="dev-tune",
                        help="Benchmark split in the run file (default: dev-tune)")
    parser.add_argument("--repeat-index", type=int, choices=range(5), default=0,
                        help="Answer repeat to audit (0–4); one original row per QID")
    parser.add_argument("--chunks", type=Path, default=ROOT / "data" / "corpus" / "chunks.jsonl")
    parser.add_argument("--questions", type=Path, default=ROOT / "data" / "questions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "audit" / "deepeval_support_pilot.jsonl")
    parser.add_argument("--judge-model-key", choices=("A", "B"), default="B",
                        help="Judge model key: B (GPT Luna) for Gemini answers; A for GPT answers")
    parser.add_argument("--cache-namespace", default="deepeval_support:v2-s3-aligned-binary-pair-dedup-borderline")
    parser.add_argument("--criterion-version", choices=("v1", "v2-s3-aligned"), default="v2-s3-aligned")
    parser.add_argument("--resume", action="store_true", help="reuse completed rows already present in --output")
    args = parser.parse_args()
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    config = load_config(ROOT / "config.yaml")
    if args.input_file:
        rows = load_input_rows(args.input_file)
    elif args.run_file:
        rows = load_s2_run(args.run_file, args.chunks, args.questions, args.repeat_index, args.split)
    else:
        rows = load_rows(ROOT / "data" / "audit" / "devtune_44_support.jsonl", set(args.qforms))
        if len(rows) != len(args.qforms):
            raise ValueError(f"requested {len(args.qforms)} records, found {len(rows)}")
    judge = RepoJudge(LLMClient(config, project_root=ROOT), model_key=args.judge_model_key,
                      cache_namespace=args.cache_namespace)
    metric = GEval(
        name="RAGEvidenceSupport" if args.criterion_version == "v2-s3-aligned" else "PromptEvidenceSupport",
        criteria=V2_CRITERIA if args.criterion_version == "v2-s3-aligned" else V1_CRITERIA,
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.RETRIEVAL_CONTEXT],
        model=judge,
        threshold=0.5,
    )
    out = []
    existing: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    if args.resume and args.output.exists():
        for line in args.output.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                item = json.loads(line)
                existing[(str(item.get("model")), str(item.get("system")), str(item.get("t_condition")), str(item.get("qid")), int(item.get("answer_repeat_index", 0)))] = item
    for row in rows:
        key = (str(row.get("model")), str(row.get("system")), str(row.get("t_condition")), str(row.get("qid")), int(row.get("answer_repeat_index", args.repeat_index)))
        if key in existing:
            out.append(existing[key])
            continue
        case = LLMTestCase(
            input=row["question"],
            actual_output=row["llm_answer"],
            retrieval_context=[row["prompt_evidence_text"]],
        )
        # One judgment per unique question/answer/evidence/judge pair.  A
        # borderline first score gets two additional, separately cached judge
        # attempts and the binary majority is the final label.
        scores: list[float | None] = []
        labels: list[str] = []
        reasons: list[str | None] = []
        judge.judge_repeat = 0
        malformed_retries = 0
        try:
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
        except ValueError as exc:
            # A malformed judge response is retried inside RepoJudge. If both
            # attempts fail, fail closed and continue the audit rather than
            # aborting the whole cell.
            malformed_retries = 1
            scores = [None]
            labels = ["FAIL"]
            reasons = [f"fail-closed after malformed judge JSON: {exc}"]
        label = majority_label(labels)
        usable_scores = [score for score in scores if score is not None]
        final_score = (sum(usable_scores) / len(usable_scores)) if usable_scores else None
        item = {
            "qid": row["qid"], "form": row["form"], "question": row["question"],
            "old_label": row.get("old_label"), "stratum": row.get("stratum"),
            "llm_answer": row["llm_answer"],
            "deterministic_support": row.get("deterministic_support") or row.get("prompt_support", {}).get("support_status", ""),
            "deepeval_score": final_score,
            "deepeval_scores": scores,
            "deepeval_label": label,
            "deepeval_pass": label == "PASS",
            "deepeval_reason": reasons[-1] if reasons else None,
            "deepeval_repeats": len(scores),
            "malformed_json_retries": malformed_retries,
            "run_id": row.get("run_id"),
            "system": row.get("system"),
            "t_condition": row.get("t_condition"),
            "model": row.get("model"),
            "evidence_count": row.get("evidence_count"),
            "deepeval_policy": f"{args.criterion_version}-binary-pair-dedup-borderline",
            "answer_repeat_index": row.get("answer_repeat_index", args.repeat_index),
            "evidence_sha256": row.get("evidence_sha256"),
            "evidence_hash_matches": row.get("evidence_hash_matches", False),
        }
        out.append(item)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total_usage = {
        field: sum(item[field] for item in judge.call_stats)
        for field in ("input_tokens", "output_tokens", "total_tokens", "estimated_cost_usd")
    }
    for item in out:
        item["pilot_total_judge_usage"] = total_usage
    args.output.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    counts = {label: sum(row["deepeval_label"] == label for row in out)
              for label in ("PASS", "FAIL")}
    print(json.dumps({"records": len(out), "output": str(args.output),
                      "model": judge.get_model_name(), "counts": counts,
                      "threshold": 0.5, "rule": "score >= 0.5 PASS; score < 0.5 FAIL",
                      "judge_calls": len(judge.call_stats), "usage": total_usage,
                      "cost_per_judgment_usd": total_usage["estimated_cost_usd"] / len(judge.call_stats) if judge.call_stats else 0.0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
