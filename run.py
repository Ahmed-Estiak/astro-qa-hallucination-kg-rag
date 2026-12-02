from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import load_config
from src.data import load_questions
from src.llm import LLMClient, ToolUseDetected
from src.systems.s0 import build_s0_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an astronomy QA experiment system.")
    parser.add_argument("--system", choices=["s0"], required=True)
    parser.add_argument("--model", choices=["A", "B"], required=True)
    parser.add_argument("--questions", default=None)
    parser.add_argument("--split", default="all")
    parser.add_argument("--thinking-level", choices=["low", "medium"], required=True)
    parser.add_argument("--repeat-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    project_root = config_path.parent
    config = load_config(config_path)
    prompt_version = str(config["generation"].get("prompt_version", "v1"))
    questions_path = project_root / (args.questions or config["paths"]["questions"])
    questions = load_questions(questions_path, split=args.split)
    if args.limit is not None:
        questions = questions[: args.limit]
    if not questions:
        raise ValueError("No questions selected")

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = project_root / output_path
    else:
        output_path = (
            project_root
            / config["paths"]["outputs"]
            / args.model
            / f"{args.system}_none_{args.split}_{run_id}.jsonl"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite output: {output_path}")

    client = LLMClient(config, project_root=project_root)
    errors = 0
    with output_path.open("x", encoding="utf-8") as handle:
        for question in questions:
            prompt = build_s0_prompt(question.question, prompt_version)
            record = {
                "run_id": run_id,
                "qid": question.qid,
                "question": question.question,
                "system": args.system,
                "tcond": "none",
                "split": args.split,
                "model_key": args.model,
                "repeat_index": args.repeat_index,
                "prompt_version": prompt_version,
            }
            try:
                result = client.generate(
                    model_key=args.model,
                    prompt=prompt,
                    thinking_level=args.thinking_level,
                    repeat_index=args.repeat_index,
                    max_output_tokens=config["model_check"]["max_output_tokens"],
                    cache_namespace=f"{run_id}_{prompt_version}",
                )
                record.update(result.public_dict())
                record["status"] = "ok"
            except Exception as exc:
                errors += 1
                record.update(
                    {
                        "status": "tool_use_detected" if isinstance(exc, ToolUseDetected) else "error",  
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
    print(f"Wrote {len(questions)} rows to {output_path}")
    print(f"Errors: {errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
