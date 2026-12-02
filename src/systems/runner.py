"""Common runner for the grounded systems S1/S2/S3 (proposal §6.7, §7.4).

`run_system(system, tcond, split, model, repeats)`:
- questions only from `src.data.load_questions` (qid, text, split — no evaluation data);
- per question: one shared analysed budget decision (same for every system and
  T-condition): closed-class questions use their registry candidates; every other question uses
  the analysed named entities after registry/series expansion, excluding reference entities. The
  runner analyses every question once with the KG registry, so S1, S2 and S3 get the same budget.
  Option (`retrieval.selection: top_k`): the selectors get the shared `retrieval.word_cap`
  instead (S1/S2 pick K units, S3 drops its last facts above the cap); budget n is still logged and
  S2 uses it for K(q). `selection.word_cap_hit` is logged on every row (S3: its `capped` flag).
  Evidence is selected once by the system's selector, prompt = the one grounded
  template (`src.systems.grounded.build_prompt`), then **exactly one** `LLMClient.generate` call per
  repeat (repeat_index in the cache key; thinking level and max tokens from `generation:`). A truncation retry inside `src/llm.py` is part of that one call;
- one JSON row per question × repeat in `outputs/<model>/<system>_<tcond>_<split>[_<run_id>].jsonl`
  with the evidence ids + sha256 only (never evidence text);
- / each row carries `record_successor_fallback` (S3 selection flag; False for S1/S2) and
  `<output>.manifest.json` beside the output counts the questions where it fired.
  The row flag and that count also cover the empty-group successor (the selection's
  `empty_group_successors` non-empty); the manifest also counts the new rule alone
  (`empty_group_successor_count` / `_qids`). With `kg.t2_empty_group_successor` off both equal the record-successor counts.
- Evidence-route flags (generic, for error analysis): every row carries `empty_group_successor`
  (fired) and `evidence_routes`, a {route: n} map of the extra evidence routes that fired
  for that selection (`EVIDENCE_ROUTES` below: record successor, empty-group successor,
  reverse-neighbour subjects, appended record facts). A new route is one entry in that
  table. The manifest sums them in `evidence_route_counts` (questions where each route fired).
  `record_successor_fallback` keeps its earlier meaning (or fired) for compatibility.

CLI: `python -m src.systems.runner --system s2 --tcond T1 --split dev --model A [--repeats N]`.
`--mock` swaps the provider for `MockProvider` (dry run, no API calls).

`run_system_models(..., models=("A", "B"))` is the opt-in multi-model path. It prepares each
question once (analysis, selection, evidence record and prompt) and then passes that same in-memory
prepared input to each model. Calls remain separate for every model × repeat, and `repeat_index`
continues to distinguish the five experimental repeats in `LLMClient`'s cache key.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from src.analysis_q import QuestionAnalyzer
from src.config import load_config
from src.data import load_questions
from src.llm import LLMClient, ToolUseDetected
from src.retrieval.budget import budget_for_analysis
from src.retrieval.topk import TopKSettings, selection_of
from src.systems.grounded import (
    GROUNDED_SYSTEMS,
    SYSTEM_TCONDS,
    Selection,
    build_prompt,
    record_of,
    sha256_text,
)
from src.systems.mock import MockProvider

# Keys of every output row (status "ok"); error rows carry error_type/error instead of the answer.
ROW_KEYS = (
    "run_id", "qid", "split", "system", "tcond", "model_key", "model", "repeat_index",
    "evidence_ids", "evidence_sha256", "n_evidence", "budget_words", "budget_used",
    "prompt_sha256", "prompt_version", "answer", "status", "truncated", "finish_reason", "attempt", "cache_hit",
    "thinking_level", "usage", "estimated_cost_usd", "billed_cost_usd", "timings", "selection",
    "record_successor_fallback", "empty_group_successor", "evidence_routes",
)

# Extra evidence routes of a selection audit → number of items they added (0 = did not fire).
# Generic: S1/S2 audits have none of these keys, so every count is 0 there.
EVIDENCE_ROUTES: dict[str, Any] = {
    "record_successor": lambda a: int(bool(a.get("record_successor_fallback"))),
    "empty_group_successor": lambda a: len(a.get("empty_group_successors") or ()),
    "reverse_neighbour_subjects": lambda a: len((a.get("reverse_neighbours") or {}).get("subjects") or ()),
    "record_appended": lambda a: int(a.get("record_appended") or 0),
}


def evidence_routes(audit: Mapping[str, Any]) -> dict[str, int]:
    """{route: n} for the extra evidence routes in one selection audit (see EVIDENCE_ROUTES)."""
    return {name: int(fn(audit)) for name, fn in EVIDENCE_ROUTES.items()}


class Selector(Protocol):
    name: str

    def select(self, question: str, tcond: str, budget_words: int) -> Selection: ...


@dataclass(frozen=True)
class PreparedQuestion:
    """One question's model-independent grounded input, retained in memory only."""

    prompt: str
    base: dict[str, Any]
    selection_ms: float


@dataclass(frozen=True)
class PreparedSystemRun:
    """Reusable preparation for one system × T-condition × split."""

    system: str
    tcond: str
    split: str
    prompt_version: str
    questions: tuple[PreparedQuestion, ...]


def check_condition(system: str, tcond: str) -> None:
    if system not in GROUNDED_SYSTEMS:
        raise ValueError(f"unknown grounded system {system!r}; expected one of {GROUNDED_SYSTEMS}")
    if tcond not in SYSTEM_TCONDS[system]:
        raise ValueError(f"{system} runs under {SYSTEM_TCONDS[system]}, not {tcond!r}")


def build_analyzer(config: Mapping[str, Any], root: str | Path = ".") -> QuestionAnalyzer:
    """Shared question analysis with the built KG registry (category → candidates)."""
    from src.kg.query import KnowledgeGraph

    return QuestionAnalyzer.from_config(config, KnowledgeGraph.from_config(config, root=Path(root)))


def build_selector(system: str, config: Mapping[str, Any], root: str | Path = ".",
                   analyzer: QuestionAnalyzer | None = None) -> Selector:
    """Selector from config: S1/S2 load the chunk store + bge-m3 index, S3 the built KG. S2/S3 get
    the shared `analyzer` (registry candidates, attribute, target range)."""
    root = Path(root)
    if system in ("s1", "s2"):
        from src.retrieval.retrieve import Retriever
        from src.systems.s1 import S1
        from src.systems.s2 import S2

        retriever = Retriever.from_config(config, root=root)
        pool_size = int(config["retrieval"]["pool_size"])
        selection = selection_of(config)
        topk = TopKSettings.from_config(config) if selection == "top_k" else None
        if system == "s1":
            return S1(retriever, pool_size=pool_size, selection=selection, topk=topk, temporal=config["temporal"],
                      analyzer=analyzer)
        return S2(retriever, config["temporal"], pool_size=pool_size,
                  pool_factor=float(config["systems"]["s2_pool_factor"]), analyzer=analyzer,
                  rounds=int(config["systems"]["s2_round_robin_rounds"]), selection=selection, topk=topk,
                  budget_settings=config["retrieval"]["budget"],
                  predicate_all_synonyms=bool(config["retrieval"].get("s2_predicate_all_synonyms", False)),
                  entity_adjectives=bool(config["retrieval"].get("s2_entity_adjectives", False)))
    if system == "s3":
        from src.kg.query import KnowledgeGraph
        from src.systems.s3 import S3

        return S3(KnowledgeGraph.from_config(config, root=root), config["temporal"], analyzer=analyzer)
    raise ValueError(f"unknown grounded system {system!r}")


def output_path(config: Mapping[str, Any], root: str | Path, system: str, tcond: str, split: str,
                model: str, run_id: str | None = None) -> Path:
    name = f"{system}_{tcond}_{split}" + (f"_{run_id}" if run_id else "")
    return Path(root) / config["paths"]["outputs"] / model / f"{name}.jsonl"


def prepare_system_run(
    system: str,
    tcond: str,
    split: str,
    *,
    config: Mapping[str, Any],
    root: str | Path = ".",
    selector: Selector | None = None,
    analyzer: QuestionAnalyzer | None = None,
    questions_path: str | Path | None = None,
    limit: int | None = None,
) -> PreparedSystemRun:
    """Prepare model-independent grounded inputs once for later one- or multi-model execution."""
    check_condition(system, tcond)
    top_k = selection_of(config) == "top_k"
    if system == "s1" and not top_k and tcond != "none":
        raise ValueError("S1 runs under T0/T1/T2 only with retrieval.selection: top_k")
    root = Path(root)
    questions = load_questions(root / (questions_path or config["paths"]["questions"]), split=split)
    if limit is not None:
        questions = questions[:limit]
    if not questions:
        raise ValueError(f"no questions in split {split!r}")
    analyzer = analyzer or build_analyzer(config, root)
    selector = selector or build_selector(system, config, root, analyzer)
    if selector.name != system:
        raise ValueError(f"selector {selector.name!r} does not match system {system!r}")
    prompt_version = str(config["generation"].get("prompt_version", "v1"))
    budget_settings = config["retrieval"]["budget"]
    prepared: list[PreparedQuestion] = []

    for question in questions:
        analysis = analyzer.analyze(question.question)
        budget_decision = budget_for_analysis(analysis, budget_settings)
        budget = int(config["retrieval"]["word_cap"]) if top_k else budget_decision.words
        started = time.perf_counter()
        selection = selector.select(question.question, tcond, budget)
        selection_ms = round((time.perf_counter() - started) * 1000.0, 3)
        if selection.budget_used > budget:
            raise RuntimeError(f"{system} exceeded the evidence budget for {question.qid}")
        prompt = build_prompt(question.question, selection.items, prompt_version)
        record = record_of(selection.items)
        base = {
            "qid": question.qid,
            "split": question.split,
            "system": system,
            "tcond": tcond,
            "evidence_ids": record["ids"],
            "evidence_sha256": record["sha256"],
            "n_evidence": len(selection.items),
            "budget_words": budget,
            "budget_used": selection.budget_used,
            "prompt_sha256": sha256_text(prompt),
            "prompt_version": prompt_version,
            "record_successor_fallback": bool(selection.audit.get("record_successor_fallback", False)
                                              or selection.audit.get("empty_group_successors")),
            "empty_group_successor": bool(selection.audit.get("empty_group_successors")),
            "evidence_routes": evidence_routes(selection.audit),
            "selection": {**selection.audit,
                          "word_cap_hit": bool(selection.audit.get("word_cap_hit", selection.audit.get("capped", False)))
                          if top_k else False,
                          "budget_basis": {
                "n_candidates": len(analysis.candidates),
                "n_reference_entities": len(analysis.evidence_names) - len(analysis.candidates),
                "registry_categories": list(analysis.registry_categories),
                "budget_n": budget_decision.n,
                "budget_n_source": budget_decision.n_source}},
        }
        prepared.append(PreparedQuestion(prompt=prompt, base=base, selection_ms=selection_ms))
    return PreparedSystemRun(system, tcond, split, prompt_version, tuple(prepared))


def run_prepared_model(
    prepared: PreparedSystemRun,
    model: str,
    repeats: int,
    *,
    config: Mapping[str, Any],
    root: str | Path = ".",
    client: LLMClient | None = None,
    run_id: str | None = None,
    stamp: str | None = None,
) -> Path:
    """Execute one model against already prepared inputs; output rows retain the existing schema."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    root = Path(root)
    client = client or LLMClient(dict(config), project_root=root)
    generation = config["generation"]
    path = output_path(config, root, prepared.system, prepared.tcond, prepared.split, model, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = stamp or run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    fallback_qids: list[str] = []
    empty_group_qids: list[str] = []
    route_counts: dict[str, int] = {name: 0 for name in EVIDENCE_ROUTES}
    with path.open("x", encoding="utf-8") as handle:  # "x": refuse to overwrite outputs
        for item in prepared.questions:
            leading = ("qid", "split", "system", "tcond")
            base = {"run_id": stamp, **{key: item.base[key] for key in leading}, "model_key": model,
                    **{key: value for key, value in item.base.items() if key not in leading}}
            if base["record_successor_fallback"]:
                fallback_qids.append(str(base["qid"]))
            if base["empty_group_successor"]:
                empty_group_qids.append(str(base["qid"]))
            for name, n in base["evidence_routes"].items():
                route_counts[name] += int(n > 0)
            for repeat_index in range(repeats):
                row = {**base, "repeat_index": repeat_index}
                try:
                    result = client.generate(
                        model_key=model,
                        prompt=item.prompt,
                        thinking_level=str(generation["thinking_level"]),
                        repeat_index=repeat_index,
                        max_output_tokens=int(generation["max_output_tokens"]),
                        cache_namespace=f"{prepared.system}_{prepared.tcond}_{prepared.prompt_version}",
                    )
                    row.update({
                        "model": result.model,
                        "answer": result.text,
                        "status": "ok",
                        "truncated": result.truncated,
                        "finish_reason": result.finish_reason,
                        "attempt": result.attempt,
                        "cache_hit": result.cache_hit,
                        "thinking_level": result.thinking_level,
                        "usage": result.usage,
                        "estimated_cost_usd": result.estimated_cost_usd,
                        "billed_cost_usd": result.billed_cost_usd,
                        "timings": {"selection_ms": item.selection_ms, "llm_latency_seconds": result.latency_seconds},
                    })
                except Exception as exc:  # logged per row; the run continues (as run.py for S0)
                    status = "tool_use_detected" if isinstance(exc, ToolUseDetected) else "error"
                    row.update({"status": status, "error_type": type(exc).__name__, "error": str(exc),
                                "timings": {"selection_ms": item.selection_ms}})
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
    manifest = {"run_id": stamp, "system": prepared.system, "tcond": prepared.tcond,
                "split": prepared.split, "model_key": model,
                "n_questions": len(prepared.questions), "repeats": repeats,
                "record_successor_fallback_count": len(fallback_qids),
                "record_successor_fallback_qids": fallback_qids,
                "empty_group_successor_count": len(empty_group_qids),
                "empty_group_successor_qids": empty_group_qids,
                "evidence_route_counts": route_counts}
    manifest_path(path).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def run_system_models(
    system: str,
    tcond: str,
    split: str,
    models: Sequence[str],
    repeats: int,
    *,
    config: Mapping[str, Any],
    root: str | Path = ".",
    selector: Selector | None = None,
    analyzer: QuestionAnalyzer | None = None,
    client: LLMClient | None = None,
    questions_path: str | Path | None = None,
    run_id: str | None = None,
    limit: int | None = None,
) -> dict[str, Path]:
    """Prepare once, then run each distinct model key over the identical prompts and evidence."""
    model_keys = tuple(models)
    if not model_keys:
        raise ValueError("models must contain at least one model key")
    if len(set(model_keys)) != len(model_keys):
        raise ValueError("models must contain distinct model keys")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    root = Path(root)
    paths = {model: output_path(config, root, system, tcond, split, model, run_id) for model in model_keys}
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite output(s): {', '.join(existing)}")
    prepared = prepare_system_run(system, tcond, split, config=config, root=root, selector=selector,
                                  analyzer=analyzer, questions_path=questions_path, limit=limit)
    shared_client = client or LLMClient(dict(config), project_root=root)
    stamp = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return {model: run_prepared_model(prepared, model, repeats, config=config, root=root,
                                      client=shared_client, run_id=run_id, stamp=stamp)
            for model in model_keys}


def run_system(
    system: str,
    tcond: str,
    split: str,
    model: str,
    repeats: int,
    *,
    config: Mapping[str, Any],
    root: str | Path = ".",
    selector: Selector | None = None,
    analyzer: QuestionAnalyzer | None = None,
    client: LLMClient | None = None,
    questions_path: str | Path | None = None,
    run_id: str | None = None,
    limit: int | None = None,
) -> Path:
    """Run one system × condition × split × model; return the output file (never overwritten)."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    path = output_path(config, root, system, tcond, split, model, run_id)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite output: {path}")
    prepared = prepare_system_run(system, tcond, split, config=config, root=root, selector=selector,
                                  analyzer=analyzer, questions_path=questions_path, limit=limit)
    return run_prepared_model(prepared, model, repeats, config=config, root=root, client=client,
                              run_id=run_id)


def manifest_path(output: Path) -> Path:
    """Run manifest beside an output file (fallback counts)."""
    return output.with_name(output.stem + ".manifest.json")


def default_repeats(config: Mapping[str, Any], split: str) -> int:
    """5 repeats on test, 1 on dev (`runs:` in config.yaml)."""
    return int(config["runs"]["n_repeats_test" if split == "test" else "n_repeats_dev"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a grounded system (S1/S2/S3).")
    parser.add_argument("--system", choices=GROUNDED_SYSTEMS, required=True)
    parser.add_argument("--tcond", required=True, help="none for s1; T0, T1 or T2 for s2/s3")
    parser.add_argument("--split", required=True)
    parser.add_argument("--model", choices=["A", "B"], required=True)
    parser.add_argument("--repeats", type=int, default=None, help="default: runs.n_repeats_test/dev")
    parser.add_argument("--questions", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mock", action="store_true", help="offline MockProvider instead of the API")
    args = parser.parse_args(argv)

    config_path = Path(args.config).resolve()
    root = config_path.parent
    config = load_config(config_path)
    client = None
    if args.mock:  # separate cache and outputs, so mock answers never reach a real run
        paths = config["paths"]
        config = {**config, "paths": {**paths, "cache": f"{paths['cache'].rstrip('/')}/mock/",
                                      "outputs": f"{paths['outputs'].rstrip('/')}/mock/"}}
        mock = MockProvider()
        client = LLMClient(config, project_root=root, transports={"gemini": mock, "openai": mock})
    repeats = args.repeats if args.repeats is not None else default_repeats(config, args.split)
    path = run_system(args.system, args.tcond, args.split, args.model, repeats, config=config, root=root,
                      client=client, questions_path=args.questions, run_id=args.run_id, limit=args.limit)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    errors = sum(row["status"] != "ok" for row in rows)
    print(f"Wrote {len(rows)} rows to {path} (errors: {errors})")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
