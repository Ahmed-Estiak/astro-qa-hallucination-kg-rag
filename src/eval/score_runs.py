"""auto scoring: run outputs (JSONL) + benchmark CSV → one scored row per run.

Uses the existing rule-based scorer (no LLM judge); MANUAL stays MANUAL until the
review labels are imported (scripts/make_review_sheet.py). Each run gets an outcome
category (proposal §8.1.2, src/analysis/outcomes.py) and a review key that identifies its
unique answer–evidence pair, so identical repeats/models are reviewed once.

This module reads gold and therefore lives in src/eval, not in the guarded system packages.
Evidence: a grounded run row carries `evidence_ids` + `evidence_sha256` only; the text
is re-read from the local chunk store / KG triples and checked (src/evidence.py).
CLI: python -m src.eval.score_runs --outputs outputs/A/*.jsonl [--chunk-store …] [--kg-triples …]
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from src.aliases import Aliases, parse_aliases
from src.analysis.outcomes import outcome_category
from src.config import load_config
from src.evidence import EvidenceStores, evidence_sha256
from src.eval.scorer import Scorer, normalize_text



@dataclass(frozen=True)
class GoldSpec:
    qid: str
    question: str
    split: str
    gold: str
    gold_type: str
    aliases: Aliases               # list (scalar gold) or {item: [aliases]} (set/list gold),
    match_rule_code: str


@dataclass
class ScoredRun:
    qid: str
    split: str
    model: str
    system: str
    tcond: str
    repeat_index: int
    run_id: str
    status: str
    answer: str
    evidence_ids: str          # "|"-joined ids; the excerpt text itself is never written
    evidence_hash: str         # sha256 of the evidence text; "" when no evidence (S0)
    correctness: str
    support: str
    correctness_reason: str
    support_reason: str
    outcome: str
    review_key: str
    label_source: str          # "auto" or "human" (after review import)
    source_file: str


SCORED_FIELDS = tuple(f.name for f in fields(ScoredRun))


def load_benchmark(path: str | Path) -> dict[str, GoldSpec]:
    """Read the benchmark CSV (`data/questions.csv`); `match_rule_code` defaults to exact."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    specs: dict[str, GoldSpec] = {}
    for row in rows:
        qid = str(row.get("qid", "")).strip()
        if not qid:
            raise ValueError(f"{path}: row without qid")
        if qid in specs:
            raise ValueError(f"{path}: duplicate qid {qid}")
        specs[qid] = GoldSpec(
            qid=qid,
            question=str(row.get("question", "")).strip(),
            split=str(row.get("split", "")).strip(),
            gold=str(row.get("gold", "")).strip(),
            gold_type=str(row.get("gold_type", "")).strip(),
            aliases=parse_aliases(row.get("aliases", ""), row.get("gold_type", "")),
            match_rule_code=str(row.get("match_rule_code", "") or "exact").strip(),
        )
    return specs


def load_runs(paths: Iterable[str | Path]) -> list[dict[str, object]]:
    """Read output JSONL files (one JSON per question × repeat); keeps the file name."""
    rows: list[dict[str, object]] = []
    for path in sorted(Path(p) for p in paths):
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: expected a JSON object")
                row["_source_file"] = path.name
                rows.append(row)
    return rows


def _normalize_system(value: object) -> str:
    return str(value or "").strip().upper()


def _normalize_tcond(value: object) -> str:
    text = str(value or "").strip()
    return "none" if text.lower() in {"", "none"} else text.upper()


def run_evidence(
    row: Mapping[str, object], stores: EvidenceStores | None = None
) -> tuple[list[str] | None, list[str]]:
    """Return (evidence texts or None, evidence ids) for one output row.

    A row carries `evidence_ids` + `evidence_sha256`; the texts are re-read from `stores` and
    the hash is checked. Inline evidence text is refused (it must never be in outputs/).
    S0 rows without evidence → None (support NOT_APPLICABLE). A grounded row without
    resolvable evidence raises.
    """
    system = _normalize_system(row.get("system"))
    if "evidence" in row:
        raise ValueError(f"{row.get('qid')}: inline evidence text in a run row is not allowed")
    if row.get("evidence_ids") is not None:
        ids = [str(item) for item in row.get("evidence_ids") or []]
        sha = str(row.get("evidence_sha256") or "")
        if not sha:
            raise ValueError(f"{row.get('qid')}: evidence_ids without evidence_sha256")
        if stores is None:
            raise ValueError(f"{row.get('qid')}: evidence_ids given but no local evidence stores")
        return stores.resolve(ids, sha), ids
    if system == "S0":
        return None, []
    raise ValueError(f"{row.get('qid')}: grounded system {system} row has no evidence")


def evidence_hash(evidence: Sequence[str] | None) -> str:
    return "" if evidence is None else evidence_sha256(evidence)


def make_review_key(qid: str, answer: str, ev_hash: str) -> str:
    """Key of a unique answer–evidence pair: same question, same normalized answer, same evidence."""
    payload = "\x1f".join([qid, normalize_text(answer), ev_hash])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def score_run(
    row: Mapping[str, object],
    spec: GoldSpec,
    scorer: Scorer,
    stores: EvidenceStores | None = None,
    known_candidates: Sequence[str] | None = None,
) -> tuple[ScoredRun, list[str] | None]:
    """Score one output row; returns the scored row and the evidence texts (kept in memory only)."""
    status = str(row.get("status", "ok"))
    answer = str(row.get("answer", row.get("text", "")) or "")
    if status == "ok":
        evidence, ids = run_evidence(row, stores)
        result = scorer.score(
            answer,
            spec.gold,
            spec.gold_type,
            aliases=spec.aliases,
            evidence=evidence,
            match_rule_code=spec.match_rule_code,
            known_candidates=known_candidates,
            truncated=bool(row.get("truncated", False)),
        )
        labels = (result.correctness, result.support, result.correctness_reason, result.support_reason)
    else:
        evidence, ids = None, []
        labels = ("", "", f"run status {status}", f"run status {status}")
    ev_hash = evidence_hash(evidence)
    scored = ScoredRun(
        qid=spec.qid,
        split=spec.split,
        model=str(row.get("model_key") or row.get("model") or "").strip(),
        system=_normalize_system(row.get("system")),
        tcond=_normalize_tcond(row.get("tcond")),
        repeat_index=int(row.get("repeat_index", 0)),
        run_id=str(row.get("run_id", "")),
        status=status,
        answer=answer,
        evidence_ids="|".join(ids),
        evidence_hash=ev_hash,
        correctness=labels[0],
        support=labels[1],
        correctness_reason=labels[2],
        support_reason=labels[3],
        outcome=outcome_category(labels[0], labels[1], status=status),
        review_key=make_review_key(spec.qid, answer, ev_hash) if status == "ok" else "",
        label_source="auto",
        source_file=str(row.get("_source_file", "")),
    )
    return scored, evidence


def score_rows(
    rows: Iterable[Mapping[str, object]],
    benchmark: Mapping[str, GoldSpec],
    scorer: Scorer,
    stores: EvidenceStores | None = None,
) -> tuple[list[ScoredRun], dict[str, list[str] | None]]:
    """Score every run; returns scored rows (sorted) and review_key → evidence texts.

    Raises on an unknown qid or on a duplicate (model, system, tcond, qid, repeat_index).
    """
    scored: list[ScoredRun] = []
    evidence_by_key: dict[str, list[str] | None] = {}
    seen: set[tuple[str, str, str, str, int]] = set()
    for row in rows:
        qid = str(row.get("qid", "")).strip()
        if qid not in benchmark:
            raise ValueError(f"output qid {qid!r} is not in the benchmark")
        result, evidence = score_run(row, benchmark[qid], scorer, stores)
        key = (result.model, result.system, result.tcond, result.qid, result.repeat_index)
        if key in seen:
            raise ValueError(f"duplicate run {key}")
        seen.add(key)
        scored.append(result)
        if result.review_key:
            evidence_by_key[result.review_key] = evidence
    scored.sort(key=lambda r: (r.model, r.system, r.tcond, r.qid, r.repeat_index))
    return scored, evidence_by_key


def write_scored_csv(rows: Sequence[ScoredRun], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORED_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def read_scored_csv(path: str | Path) -> list[ScoredRun]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [ScoredRun(**{**row, "repeat_index": int(row["repeat_index"])}) for row in rows]


def evidence_stores(
    config: Mapping[str, object], root: Path, chunk_store: str | None = None, kg_triples: str | None = None
) -> EvidenceStores:
    """Local evidence stores named in config (overridable): chunk store + built KG triples."""
    chunks = chunk_store or config["retrieval"].get("chunk_store") or config["paths"]["corpus_chunks"]
    triples = kg_triples or config["kg"]["triples"]
    resolve = lambda value: Path(value) if Path(value).is_absolute() else root / value  # noqa: E731
    return EvidenceStores.from_files(resolve(chunks), resolve(triples), kg_settings=config["kg"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score run outputs with the rule-based scorer.")
    parser.add_argument("--outputs", nargs="+", required=True, help="output JSONL files or globs")
    parser.add_argument("--benchmark", default=None, help="default: paths.questions")
    parser.add_argument("--chunk-store", default=None, help="default: retrieval.chunk_store or paths.corpus_chunks")
    parser.add_argument("--kg-triples", default=None, help="default: kg.triples")
    parser.add_argument("--out", default=None, help="default: paths.scored_runs")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)

    config_path = Path(args.config).resolve()
    root = config_path.parent
    config = load_config(config_path)
    files = sorted({Path(p) for pattern in args.outputs for p in glob.glob(pattern)})
    if not files:
        raise FileNotFoundError(f"no output files match {args.outputs}")
    benchmark = load_benchmark(root / (args.benchmark or config["paths"]["questions"]))
    stores = evidence_stores(config, root, args.chunk_store, args.kg_triples)
    scored, _ = score_rows(load_runs(files), benchmark, Scorer(config["scoring"]), stores)
    out = root / (args.out or config["paths"]["scored_runs"])
    write_scored_csv(scored, out)
    manual = sum(r.outcome == "MANUAL" for r in scored)
    print(f"Scored {len(scored)} runs from {len(files)} files -> {out} (MANUAL runs: {manual})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
