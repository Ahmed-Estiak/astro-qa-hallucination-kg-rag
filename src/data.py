from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

# split labels (exact), plus the model-check set (data/model_check_questions.json).
SPLIT_LABELS = ("dev-tune", "dev-check", "test", "model-check")
# `dev` = both dev splits; `all` = every row that has a split.
# tune only on dev-tune; never select `dev` or `dev-check` for tuning, diagnostics that
# lead to changes, or switch/prompt choices. dev-check is merged into the held-out test
# set (test + dev-check = 176 questions) and run only with the frozen pipeline.
SPLIT_ALIASES = {"dev": ("dev-tune", "dev-check")}


@dataclass(frozen=True)
class Question:
    qid: str
    question: str
    split: str = ""


def _question_from_mapping(row: dict[str, object]) -> Question:
    qid = str(row.get("qid", "")).strip()
    question = str(row.get("question", "")).strip()
    split = str(row.get("split", "")).strip()
    if not qid or not question:
        raise ValueError("Each question needs non-empty 'qid' and 'question' fields")
    return Question(qid=qid, question=question, split=split)


def load_questions(path: str | Path, split: str | None = None) -> list[Question]:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    elif suffix == ".json":
        with source.open("r", encoding="utf-8") as handle:
            rows = json.load(handle)
        if not isinstance(rows, list):
            raise ValueError(f"JSON question file must contain a list: {source}")
    elif suffix == ".jsonl":
        with source.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    else:
        raise ValueError(f"Unsupported question format: {source.suffix}")

    questions = [_question_from_mapping(row) for row in rows]
    if split is None:
        return questions
    return [q for q in questions if q.split in _selected_labels(split, questions)]


def _selected_labels(split: str, questions: list[Question]) -> tuple[str, ...]:
    """Split filter. An unknown requested value or row label raises (no silent empty run)."""
    unknown_rows = sorted({q.split for q in questions if q.split and q.split not in SPLIT_LABELS})
    if unknown_rows:
        raise ValueError(f"Unknown split label(s) in question file: {', '.join(unknown_rows)}")
    if split == "all":
        return SPLIT_LABELS
    if split in SPLIT_ALIASES:
        return SPLIT_ALIASES[split]
    if split in SPLIT_LABELS:
        return (split,)
    raise ValueError(f"Unknown split {split!r}; use one of: all, dev, {', '.join(SPLIT_LABELS)}")
