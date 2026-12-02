"""Read-only summary for one reviewed evaluation cell folder.

The folder is the unit of input (for example ``..\\locks1t0test``).  This
script deliberately never saves an XLSX: it reads the two review workbooks and,
when present, the cell's DeepEval workbook, then prints the
run-level, five-repeat-majority, and outcome-grid summaries.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.outcomes import d191_deepeval_label, d191_final_label, is_abstention_answer, normalize_final_label  # noqa: E402
from scripts.results_package import load_s3_test_fact_covered  # noqa: E402

LABELS = ("CORRECT", "INCORRECT", "JUSTIFIED_ABSTAIN")
OUTCOME_ORDER = (
    "GROUNDED_CORRECT",
    "PURE_FAITHFULNESS_HALLUCINATION",
    "PURE_FACTUALITY_HALLUCINATION",
    "DUAL_HALLUCINATION",
    "JUSTIFIED_ABSTAIN",
    "UNJUSTIFIED_ABSTAIN",
    "CORRECT_NO_EVIDENCE",
    "INCORRECT_NO_EVIDENCE",
)


def text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def model_name(value: str) -> str:
    low = value.lower()
    if "gemini" in low:
        return "Gemini"
    if "gpt" in low:
        return "GPT"
    return value.strip() or "Unknown"


def detect_cell(folder: Path) -> tuple[str, str, str]:
    low = folder.name.lower()
    m = re.search(r"(?:locks|s)([0-3])(?:[_-]?t([0-2]))?(test|check)?", low)
    if not m:
        raise SystemExit(f"Cannot infer system/T/split from folder name: {folder.name!r}")
    system = f"S{m.group(1)}"
    tcond = f"T{m.group(2)}" if m.group(2) else "none"
    split = "dev-test" if "test" in low else "dev-check" if "check" in low else "unknown"
    return system, tcond, split


def header_map(row: tuple[Any, ...]) -> dict[str, int]:
    return {text(v): i for i, v in enumerate(row) if text(v)}


def pad_row(row: tuple[Any, ...] | None, width: int) -> tuple[Any, ...]:
    """Read-only openpyxl returns short (even empty) tuples for trailing blank rows."""
    row = tuple(row or ())
    return row + (None,) * (width - len(row)) if len(row) < width else row


def first_sheet_with_header(wb, required: str):
    for ws in wb.worksheets:
        rows = ws.iter_rows(min_row=1, max_row=1, values_only=True)
        row = next(rows, ())
        h = header_map(row)
        if required in h:
            return ws, h
    return None, {}


def source_files(folder: Path) -> tuple[list[Path], Path | None]:
    xlsx = sorted(folder.glob("*.xlsx"))
    reviews: list[Path] = []
    deepeval: Path | None = None
    for path in xlsx:
        name = path.name.lower()
        if name.startswith("~$") or any(token in name for token in ("before_", ".before_", "broken", "backup", "consolidated", "preview")):
            continue
        if "deepeval" in name:
            deepeval = path
        elif "review" in name:
            reviews.append(path)
    return reviews, deepeval


def read_review(path: Path, system: str | None = None) -> list[dict[str, Any]]:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws, h = first_sheet_with_header(wb, "Final Label")
    if ws is None:
        raise SystemExit(f"No review sheet with Final Label found in {path.name}")
    file_model = model_name(path.stem)
    # S0 has a Run Metadata sheet with explicit repeat indices. Other review
    # sheets preserve QID/repeat order, so the occurrence within each QID is the
    # repeat index.
    metadata: dict[tuple[str, int], int] = {}
    for mws in wb.worksheets:
        first = next(mws.iter_rows(min_row=1, max_row=1, values_only=True), ())
        mh = header_map(first)
        if {"QID", "Repeat"}.issubset(mh):
            for row in mws.iter_rows(min_row=2, values_only=True):
                row = pad_row(row, max(mh.values()) + 1)
                qid = text(row[mh["QID"]])
                if not qid:
                    continue
                try:
                    metadata[(qid, len([1 for key in metadata if key[0] == qid]))] = int(row[mh["Repeat"]])
                except (TypeError, ValueError):
                    continue
            break
    occurrence: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        row = pad_row(row, max(h.values()) + 1)
        qid = text(row[h.get("QID", -1)]) if h.get("QID") is not None else ""
        if not qid:
            continue
        index = occurrence[qid]
        occurrence[qid] += 1
        repeat = metadata.get((qid, index), index)
        answer = text(row[h.get("LLM Answer", -1)]) if h.get("LLM Answer") is not None else ""
        raw_label = row[h["Final Label"]]
        try:
            final = normalize_final_label(raw_label)
        except ValueError as exc:
            raise SystemExit(f"{path.name}: QID {qid}, repeat {repeat}: invalid/blank Final Label {raw_label!r}; {exc}") from exc
        rows.append({
            "model": file_model,
            "qid": qid,
            "repeat": int(repeat),
            "question": text(row[h.get("Question", -1)]) if h.get("Question") is not None else "",
            "gold": text(row[h.get("Gold", -1)]) if h.get("Gold") is not None else "",
            "answer": answer,
            "final": final,
            "fact_covered": text(row[h.get("Fact Covered", -1)]).lower() if h.get("Fact Covered") is not None else "",
            "fact_covered_present": "Fact Covered" in h,
        })
    return rows


def read_deepeval(path: Path | None) -> dict[tuple[str, str, int], dict[str, Any]]:
    if path is None:
        return {}
    wb = load_workbook(path, read_only=True, data_only=True)
    ws, h = first_sheet_with_header(wb, "Binary Label")
    label_col = "Binary Label"
    if ws is None:
        # Second DeepEval layout ("Detailed Results"): PASS/FAIL in "Final Label".
        ws, h = first_sheet_with_header(wb, "Final Label")
        label_col = "Final Label"
        if ws is not None and not ({"Judge Model", "DeepEval Score"} & set(h)):
            ws, h = None, {}
    if ws is None:
        raise SystemExit(f"No DeepEval Detail sheet found in {path.name}")
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        row = pad_row(row, max(h.values()) + 1)
        qid = text(row[h.get("QID", -1)])
        if not qid:
            continue
        try:
            repeat = int(row[h["Repeat"]])
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"{path.name}: invalid DeepEval repeat for {qid}: {row[h.get('Repeat', -1)]!r}") from exc
        key = (model_name(text(row[h["Answer Model"]])), qid, repeat)
        label = text(row[h[label_col]]).upper()
        if label not in {"PASS", "FAIL"}:
            raise SystemExit(f"{path.name}: {key}: invalid DeepEval Binary Label {label!r}")
        out[key] = {"label": label, "score": row[h.get("DeepEval Score", -1)] if h.get("DeepEval Score") is not None else ""}
    return out


def majority(labels: list[str]) -> str:
    counts = Counter(labels)
    # a >=3/5 winner; otherwise conservative tie priority.
    if not labels:
        return "UNRESOLVED"
    for label in LABELS:
        if counts[label] >= 3:
            return label
    return max(("INCORRECT", "JUSTIFIED_ABSTAIN", "CORRECT"), key=lambda x: (counts[x], -("INCORRECT", "JUSTIFIED_ABSTAIN", "CORRECT").index(x)))


def outcome_level(outcome: str) -> str:
    if outcome in {"GROUNDED_CORRECT", "PURE_FAITHFULNESS_HALLUCINATION", "CORRECT_NO_EVIDENCE"}:
        return "CORRECT"
    if outcome in {"JUSTIFIED_ABSTAIN"}:
        return "JUSTIFIED_ABSTAIN"
    return "INCORRECT"


def majority_detail(outcomes: list[str]) -> str:
    """Apply to top-level labels, then choose the detailed category."""
    levels = [outcome_level(value) for value in outcomes]
    winner = majority(levels)
    if winner == "JUSTIFIED_ABSTAIN":
        return "JUSTIFIED_ABSTAIN"
    if winner == "CORRECT":
        candidates = ("PURE_FAITHFULNESS_HALLUCINATION", "GROUNDED_CORRECT", "CORRECT_NO_EVIDENCE")
    else:
        # an hallucination wins a detailed tie over an unjustified
        # abstention; the remaining order is the existing conservative order.
        candidates = ("DUAL_HALLUCINATION", "PURE_FACTUALITY_HALLUCINATION", "INCORRECT_NO_EVIDENCE", "UNJUSTIFIED_ABSTAIN")
    counts = Counter(value for value in outcomes if value in candidates)
    return max(candidates, key=lambda value: (counts[value], -candidates.index(value)))


def abstention_answer(answer: str) -> bool:
    return is_abstention_answer(answer)


def deep_outcome(final: str, support: str | None, answer: str = "", human_final_label: object = None) -> str:
    """Build the DeepEval grid; only the reviewed JA label triggers abstention."""
    if final == "JUSTIFIED_ABSTAIN":
        return "JUSTIFIED_ABSTAIN"
    human = normalize_final_label(human_final_label) if human_final_label is not None else None
    if human == "JUSTIFIED_ABSTAIN":
        return "UNJUSTIFIED_ABSTAIN" if final == "INCORRECT" else "JUSTIFIED_ABSTAIN"
    if support is None:
        return "CORRECT_NO_EVIDENCE" if final == "CORRECT" else "INCORRECT_NO_EVIDENCE"
    if final == "CORRECT":
        return "GROUNDED_CORRECT" if support == "PASS" else "PURE_FAITHFULNESS_HALLUCINATION"
    return "PURE_FACTUALITY_HALLUCINATION" if support == "PASS" else "DUAL_HALLUCINATION"


def manual_s3_outcome(final: str, covered: str, human_final_label: object = None) -> str:
    # the manual label, not answer wording, triggers abstention.
    human = normalize_final_label(human_final_label if human_final_label is not None else final)
    if human == "JUSTIFIED_ABSTAIN":
        return "JUSTIFIED_ABSTAIN" if covered == "no" else "UNJUSTIFIED_ABSTAIN"
    covered_yes = covered in {"yes", "partial"}
    if final == "JUSTIFIED_ABSTAIN":
        return "UNJUSTIFIED_ABSTAIN" if covered_yes else "JUSTIFIED_ABSTAIN"
    if final == "CORRECT":
        return "GROUNDED_CORRECT" if covered_yes else "PURE_FAITHFULNESS_HALLUCINATION"
    return "DUAL_HALLUCINATION"


def print_table(title: str, headers: list[str], rows: list[list[Any]]) -> None:
    print(f"\n{title}")
    print(" | ".join(headers))
    print("-+-".join("-" * max(3, len(h)) for h in headers))
    for row in rows:
        print(" | ".join(str(v) for v in row))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell_folder", type=Path)
    args = parser.parse_args()
    folder = args.cell_folder.expanduser().resolve()
    if not folder.is_dir():
        raise SystemExit(f"Cell folder does not exist: {folder}")
    system, tcond, split = detect_cell(folder)
    reviews, deepeval_path = source_files(folder)
    if not reviews:
        raise SystemExit(f"No review workbooks found in {folder}")
    if len(reviews) != 2:
        print(f"Warning: found {len(reviews)} review workbooks: {[p.name for p in reviews]}")
    rows = [r for path in reviews for r in read_review(path, system)]
    if system == "S3" and split == "dev-test":
        compact = load_s3_test_fact_covered(tcond=tcond)
        missing = sorted({r["qid"] for r in rows if r["qid"] not in compact})
        if missing:
            raise SystemExit(f"S3 test compact Fact Covered source is missing QIDs for {tcond}: {missing[:20]}")
        for r in rows:
            r["fact_covered"] = compact[r["qid"]]
            r["fact_covered_present"] = True
    by_key = {(r["model"], r["qid"], r["repeat"]): r for r in rows}
    if len(by_key) != len(rows):
        raise SystemExit("Duplicate (model, QID, repeat) review rows detected")
    support = read_deepeval(deepeval_path)
    print(f"Cell: {folder.name} | system={system} | T={tcond} | split={split}")
    print(f"Review workbooks: {len(reviews)} | DeepEval: {deepeval_path.name if deepeval_path else 'not present'}")

    # Run-level labels and outcomes.
    run_rows: list[list[Any]] = []
    model_outcomes: dict[str, list[str]] = defaultdict(list)
    model_qids: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        de = support.get((r["model"], r["qid"], r["repeat"]))
        de_label = de["label"] if de else None
        # The DeepEval grid always uses the DeepEval support verdict when a
        # judge file exists. S3's manual Fact Covered value is used only for
        # the separate manual grid below.
        r["human_final"] = r["final"]
        r["final"] = d191_final_label(system, r["answer"], r["final"], de_label, r["fact_covered"])
        r["deep_final"] = d191_deepeval_label(system, r["answer"], r["human_final"], de_label)
        # Recompute the outcome after changes an abstention label.
        outcome = deep_outcome(r["deep_final"], de_label if de_label in {"PASS", "FAIL"} else None, r["answer"], r["human_final"])
        r["deepeval"] = de_label
        r["deep_outcome"] = outcome
        if system == "S3" and r["fact_covered"]:
            r["manual_outcome"] = manual_s3_outcome(r["final"], r["fact_covered"], r["human_final"],)
        model_outcomes[r["model"]].append(outcome)
        model_qids[r["model"]][r["qid"]].append(r)
    if system in {"S1", "S2", "S3"} and deepeval_path:
        missing = [k for k in by_key if k not in support]
        if missing:
            raise SystemExit(f"DeepEval file is missing {len(missing)} review keys; first={missing[:5]}")
    manual_grid_ready = False
    manual_grid_note = ""
    if system == "S3":
        has_fact_column = any(r["fact_covered_present"] for r in rows)
        invalid_fact = [r for r in rows if has_fact_column and r["fact_covered"] not in {"yes", "partial", "no"}]
        manual_grid_ready = has_fact_column and not invalid_fact
        if not has_fact_column:
            manual_grid_note = "no Fact Covered column"
        elif invalid_fact:
            manual_grid_note = f"{len(invalid_fact)} blank/invalid Fact Covered cells"
    for model in sorted(model_qids):
        rs = [r for r in rows if r["model"] == model]
        c = Counter(r["final"] for r in rs)
        run_rows.append([model, len(rs), c["CORRECT"], c["INCORRECT"], c["JUSTIFIED_ABSTAIN"], f"{c['CORRECT']/len(rs):.1%}"])
    print_table("Run-level effective Final Label counts", ["Model", "n", "CORRECT", "INCORRECT", "JUSTIFIED_ABSTAIN", "Correct rate"], run_rows)

    # Five-run majority over labels, then an outcome majority per QID.
    maj_rows: list[list[Any]] = []
    grid_runs: dict[str, list[str]] = defaultdict(list)
    manual_grid_runs: dict[str, list[str]] = defaultdict(list)
    for model in sorted(model_qids):
        qgroups = model_qids[model]
        counts = Counter()
        correct = 0
        for qid, group in sorted(qgroups.items()):
            group.sort(key=lambda x: x["repeat"])
            if len(group) != 5 or {r["repeat"] for r in group} != {0, 1, 2, 3, 4}:
                raise SystemExit(f"{model} {qid}: expected repeats 0..4, found {[r['repeat'] for r in group]}")
            label = majority([r["final"] for r in group])
            counts[label] += 1
            correct += label == "CORRECT"
            # Majority support is based on the five per-run DeepEval labels.
            de_labels = [r["deepeval"] for r in group if r.get("deepeval") in {"PASS", "FAIL"}]
            support_majority = "PASS" if de_labels and de_labels.count("PASS") >= 3 else "FAIL" if de_labels else None
            if system == "S3" and manual_grid_ready:
                facts = [r["fact_covered"] for r in group if r["fact_covered"]]
                fact_majority = "yes" if sum(v in {"yes", "partial"} for v in facts) >= 3 else "no"
                manual_outcomes = [manual_s3_outcome(r["final"], r["fact_covered"], r["human_final"]) for r in group]
                manual_out = majority_detail(manual_outcomes)
                manual_grid_runs[model].append(manual_out)
            else:
                manual_out = None
            # Derive each run's detailed grid outcome, then apply to the
            # five detailed outcomes. This preserves the two abstention rows
            # and the conservative detailed tie order.
            run_grid: list[str] = []
            for r in group:
                if r["deep_final"] == "JUSTIFIED_ABSTAIN":
                    run_grid.append("JUSTIFIED_ABSTAIN")
                elif r["human_final"] == "JUSTIFIED_ABSTAIN" and r["deep_final"] == "INCORRECT":
                    run_grid.append("UNJUSTIFIED_ABSTAIN")
                elif r.get("deepeval") in {"PASS", "FAIL"}:
                    if r["final"] == "CORRECT":
                        run_grid.append("GROUNDED_CORRECT" if r["deepeval"] == "PASS" else "PURE_FAITHFULNESS_HALLUCINATION")
                    else:
                        run_grid.append("PURE_FACTUALITY_HALLUCINATION" if r["deepeval"] == "PASS" else "DUAL_HALLUCINATION")
                else:
                    run_grid.append("CORRECT_NO_EVIDENCE" if r["final"] == "CORRECT" else "INCORRECT_NO_EVIDENCE")
            out = majority_detail(run_grid)
            grid_runs[model].append(out)
        maj_rows.append([model, sum(counts.values()), counts["CORRECT"], counts["INCORRECT"], counts["JUSTIFIED_ABSTAIN"], f"{correct/sum(counts.values()):.1%}"])
    print_table("Five-run majority", ["Model", "QID clusters", "Majority CORRECT", "Majority INCORRECT", "Majority JUSTIFIED_ABSTAIN", "Majority accuracy"], maj_rows)

    def grid_rows(source: dict[str, list[str]], title: str) -> None:
        rows_out: list[list[Any]] = []
        for model in sorted(source):
            counts = Counter(source[model])
            n = len(source[model])
            for outcome in OUTCOME_ORDER:
                rows_out.append([model, outcome, counts[outcome], f"{counts[outcome]/n:.1%}" if n else "0.0%"])
        print_table(title, ["Model", "Outcome", "Count", "Rate"], rows_out)

    if system in {"S1", "S2", "S3"} and deepeval_path is None:
        print("\nOutcome grid (DeepEval support): unavailable — no DeepEval workbook was found in this cell folder.")
    else:
        grid_title = "Outcome grid (no evidence; primary label)" if system == "S0" else "Outcome grid (DeepEval support; primary label)"
        grid_rows(grid_runs, grid_title)
    if system == "S3" and manual_grid_ready and manual_grid_runs:
        grid_rows(manual_grid_runs, "Outcome grid (S3 manual Fact Covered; primary label)")
    elif system == "S3":
        print(f"\nS3 manual outcome grid: unavailable ({manual_grid_note or 'no Fact Covered decisions in the review workbooks'}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
