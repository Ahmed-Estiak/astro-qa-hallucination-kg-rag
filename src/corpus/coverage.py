from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.aliases import flat_aliases, parse_aliases
from src.retrieval.entities import FUNCTION_WORDS as _QUESTION_WORDS
from src.retrieval.entities import MONTH_NAMES as _MONTH_NAMES
from src.retrieval.entities import question_entities

_MANUAL_TYPES = {"yes_no", "false_premise", "multi_part", "text", "empty_set", "empty set"}
# Fallback keywords when a question has no proper noun (user decision 2026-10-16):
# content words of the question, minus question/generic count words. Same rule for all.
_GENERIC_WORDS = {
    "many", "much", "confirmed", "approximately", "about", "around", "there", "their", "known",
    "total", "number", "exactly", "official", "officially", "currently", "according", "estimated",
    "what", "which", "where", "when", "that", "this", "these", "those", "have", "been", "were",
}
_EMPTY_SET_GOLDS = {"none", "empty", "empty set", "[]", "{}"}
_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()


def question_keywords(question: str) -> list[str]:
    """Proper-noun entities; if none, content words (>= 4 letters, not generic)."""
    entities = question_entities(question)
    if entities:
        return entities
    words = re.findall(r"[A-Za-z][A-Za-z-]{3,}", re.sub(r"['’]s\b", "", question))
    return [w for w in words if normalize(w) not in _QUESTION_WORDS | _GENERIC_WORDS | _MONTH_NAMES]


def _phrase_in_text(phrase: str, text: str) -> bool:
    normalized = normalize(phrase)
    if not normalized:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(normalized)}(?![a-z0-9])", text))


_GOLD_NUMBER = re.compile(r"(?<![\d.,])\d[\d,]*(?:\.\d+)?")


def _gold_numbers(gold: str) -> list[str]:
    """Every number in the gold, commas removed (review #17: not only the first)."""
    return [match.group(0).replace(",", "") for match in _GOLD_NUMBER.finditer(gold)]


def _number_variants(raw: str) -> list[str]:
    """Spellings of one gold number: raw, thousands-separated, and number words up to 99."""
    variants = {raw, f"{int(float(raw)):,}" if float(raw).is_integer() else raw}
    value = int(float(raw)) if float(raw).is_integer() else None
    if value is not None and 0 <= value <= 99:
        for word, number in _NUMBER_WORDS.items():
            if number == value:
                variants.add(word)
        if value > 20 and value % 10:
            tens = next((word for word, number in _NUMBER_WORDS.items() if number == value // 10 * 10), "")
            ones = next((word for word, number in _NUMBER_WORDS.items() if number == value % 10), "")
            if tens and ones:
                variants.add(f"{tens}-{ones}")
                variants.add(f"{tens} {ones}")
    return sorted(variants)


def _number_pattern(variant: str) -> str:
    """Whole-number match: "13" must not match inside "13.5", "113", "1.13" or "13,000"."""
    return rf"(?<![\w.,]){re.escape(variant)}(?![\w]|[.,]\d)"


def _number_near_entity(raw: str, entities: Sequence[str], text: str) -> bool:
    for variant in _number_variants(raw):
        for number_match in re.finditer(_number_pattern(normalize(variant)), text):
            start = max(0, number_match.start() - 300)
            end = min(len(text), number_match.end() + 300)
            nearby = text[start:end]
            if any(_phrase_in_text(entity, nearby) for entity in entities):
                return True
    return False


def _aliases(gold: str, aliases: str, gold_type: str = "") -> list[str]:
    values = [gold, *flat_aliases(parse_aliases(aliases, gold_type))]
    values.extend(re.findall(r"\(([^)]+)\)", gold))
    return [normalize(value) for value in values if normalize(value)]


def _list_items(gold: str) -> list[str]:
    text = re.sub(r"^[\[{]|[\]}]$", "", gold.strip())
    return [normalize(item) for item in re.split(r"\s*(?:,|;|>|=|\band\b)\s*", text) if normalize(item)]


def _list_item_alias_groups(gold: str, aliases: str, gold_type: str = "set") -> list[list[str]]:
    """One group per gold item: the item plus its aliases from the `{item: [aliases]}` object."""
    groups = [[item] for item in _list_items(gold)]
    for label, values in parse_aliases(aliases, gold_type).items():
        label = normalize(label)
        candidates = [label, *(normalize(value) for value in values)]
        for index, group in enumerate(groups):
            if label and (label in group[0] or group[0] in label):
                groups[index] = list(dict.fromkeys([*group, *(value for value in candidates if value)]))
                break
    return groups


def match_chunk(question: Mapping[str, str], chunk_text: str) -> bool:
    return _match_normalized(question, normalize(chunk_text))


def _match_normalized(question: Mapping[str, str], text: str) -> bool:
    """Match against text already normalized by :func:`normalize`."""
    gold = question.get("gold", "")
    gold_type = normalize(question.get("gold_type", ""))
    if gold_type in {"number", "numeric"}:
        entities = [normalize(item) for item in question_keywords(question.get("question", ""))]
        numbers = _gold_numbers(gold)
        if not entities or not numbers:
            return False
        return all(_number_near_entity(raw, entities, text) for raw in numbers)
    if gold_type in {"date", "year"}:
        years = re.findall(r"\b(?:1\d{3}|20\d{2})\b", gold)
        return bool(years) and all(re.search(rf"(?<!\d){year}(?!\d)", text) for year in years)
    if gold_type in {"set", "list", "ordered_list"}:
        groups = _list_item_alias_groups(gold, question.get("aliases", ""), gold_type)
        return bool(groups) and all(any(_phrase_in_text(item, text) for item in group) for group in groups)
    return any(_phrase_in_text(alias, text) for alias in _aliases(gold, question.get("aliases", ""), gold_type))


def route_question(question: Mapping[str, str]) -> str:
    gold = question.get("gold", "")
    if "?" in gold or question.get("status", "").casefold() == "needs-user":
        return "PENDING"
    gold_type = normalize(question.get("gold_type", ""))
    match_rule = normalize(question.get("match_rule", ""))
    if gold_type in {"set", "list", "ordered_list"} and normalize(gold) in _EMPTY_SET_GOLDS:
        return "MANUAL"
    if gold_type in _MANUAL_TYPES or match_rule == "manual":
        return "MANUAL"
    return "CHECK"


def coverage_rows(
    questions: Sequence[Mapping[str, str]],
    chunks: Sequence[Mapping[str, Any]],
    provenance: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    docs_by_qid: dict[str, set[str]] = defaultdict(set)
    for row in provenance:
        for qid in filter(None, row.get("qids", "").split(";")):
            docs_by_qid[qid].add(row["doc_id"])
    chunk_docs = {str(chunk["chunk_id"]): str(chunk["doc_id"]) for chunk in chunks}
    normalized_chunks = [
        (str(chunk["chunk_id"]), normalize(str(chunk["text"])))
        for chunk in chunks
    ]
    output: list[dict[str, str]] = []
    for question in sorted(questions, key=lambda row: int(row["qid"].lstrip("Q"))):
        route = route_question(question)
        if route != "CHECK":
            output.append({"qid": question["qid"], "result_own": route, "result_pool": route, "chunk_ids": ""})
            continue
        own_docs = docs_by_qid.get(question["qid"], set())
        gold_type = normalize(question.get("gold_type", ""))
        if gold_type in {"set", "list", "ordered_list"}:
            groups = _list_item_alias_groups(question.get("gold", ""), question.get("aliases", ""), gold_type)
            pool_by_item = [
                [
                    chunk_id
                    for chunk_id, text in normalized_chunks
                    if any(_phrase_in_text(item, text) for item in group)
                ]
                for group in groups
            ]
            own_by_item = [
                [chunk_id for chunk_id in matches if chunk_docs[chunk_id] in own_docs]
                for matches in pool_by_item
            ]
            own_found = bool(groups) and all(own_by_item)
            pool_found = bool(groups) and all(pool_by_item)
            selected = own_by_item if own_found else pool_by_item
            chunk_ids = ";".join(
                f"item{index}=" + "|".join(sorted(set(matches)))
                for index, matches in enumerate(selected, start=1)
            )
        else:
            pool_matches = [
                chunk_id
                for chunk_id, text in normalized_chunks
                if _match_normalized(question, text)
            ]
            own_matches = [chunk_id for chunk_id in pool_matches if chunk_docs[chunk_id] in own_docs]
            own_found = bool(own_matches)
            pool_found = bool(pool_matches)
            chunk_ids = ";".join(sorted(set(own_matches or pool_matches)))
        output.append(
            {
                "qid": question["qid"],
                "result_own": "FOUND" if own_found else "NOT_FOUND",
                "result_pool": "FOUND" if pool_found else "NOT_FOUND",
                "chunk_ids": chunk_ids,
            }
        )
    return output


def load_questions(docx_csv: str | Path, drafts_csv: str | Path) -> list[dict[str, str]]:
    with Path(drafts_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        drafts = {row["qid"]: row for row in csv.DictReader(handle)}
    with Path(docx_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        source = list(csv.DictReader(handle))
    questions: list[dict[str, str]] = []
    for row in source:
        if row.get("status") == "CANCELLED":
            continue
        draft = drafts.get(row["qid"], {})
        questions.append(
            {
                "qid": row["qid"],
                "status": row.get("status", ""),
                "question": row.get("final_question") or row.get("original_question", ""),
                "gold": row.get("gold", ""),
                "gold_type": draft.get("gold_type_proposed") or row.get("gold_type", ""),
                "aliases": draft.get("aliases", ""),
                "match_rule": draft.get("match_rule", ""),
            }
        )
    return questions


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_provenance(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_coverage(rows: Sequence[Mapping[str, str]], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("qid", "result_own", "result_pool", "chunk_ids"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
