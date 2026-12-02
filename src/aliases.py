"""One alias format for `questions.csv`, one parser for scorer, coverage, benchmark
validator and review sheet.

- set/list gold (`set`, `list`, `ordered_list`): JSON object `{"<gold item>": ["alias", …]}`;
- every other (scalar) gold type: JSON list `["alias", …]`;
- an empty cell means no aliases.

Invalid JSON or the wrong shape for the gold_type raises `AliasFormatError` — there is no silent
fallback to the old `;` / `|` / `label = a / b` formats (convert them with
`scripts/convert_aliases.py`). Evaluation-side only: system code never reads aliases.
"""
from __future__ import annotations

import json
import re
from typing import Mapping, Union

COLLECTION_GOLD_TYPES = frozenset({"set", "list", "ordered_list"})
_ITEM_SPLIT = re.compile(r"\s*(?:\||;|\n|,\s*|>|=)\s*")

Aliases = Union[list[str], dict[str, list[str]]]


class AliasFormatError(ValueError):
    """The aliases cell is not valid JSON of the shape its gold_type requires."""


def is_collection_type(gold_type: object) -> bool:
    return str(gold_type or "").strip().casefold().replace("-", "_") in COLLECTION_GOLD_TYPES


def _string_list(values: object, where: str) -> list[str]:
    if not isinstance(values, list):
        raise AliasFormatError(f"{where} must be a JSON list of strings")
    result: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise AliasFormatError(f"{where} must contain only non-empty strings")
        if value.strip() not in result:
            result.append(value.strip())
    return result


def parse_aliases(value: object, gold_type: object) -> Aliases:
    """Parse one aliases cell (a JSON string, or an already-parsed list/dict) for its gold_type.

    Returns a list for scalar gold and a dict item → aliases for set/list gold; empty → empty.
    """
    collection = is_collection_type(gold_type)
    if value is None or (isinstance(value, str) and not value.strip()):
        return {} if collection else []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise AliasFormatError(f"aliases are not valid JSON: {exc.msg}") from exc
    else:
        parsed = value
    if collection:
        if not isinstance(parsed, Mapping):
            raise AliasFormatError(
                f"aliases for {gold_type} gold must be a JSON object {{\"item\": [\"alias\", ...]}}"
            )
        result: dict[str, list[str]] = {}
        for item, values in parsed.items():
            if not isinstance(item, str) or not item.strip():
                raise AliasFormatError("alias object keys must be non-empty gold items")
            result[item.strip()] = _string_list(values, f"aliases of item {item!r}")
        return result
    if isinstance(parsed, Mapping):
        raise AliasFormatError(f"aliases for {gold_type} gold must be a JSON list, not an object")
    return _string_list(parsed, "aliases")


def format_aliases(aliases: Aliases) -> str:
    """Canonical compact JSON for a parsed alias value (empty → empty cell)."""
    if not aliases:
        return ""
    return json.dumps(aliases, ensure_ascii=False, separators=(",", ":"))


def flat_aliases(aliases: Aliases | None) -> list[str]:
    """All alias strings, whatever the shape (for whole-answer matching)."""
    if not aliases:
        return []
    if isinstance(aliases, Mapping):
        return [alias for values in aliases.values() for alias in values]
    return list(aliases)


def gold_items(gold: object) -> list[str]:
    """Items of a set/list gold, split like the scorer (`,` `;` `|` `>` `=` newline, or JSON list)."""
    text = str(gold or "").strip()
    if text.startswith("["):
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, list):
            return [str(item).strip() for item in loaded if str(item).strip()]
    return [item for item in _ITEM_SPLIT.split(text) if item]


def unknown_alias_items(aliases: Aliases, gold: object) -> list[str]:
    """Keys of a collection alias object that are not items of the gold (case-insensitive)."""
    if not isinstance(aliases, Mapping):
        return []
    items = {item.casefold() for item in gold_items(gold)}
    return [key for key in aliases if key.casefold() not in items]
