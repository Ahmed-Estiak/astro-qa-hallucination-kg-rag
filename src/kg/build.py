"""Build the KG from the Fact Bank (proposal §6.1, §6.5, §6.8.3).

`python -m src.kg.build` reads `kg.fact_bank` and `kg.registry` (paths in config.yaml),
validates both (`src.kg.schema`), and writes:
- `kg.triples`: one JSON triple per line (entity, attribute, value, unit, valid_from,
  valid_from_precision, fact_id, source_url_id), sorted by entity, attribute, valid_from, fact_id;
  only `valid_from` is stored — the end of a record is the next record's valid_from (§6.8.3);
- `kg.registry_build`: entity → category labels + name variants (no values, §6.5);
- `kg.manifest`: sha256 + row counts of inputs and outputs, the `kg:` config hash, and every
  excluded invalid fact with its input line, fact id and reasons.
Annotation columns (source_note, source_qids, verified_by, verification_date, exception_note)
stay in the Fact Bank only. `source_url_id` is not a template column any more
but is still accepted; the triple keeps its `source_url_id` key, empty when the column is absent.
Deterministic: same inputs → byte-identical outputs (no timestamps). Run once on final inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from src.config import load_config
from src.kg.schema import (
    ACCEPTED_FACT_COLUMNS,
    OPTIONAL_FACT_COLUMNS,
    REGISTRY_COLUMNS,
    FactRow,
    KGRules,
    RegistryEntry,
    anchor_date,
    read_csv,
    validate_fact_bank,
    validate_registry,
)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 1


def sha256_file(path: Path) -> str:
    """sha256 of a build input/output with line endings normalised (CRLF -> LF), so a Windows
    checkout (core.autocrlf) and a Linux clone of the same commit give the same hash."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def triple(fact: FactRow) -> dict[str, str]:
    """The system-facing triple of one fact (no annotation columns)."""
    return {
        "fact_id": fact.fact_id,
        "entity": fact.entity,
        "attribute": fact.attribute,
        "value": fact.value,
        "unit": fact.unit,
        "valid_from": fact.valid_from,
        "valid_from_precision": fact.valid_from_precision,
        "source_url_id": fact.source_url_id,
    }


def sort_facts(facts: list[FactRow], anchor: str) -> list[FactRow]:
    """Chronological per (entity, attribute); undated (single) records sort first."""
    def key(f: FactRow) -> tuple[str, str, str, str]:
        point = anchor_date(f.valid_from, anchor)
        return (f.entity, f.attribute, point.isoformat() if point else "", f.fact_id)
    return sorted(facts, key=key)


def registry_json(entries: Mapping[str, RegistryEntry]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "entities": {e.entity: {"categories": list(e.categories), "aliases": list(e.aliases)}
                     for e in entries.values()},
    }


def _resolve(path: str | Path, root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def build_kg(config: Mapping[str, Any], root: Path = ROOT, locked_snapshot: bool = False) -> dict[str, Any]:
    """Validate the Fact Bank + registry and write triples, registry JSON and manifest.
    Invalid fact rows are excluded and reported; valid facts are still built. Raises `KGError`
    only when structural validation (config, input/header or registry) fails."""
    kg = config["kg"]
    rules = KGRules.from_config(config)
    fact_path, registry_path = _resolve(kg["fact_bank"], root), _resolve(kg["registry"], root)
    entries = validate_registry(read_csv(registry_path, REGISTRY_COLUMNS), rules)
    warnings: list[str] = []
    exclusions: list[dict[str, Any]] = []
    fact_rows = read_csv(fact_path, ACCEPTED_FACT_COLUMNS, OPTIONAL_FACT_COLUMNS)
    facts = validate_fact_bank(
        fact_rows, rules, entries.keys(), warnings, exclusions,
        locked_snapshot=locked_snapshot,
    )
    facts = sort_facts(facts, rules.valid_from_anchor)

    out_triples = _resolve(kg["triples"], root)
    out_registry = _resolve(kg["registry_build"], root)
    out_manifest = _resolve(kg["manifest"], root)
    for path in (out_triples, out_registry, out_manifest):
        path.parent.mkdir(parents=True, exist_ok=True)
    out_triples.write_text("".join(_dumps(triple(f)) + "\n" for f in facts), encoding="utf-8")
    out_registry.write_text(json.dumps(registry_json(entries), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                            encoding="utf-8")

    def rel(p: Path) -> str:
        try:
            return p.relative_to(root).as_posix()
        except ValueError:
            return p.as_posix()

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "config_kg_sha256": hashlib.sha256(_dumps(kg).encode("utf-8")).hexdigest(),
        "inputs": {
            "fact_bank": {"path": rel(fact_path), "sha256": sha256_file(fact_path), "rows": len(fact_rows)},
            "registry": {"path": rel(registry_path), "sha256": sha256_file(registry_path), "entities": len(entries)},
        },
        "outputs": {
            "triples": {"path": rel(out_triples), "sha256": sha256_file(out_triples), "rows": len(facts)},
            "registry": {"path": rel(out_registry), "sha256": sha256_file(out_registry), "entities": len(entries)},
        },
        "counts": {
            "included_fact_rows": len(facts),
            "excluded_fact_rows": len(exclusions),
            "entity_attribute_pairs": len({(f.entity, f.attribute) for f in facts}),
            "undated_records": sum(1 for f in facts if not f.valid_from),
            "valid_from_basis": {b: sum(1 for f in facts if f.valid_from_basis == b)
                                 for b in ("exact", "pub_date_same_month", "period_start")},
            "exception_records": sum(1 for f in facts if f.exception_note),
            "record_fact_rows": sum(1 for f in facts if f.attribute in rules.record_attributes),
        },
        # Guideline exceptions (derived/comparative wording kept with a note) and record facts
        # = deviations from proposal §6.1, reported in the thesis (user, 2026-10-17).
        "warnings": warnings,
        "excluded_facts": exclusions,
    }
    out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                            encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the KG from the Fact Bank + registry.")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--locked-snapshot", action="store_true",
                        help="retain row-level verified-snapshot issues as warnings")
    args = parser.parse_args()
    manifest = build_kg(load_config(args.config), locked_snapshot=args.locked_snapshot)
    print(json.dumps({
        "outputs": manifest["outputs"],
        "counts": manifest["counts"],
        "warnings": manifest["warnings"],
        "excluded_facts": manifest["excluded_facts"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
