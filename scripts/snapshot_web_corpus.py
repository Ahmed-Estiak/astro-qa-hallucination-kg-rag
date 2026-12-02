from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.corpus.snapshot import (  # noqa: E402
    FetchSettings,
    WebSnapshotter,
    build_report,
    load_reliability_table,
    load_scenario_a_sources,
    resolve_reliability,
    select_dry_run_sources,
    write_date_sample,
    write_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="resumable web corpus snapshot.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Fetch the configured 20-document mixed sample.")
    mode.add_argument("--full", action="store_true", help="Fetch all scenario-A non-PDF URLs and write final outputs.")
    mode.add_argument(
        "--outputs-only",
        action="store_true",
        help="Rebuild committed-safe outputs from completed local metadata without network requests.",
    )
    mode.add_argument(
        "--refetch-url-id",
        action="append",
        metavar="URL_ID",
        help="Re-fetch exactly one failed URL id; repeat for additional ids. Does not rebuild outputs.",
    )
    parser.add_argument(
        "--recompute-dates",
        action="store_true",
        help="With --outputs-only, recompute date fields from immutable local snapshots.",
    )
    parser.add_argument("--config", default="config.yaml")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    paths = config["paths"]
    settings_config = config["web_snapshot"]
    sources = load_scenario_a_sources(paths["source_urls"])
    if len(sources) != int(settings_config["expected_scenario_a_urls"]):
        print(
            f"Refusing to run: expected {settings_config['expected_scenario_a_urls']} scenario-A URLs, found {len(sources)}",
            file=sys.stderr,
        )
        return 2

    reliability_table = load_reliability_table(paths["source_reliability_domains"])
    needs_user: list[str] = []
    for source in sources:
        reliability, issue = resolve_reliability(source, reliability_table)
        source["resolved_reliability"] = reliability
        if issue:
            needs_user.append(issue)

    selected = (
        select_dry_run_sources(sources, int(settings_config["dry_run_size"]))
        if args.dry_run
        else sources
    )
    if args.refetch_url_id:
        requested = set(args.refetch_url_id)
        selected = [source for source in sources if source["url_id"] in requested]
        found = {source["url_id"] for source in selected}
        missing = sorted(requested - found)
        if missing:
            print(f"Unknown or non-scenario-A URL ids: {', '.join(missing)}", file=sys.stderr)
            return 2
    if args.recompute_dates and not args.outputs_only:
        print("--recompute-dates requires --outputs-only", file=sys.stderr)
        return 2
    settings = FetchSettings(
        timeout_seconds=float(settings_config["timeout_seconds"]),
        max_retries=int(settings_config["max_retries"]),
        same_host_delay_seconds=float(settings_config["same_host_delay_seconds"]),
        retry_backoff_seconds=tuple(float(item) for item in settings_config["retry_backoff_seconds"]),
        user_agent=str(settings_config["user_agent"]),
    )
    snapshotter = WebSnapshotter(paths["corpus_raw"], settings)
    if args.outputs_only:
        try:
            loader = snapshotter.recompute_local_dates if args.recompute_dates else snapshotter.load_local_result
            manifest = [loader(source) for source in selected]
        except OSError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"Loaded {len(manifest)} completed local results without network requests.")
    else:
        manifest = []
        for index, source in enumerate(selected, start=1):
            result = snapshotter.fetch_row(source)
            manifest.append(result)
            print(
                f"[{index}/{len(selected)}] {source['url_id']} {result['status']} "
                f"pub={result['pub_method']} mod={result['mod_method']}",
                flush=True,
            )

    if args.refetch_url_id:
        print(f"Re-fetch complete for exactly {len(selected)} requested URL ids; rebuild outputs separately.")
        return 0
    if args.dry_run:
        write_manifest(manifest, Path(paths["corpus_raw"]) / "dry_run_manifest.csv")
        print("Dry run complete; outputs are local-only under data/corpus_raw/.")
        return 0

    write_manifest(manifest, paths["corpus_manifest_web"])
    Path(paths["corpus_snapshot_report"]).write_text(
        build_report(manifest, sources, needs_user), encoding="utf-8"
    )
    write_date_sample(
        manifest,
        paths["date_check_sample"],
        size=int(settings_config["date_sample_size"]),
        seed=int(settings_config["date_sample_seed"]),
    )
    print("Full snapshot complete; committed-safe manifest/report/sample written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
