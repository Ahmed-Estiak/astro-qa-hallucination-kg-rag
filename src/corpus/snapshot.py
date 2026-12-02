from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import socket
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlencode, urlsplit
from urllib.request import Request, urlopen

from .dates import DateExtraction, extract_dates


MANIFEST_FIELDS = (
    "url_id",
    "url",
    "final_url",
    "domain",
    "reliability",
    "http_status",
    "status",
    "content_type",
    "retrieved_at",
    "sha256",
    "bytes",
    "wiki_revid",
    "pub_date",
    "pub_precision",
    "pub_method",
    "modified_date",
    "mod_precision",
    "mod_method",
    "date_conflict",
    "effective_date",
    "effective_from",
    "fetch_note",
)
SAMPLE_FIELDS = (
    "url_id",
    "url",
    "pub_date",
    "modified_date",
    "pub_method",
    "mod_method",
    "user_pub_date",
    "user_modified_date",
    "user_ok",
)

_PAYWALL_RE = re.compile(
    r"\b(?:access denied|you do not have permission to access|you don't have permission to access|"
    r"please log in to continue|sign in to continue|subscribe to continue reading|captcha)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FetchSettings:
    timeout_seconds: float
    max_retries: int
    same_host_delay_seconds: float
    retry_backoff_seconds: tuple[float, ...]
    user_agent: str


@dataclass(frozen=True)
class HttpResponse:
    status: int
    final_url: str
    content_type: str
    charset: str
    body: bytes


class WikipediaFetchError(ValueError):
    def __init__(self, status: str, note: str):
        super().__init__(note)
        self.status = status


class HostRateLimiter:
    def __init__(
        self,
        delay_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.delay_seconds = delay_seconds
        self.clock = clock
        self.sleeper = sleeper
        self.last_request: dict[str, float] = {}

    def wait(self, url: str) -> None:
        host = urlsplit(url).netloc.casefold()
        previous = self.last_request.get(host)
        now = self.clock()
        if previous is not None:
            remaining = self.delay_seconds - (now - previous)
            if remaining > 0:
                self.sleeper(remaining)
        self.last_request[host] = self.clock()


class WebSnapshotter:
    def __init__(self, raw_root: str | Path, settings: FetchSettings):
        self.raw_root = Path(raw_root)
        self.web_dir = self.raw_root / "web"
        self.meta_dir = self.raw_root / "web_meta"
        self.web_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.limiter = HostRateLimiter(settings.same_host_delay_seconds)

    def fetch_row(self, source: Mapping[str, str], *, force: bool = False) -> dict[str, str]:
        url_id = source["url_id"]
        snapshot_path = self.web_dir / f"{url_id}.html"
        meta_path = self.meta_dir / f"{url_id}.json"
        existing = self._load_existing(meta_path)
        if not force and existing and snapshot_path.exists():
            return self._authoritative_existing(existing, snapshot_path, meta_path)
        if not force and existing and existing.get("status") == "ok":
            raise OSError(f"NEEDS-USER: metadata says ok but snapshot is missing for {url_id}")

        url = source["url"]
        retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        wiki_revid = ""
        wiki_timestamp: str | None = None
        note = ""
        try:
            if _is_wikipedia(url):
                response, wiki_revid, wiki_timestamp = self._fetch_wikipedia(url)
            else:
                response = self._request_with_retries(url)
        except WikipediaFetchError as exc:
            result = self._empty_result(source, retrieved_at, exc.status, str(exc))
            self._write_meta(meta_path, result)
            return result
        except TimeoutError as exc:
            result = self._empty_result(source, retrieved_at, "timeout", str(exc))
            self._write_meta(meta_path, result)
            return result
        except (OSError, ValueError) as exc:
            result = self._empty_result(source, retrieved_at, "http_error_0", str(exc))
            self._write_meta(meta_path, result)
            return result

        raw_hash = hashlib.sha256(response.body).hexdigest()
        if response.body:
            snapshot_path.write_bytes(response.body)
        elif force:
            snapshot_path.unlink(missing_ok=True)

        status = _classify_status(response)
        if status == "blocked/paywall" and response.status not in (401, 403):
            note = "deterministic login/paywall marker in HTML"
        elif status == "not_html":
            note = "non-HTML response; no dates extracted"

        dates = DateExtraction()
        if status == "ok":
            html = response.body.decode(response.charset or "utf-8", errors="replace")
            dates = extract_dates(
                html,
                page_url=url,
                retrieved_at=retrieved_at,
                wikipedia_revision_timestamp=wiki_timestamp,
            )

        result = {
            "url_id": url_id,
            "url": url,
            "final_url": response.final_url,
            "domain": source["domain"],
            "reliability": source.get("resolved_reliability", source.get("reliability", "")),
            "http_status": str(response.status),
            "status": status,
            "content_type": response.content_type,
            "retrieved_at": retrieved_at,
            "sha256": raw_hash,
            "bytes": str(len(response.body)),
            "wiki_revid": wiki_revid,
            **dates.to_dict(),
            "fetch_note": note,
        }
        self._write_meta(meta_path, result)
        return result

    def write_local_metadata(self, result: Mapping[str, str]) -> None:
        """Persist an audited metadata-only adjustment to an already fetched row."""
        self._write_meta(self.meta_dir / f"{result['url_id']}.json", result)

    def load_local_result(self, source: Mapping[str, str]) -> dict[str, str]:
        """Load one completed local attempt without making a network request."""
        url_id = source["url_id"]
        snapshot_path = self.web_dir / f"{url_id}.html"
        meta_path = self.meta_dir / f"{url_id}.json"
        existing = self._load_existing(meta_path)
        if existing is None:
            raise OSError(f"Missing local fetch metadata for {url_id}")
        if snapshot_path.exists():
            return self._authoritative_existing(existing, snapshot_path, meta_path)
        if existing.get("sha256") or str(existing.get("bytes", "0")) != "0":
            raise OSError(f"Missing local snapshot bytes for {url_id}")
        return {field: str(existing.get(field, "")) for field in MANIFEST_FIELDS}

    def recompute_local_dates(self, source: Mapping[str, str]) -> dict[str, str]:
        """Rebuild date fields from the immutable local snapshot without network access."""
        result = self.load_local_result(source)
        if result.get("status") != "ok":
            return result
        snapshot_path = self.web_dir / f"{source['url_id']}.html"
        content_type = result.get("content_type", "")
        charset_match = re.search(r"charset=([^;\s]+)", content_type, re.IGNORECASE)
        charset = charset_match.group(1).strip('"\'') if charset_match else "utf-8"
        html = snapshot_path.read_bytes().decode(charset, errors="replace")
        wiki_timestamp = (
            result.get("modified_date") if result.get("mod_method") == "wikipedia_revision" else None
        )
        dates = extract_dates(
            html,
            page_url=result.get("url") or source["url"],
            retrieved_at=result["retrieved_at"],
            wikipedia_revision_timestamp=wiki_timestamp,
        )
        result.update(dates.to_dict())
        self._write_meta(self.meta_dir / f"{source['url_id']}.json", result)
        return result

    def _authoritative_existing(
        self, existing: Mapping[str, object], snapshot_path: Path, meta_path: Path
    ) -> dict[str, str]:
        """Treat the first stored bytes as authoritative and never overwrite them."""
        stored = snapshot_path.read_bytes()
        result = {field: str(existing.get(field, "")) for field in MANIFEST_FIELDS}
        result["sha256"] = hashlib.sha256(stored).hexdigest()
        result["bytes"] = str(len(stored))
        self._write_meta(meta_path, result)
        return result

    def _fetch_wikipedia(self, page_url: str) -> tuple[HttpResponse, str, str]:
        parts = urlsplit(page_url)
        title = _wikipedia_title(parts.path, parts.query)
        if not title:
            raise ValueError("NEEDS-USER: unsupported Wikipedia URL; cannot derive page title")
        api_url = f"{parts.scheme or 'https'}://{parts.netloc}/w/api.php"
        query_url = api_url + "?" + urlencode(
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "ids|timestamp",
                "redirects": "1",
                "titles": title,
                "format": "json",
                "formatversion": "2",
            }
        )
        query_response = self._request_with_retries(query_url)
        if query_response.status != 200:
            raise WikipediaFetchError(
                "wiki_api_error", f"Wikipedia revision API returned HTTP {query_response.status}"
            )
        try:
            payload = json.loads(query_response.body.decode(query_response.charset or "utf-8"))
            query = payload["query"]
            page = query["pages"][0]
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise WikipediaFetchError(
                "wiki_api_error", f"Malformed Wikipedia revision response: {exc}"
            ) from exc
        if "missing" in page or "invalid" in page:
            raise WikipediaFetchError(
                "wiki_missing_page", f"Wikipedia page is missing or invalid: {page.get('title', title)}"
            )
        revisions = page.get("revisions")
        if not isinstance(revisions, list) or not revisions:
            raise WikipediaFetchError(
                "wiki_api_error", "Wikipedia revision response has no revisions"
            )
        try:
            revision = revisions[0]
            revid = str(revision["revid"])
            timestamp = str(revision["timestamp"])
            resolved_title = _resolved_wikipedia_title(query, title, page)
        except (KeyError, TypeError, ValueError) as exc:
            raise WikipediaFetchError(
                "wiki_api_error", f"Malformed Wikipedia revision record: {exc}"
            ) from exc

        parse_url = api_url + "?" + urlencode(
            {
                "action": "parse",
                "oldid": revid,
                "prop": "text",
                "format": "json",
                "formatversion": "2",
            }
        )
        parse_response = self._request_with_retries(parse_url)
        if parse_response.status != 200:
            raise WikipediaFetchError(
                "wiki_api_error", f"Wikipedia parse API returned HTTP {parse_response.status}"
            )
        try:
            parsed = json.loads(parse_response.body.decode(parse_response.charset or "utf-8"))
            html = str(parsed["parse"]["text"]).encode("utf-8")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise WikipediaFetchError(
                "wiki_api_error", f"Malformed Wikipedia parse response: {exc}"
            ) from exc
        exact_url = f"{parts.scheme or 'https'}://{parts.netloc}/w/index.php?" + urlencode(
            {"title": resolved_title, "oldid": revid}
        )
        return HttpResponse(200, exact_url, "text/html; charset=utf-8", "utf-8", html), revid, timestamp

    def _request_with_retries(self, url: str) -> HttpResponse:
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            self.limiter.wait(url)
            request = Request(
                url,
                headers={
                    "User-Agent": self.settings.user_agent,
                    "Accept": "text/html,application/xhtml+xml,application/json;q=0.8,*/*;q=0.5",
                },
            )
            try:
                with urlopen(request, timeout=self.settings.timeout_seconds) as response:
                    content_type = response.headers.get("Content-Type", "")
                    return HttpResponse(
                        status=int(response.status),
                        final_url=response.geturl(),
                        content_type=content_type,
                        charset=response.headers.get_content_charset() or "utf-8",
                        body=response.read(),
                    )
            except HTTPError as exc:
                content_type = exc.headers.get("Content-Type", "") if exc.headers else ""
                body = exc.read() if exc.fp is not None else b""
                response = HttpResponse(
                    status=int(exc.code),
                    final_url=exc.geturl(),
                    content_type=content_type,
                    charset=exc.headers.get_content_charset() if exc.headers else "utf-8",
                    body=body,
                )
                if exc.code not in {429, 500, 502, 503, 504} or attempt >= self.settings.max_retries:
                    return response
                last_error = exc
            except (TimeoutError, socket.timeout) as exc:
                last_error = exc
                if attempt >= self.settings.max_retries:
                    raise TimeoutError(f"request timed out after {attempt + 1} attempts") from exc
            except URLError as exc:
                last_error = exc
                if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                    if attempt >= self.settings.max_retries:
                        raise TimeoutError(f"request timed out after {attempt + 1} attempts") from exc
                else:
                    raise OSError(f"network error: {exc.reason}") from exc

            if attempt < self.settings.max_retries:
                backoff = self.settings.retry_backoff_seconds[
                    min(attempt, len(self.settings.retry_backoff_seconds) - 1)
                ]
                time.sleep(backoff)
        raise OSError(f"request failed: {last_error}")

    @staticmethod
    def _load_existing(path: Path) -> dict[str, object] | None:
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def _write_meta(path: Path, result: Mapping[str, str]) -> None:
        path.write_text(
            json.dumps(dict(result), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _empty_result(
        source: Mapping[str, str], retrieved_at: str, status: str, note: str
    ) -> dict[str, str]:
        return {
            "url_id": source["url_id"],
            "url": source["url"],
            "final_url": "",
            "domain": source["domain"],
            "reliability": source.get("resolved_reliability", source.get("reliability", "")),
            "http_status": "",
            "status": status,
            "content_type": "",
            "retrieved_at": retrieved_at,
            "sha256": "",
            "bytes": "0",
            "wiki_revid": "",
            **DateExtraction().to_dict(),
            "fetch_note": note[:500],
        }


def load_scenario_a_sources(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    selected = [
        row
        for row in rows
        if row.get("is_pdf_link", "").strip().casefold() == "no"
        and row.get("corpus_A_skip_pdf_links", "").strip().casefold() == "keep"
        and row.get("include", "yes").strip().casefold() != "no"
    ]
    return selected


def load_reliability_table(path: str | Path) -> dict[str, str]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {str(row["domain"]).casefold(): str(row["tier"]).strip() for row in rows}


def resolve_reliability(
    source: Mapping[str, str], domain_table: Mapping[str, str]
) -> tuple[str, str]:
    domain = source["domain"].casefold().removeprefix("www.")
    if domain == "nature.com":
        return (
            "Low" if "/articles/d41586" in urlsplit(source["url"]).path.casefold() else "High"
        ), ""
    tier = domain_table.get(domain, "")
    if tier in {"High", "Low"}:
        return tier, ""
    return "", f"{source['url_id']}: NEEDS-USER reliability for domain {domain!r} (table={tier!r})"


def select_dry_run_sources(sources: Sequence[dict[str, str]], size: int) -> list[dict[str, str]]:
    buckets = (
        lambda row: "wikipedia.org" in row["domain"],
        lambda row: row["domain"].endswith("nasa.gov"),
        lambda row: row["domain"] == "arxiv.org",
        lambda row: row.get("reliability") == "Low" and "wikipedia.org" not in row["domain"],
    )
    chosen: list[dict[str, str]] = []
    seen: set[str] = set()
    for predicate in buckets:
        for row in sources:
            if predicate(row) and row["url_id"] not in seen:
                chosen.append(row)
                seen.add(row["url_id"])
                break
    used_domains = {row["domain"] for row in chosen}
    for row in sources:
        if len(chosen) >= size:
            break
        if row["url_id"] in seen:
            continue
        if row["domain"] not in used_domains or len(chosen) + 3 >= size:
            chosen.append(row)
            seen.add(row["url_id"])
            used_domains.add(row["domain"])
    return chosen[:size]


def write_manifest(rows: Sequence[Mapping[str, str]], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in sorted(rows, key=lambda item: item["url_id"]):
            writer.writerow({field: row.get(field, "") for field in MANIFEST_FIELDS})


def write_date_sample(
    rows: Sequence[Mapping[str, str]], path: str | Path, *, size: int, seed: int
) -> list[dict[str, str]]:
    ok_rows = [dict(row) for row in rows if row.get("status") == "ok"]
    if len(ok_rows) < size:
        raise ValueError(f"Need {size} ok documents for date sample; only {len(ok_rows)} available")
    rng = random.Random(seed)
    by_method: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in ok_rows:
        by_method[row.get("pub_method", "unknown")].append(row)
    for values in by_method.values():
        rng.shuffle(values)

    selected: list[dict[str, str]] = []
    unknown = by_method.pop("unknown", [])
    unknown_quota = min(5, len(unknown), size)
    selected.extend(unknown[:unknown_quota])
    methods = sorted(by_method)
    for method in methods:
        if len(selected) < size and by_method[method]:
            selected.append(by_method[method].pop())
    remaining = [row for values in by_method.values() for row in values]
    remaining.extend(unknown[unknown_quota:])
    rng.shuffle(remaining)
    used = {row["url_id"] for row in selected}
    selected.extend(row for row in remaining if row["url_id"] not in used)
    selected = selected[:size]

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in selected:
            writer.writerow(
                {
                    "url_id": row["url_id"],
                    "url": row["url"],
                    "pub_date": row.get("pub_date", ""),
                    "modified_date": row.get("modified_date", ""),
                    "pub_method": row.get("pub_method", "unknown"),
                    "mod_method": row.get("mod_method", "unknown"),
                    "user_pub_date": "",
                    "user_modified_date": "",
                    "user_ok": "",
                }
            )
    return selected


def build_report(
    manifest: Sequence[Mapping[str, str]],
    sources: Sequence[Mapping[str, str]],
    needs_user: Sequence[str],
) -> str:
    total = len(manifest)
    status_counts = Counter(row.get("status", "") for row in manifest)
    pub_counts = Counter(row.get("pub_method", "unknown") for row in manifest)
    mod_counts = Counter(row.get("mod_method", "unknown") for row in manifest)
    reliability_counts = Counter(row.get("reliability", "") or "NEEDS-USER" for row in manifest)
    effective_count = sum(bool(row.get("effective_date")) for row in manifest)
    conflict_count = sum(row.get("date_conflict") == "yes" for row in manifest)
    source_by_id = {row["url_id"]: row for row in sources}
    manifest_by_id = {row["url_id"]: row for row in manifest}

    qid_urls: dict[str, list[str]] = defaultdict(list)
    for source in sources:
        for qid in filter(None, source.get("qids", "").split(";")):
            qid_urls[qid].append(source["url_id"])
    all_failed_qids = sorted(
        qid
        for qid, url_ids in qid_urls.items()
        if url_ids and all(manifest_by_id[url_id].get("status") != "ok" for url_id in url_ids)
    )
    non_html = [row for row in manifest if row.get("status") == "not_html"]
    failed = [row for row in manifest if row.get("status") != "ok"]

    lines = [
        "# web corpus snapshot",
        "",
        f"Scenario A attempted **{total}** unique non-PDF web URLs. Raw response bytes and local fetch metadata are stored only in ignored `data/corpus_raw/`. No source substitution was used.",
        "",
        "## Fetch status",
        "",
        "| Status | Count | Percent |",
        "|---|---:|---:|",
    ]
    for status, count in sorted(status_counts.items()):
        lines.append(f"| {status} | {count} | {_percent(count, total)} |")

    lines.extend(["", "## Publication-date coverage", "", "| Method | Count | Percent |", "|---|---:|---:|"])
    for method, count in sorted(pub_counts.items()):
        lines.append(f"| {method} | {count} | {_percent(count, total)} |")
    lines.extend(["", "## Modified-date coverage", "", "| Method | Count | Percent |", "|---|---:|---:|"])
    for method, count in sorted(mod_counts.items()):
        lines.append(f"| {method} | {count} | {_percent(count, total)} |")
    lines.extend(
        [
            "",
            "## Effective-date and reliability coverage",
            "",
            f"Effective date available: **{effective_count}/{total} ({_percent(effective_count, total)})**. T1 later uses modified date, otherwise publication date; undated documents receive no recency boost.",
            "",
            f"JSON-LD candidate disagreement flagged: **{conflict_count}/{total} ({_percent(conflict_count, total)})**. The locked deterministic preference rule selected the stored date; the manual date-check sample must be reviewed before corpus freeze.",
            "",
            "| Reliability | Count | Percent |",
            "|---|---:|---:|",
        ]
    )
    for tier, count in sorted(reliability_counts.items()):
        lines.append(f"| {tier} | {count} | {_percent(count, total)} |")

    lines.extend(["", "## Non-HTML responses", ""])
    if non_html:
        for row in non_html:
            source = source_by_id[row["url_id"]]
            lines.append(
                f"- {row['url_id']} `{row.get('content_type', '')}` — {row['url']} — questions: {source.get('qids', '') or 'none'}"
            )
    else:
        lines.append("None.")

    lines.extend(["", "## Failed or blocked URLs", ""])
    if failed:
        for row in failed:
            source = source_by_id[row["url_id"]]
            lines.append(
                f"- {row['url_id']} `{row.get('status', '')}` HTTP `{row.get('http_status', '') or 'n/a'}` — {row['url']} — questions: {source.get('qids', '') or 'none'} — note: {row.get('fetch_note', '') or 'none'}"
            )
    else:
        lines.append("None.")

    lines.extend(["", "## Questions whose every scenario-A web source failed", ""])
    lines.append(", ".join(all_failed_qids) if all_failed_qids else "None.")

    no_web_qids = ["Q36"] if "Q36" not in qid_urls else []
    combined_needs = list(needs_user)
    combined_needs.append(
        "Complete the 30-row `data/raw/date_check_sample.csv` manual date review before corpus freeze."
    )
    if no_web_qids:
        combined_needs.append(
            "Q36 has no scenario-A web URL because all listed links are PDFs; verify that a local PDF covers it."
        )
    combined_needs.extend(
        f"Review {row['url_id']} ({row['status']}): {row['url']}" for row in failed
    )
    lines.extend(["", "## NEEDS-USER", ""])
    if combined_needs:
        lines.extend(f"- {item}" for item in dict.fromkeys(combined_needs))
    else:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def _classify_status(response: HttpResponse) -> str:
    if response.status in (401, 403):
        return "blocked/paywall"
    if response.status < 200 or response.status >= 300:
        return f"http_error_{response.status}"
    mime = response.content_type.split(";", 1)[0].strip().casefold()
    if mime not in {"text/html", "application/xhtml+xml"}:
        return "not_html"
    preview = response.body[:20000].decode(response.charset or "utf-8", errors="replace")
    if _PAYWALL_RE.search(preview):
        return "blocked/paywall"
    return "ok"


def _is_wikipedia(url: str) -> bool:
    host = urlsplit(url).netloc.casefold().split(":", 1)[0]
    return host == "wikipedia.org" or host.endswith(".wikipedia.org")


def _wikipedia_title(path: str, query: str) -> str:
    if path.startswith("/wiki/"):
        return unquote(path[len("/wiki/") :]).replace("_", " ")
    if path.endswith("/w/index.php"):
        return parse_qs(query).get("title", [""])[0].replace("_", " ")
    return ""


def _resolved_wikipedia_title(
    query_payload: Mapping[str, object], original_title: str, page: Mapping[str, object]
) -> str:
    """Follow MediaWiki normalization/redirect metadata and prefer the resolved page title."""
    resolved = original_title
    for key in ("normalized", "redirects"):
        records = query_payload.get(key, [])
        if not isinstance(records, list):
            continue
        for record in records:
            if isinstance(record, Mapping) and str(record.get("from", "")) == resolved:
                resolved = str(record.get("to", resolved))
    return str(page.get("title") or resolved)


def _percent(count: int, total: int) -> str:
    return f"{(100 * count / total):.1f}%" if total else "0.0%"
