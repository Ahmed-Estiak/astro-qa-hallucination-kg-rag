"""Check of the 45 corpus documents that gave no chunk.

1. Lists the documents without any chunk.
2. For every question (all splits) whose sources include such a document: the number
   of its other sources that have chunks, and whether every item of the gold answer (or
   one of its aliases) occurs in the chunks of these other sources (automatic string
   match; Yes/No, false-premise, text and multi-part answers are marked for manual check).
3. KG facts whose only source page is such a document (from source_url_union.csv).

Usage: python scripts/empty_documents_check.py
Output: results/empty_documents_questions.csv, results/empty_documents_facts.csv

Needs the corpus documents and chunks, which are not in this repository; the output (identifiers and counts only) is included in results/.
"""
import collections
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"


def norm(u):
    return re.sub(r"^https?://(www\.)?", "", u or "").rstrip("/").lower()


def main():
    docs = {json.loads(l)["doc_id"]: json.loads(l) for l in open(D / "corpus" / "docs.jsonl", encoding="utf-8")}
    n_chunks, text = collections.Counter(), collections.defaultdict(list)
    for l in open(D / "corpus" / "chunks_C100.jsonl", encoding="utf-8"):
        c = json.loads(l)
        n_chunks[c["doc_id"]] += 1
        text[c["doc_id"]].append(c.get("text") or "")
    empty = {k for k in docs if n_chunks[k] == 0}
    url2doc = {norm(d.get("url")): k for k, d in docs.items()}
    for r in csv.DictReader(open(D / "corpus_manifest_web.csv", encoding="utf-8")):
        for u in (r["url"], r["final_url"]):
            url2doc.setdefault(norm(u), "W-" + r["url_id"])

    rows = []
    for q in csv.DictReader(open(D / "questions.csv", encoding="utf-8")):
        ds = [url2doc.get(norm(u)) for u in json.loads(q["sources"] or "[]")]
        hit = [d for d in ds if d in empty]
        if not hit:
            continue
        others = [d for d in ds if d and d not in empty]
        alltext = " ".join(t for d in others for t in text[d])
        g, gt = q["gold"], q["gold_type"]
        if gt in ("yes_no", "false_premise", "text", "multi_part"):
            status = "manual check"
        else:
            aliases = q["aliases"] and json.loads(q["aliases"])
            items = [x.strip() for x in re.split(r";|>|=", g) if x.strip()]
            missing = []
            for it in items:
                forms = [it]
                if isinstance(aliases, dict):
                    forms += aliases.get(it, [])
                elif isinstance(aliases, list) and len(items) == 1:
                    forms += aliases
                ok = False
                for f in forms:
                    f2 = re.sub(r"\s*(AU|kg|km/s/Mpc|moons?|g)$", "", f).strip()
                    pat = re.escape(f2).replace("\\ ", "\\s+")
                    if re.search(r"(?<![\w.])" + pat + r"(?![\w])", alltext, re.I):
                        ok = True
                        break
                if not ok:
                    missing.append(it)
            status = "found" if not missing else "not found: " + "; ".join(missing)
        rows.append([q["qid"], q["split"], " ".join(sorted(hit)), len(others), gt, g, status])
    with open(ROOT / "results" / "empty_documents_questions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "split", "empty_documents", "other_sources_with_chunks", "gold_type", "gold", "answer_in_other_sources"])
        w.writerows(rows)

    empty_ids = {k.split("-", 1)[1] for k in empty}
    srcs = collections.defaultdict(set)
    for r in csv.DictReader(open(D / "source_url_union.csv", encoding="utf-8")):
        for fid in [x for x in re.split(r"[;,\s]+", r["fact_ids"] or "") if x]:
            srcs[fid].add(r["corpus_url_id"] or "NONE")
    only = sorted(f for f, s in srcs.items() if s and s <= empty_ids)
    with open(ROOT / "results" / "empty_documents_facts.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fact_id", "source_url_ids"])
        w.writerows([[fid, " ".join(sorted(srcs[fid]))] for fid in only])
    print(f"{len(empty)} empty documents; {len(rows)} questions cite one; {len(only)} facts only from them")


if __name__ == "__main__":
    main()
