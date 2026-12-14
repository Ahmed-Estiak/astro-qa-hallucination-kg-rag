# astro-qa-hallucination-kg-rag

Benchmark and code for comparing knowledge-graph and RAG grounding against LLM
hallucination on time-dependent astronomy questions.

This repository accompanies the MSc thesis *Evaluation of Structured and
Unstructured Evidence Grounding for Astronomy Question Answering, with a Focus
on Temporal Sensitivity* (Ahmed Estiak, Tampere University, 2026). It contains
the final versions of the benchmark, the knowledge graph, the code of the four
systems and three temporal conditions, the scored answers and every result
table of Chapter 5. Section and table numbers below refer to the thesis.

## Contents

| Path | What it is |
|---|---|
| `data/questions.csv` | 220 questions with gold answer, aliases, match rule, validity date, reasoning types, temporal flag, sub-domain, source URLs and split (Ch. 3.1) |
| `data/questions.freeze.json`, `data/split_assignments.csv`, `data/split_freeze_manifest.json`, `data/raw/split_input.csv` | Benchmark freeze, the frozen split (44 dev-tune, 22 dev-check, 154 test; evaluation set = dev-check + test = 176) and the split labels |
| `data/kg/fact_bank.csv`, `data/kg/registry.csv` | KG fact bank (768 facts) and entity registry (273 entities in 40 categories; an entity in several categories has one row per category) (Ch. 3.2; schema in Appendix C and `src/kg/schema.py`) |
| `data/kg/build/` | KG built from the fact bank (`triples.jsonl`, manifest with hashes) |
| `data/source_url_union.csv` | All 1,028 source URLs; column `fact_ids` links KG facts to their sources |
| `data/raw/source_urls.csv`, `data/raw/source_reliability_domains.csv`, `data/source_url_overrides.csv` | URL list and domain tiers used to fetch the corpus |
| `data/corpus_manifest_web.csv`, `data/corpus_manifest_docs.csv` | Corpus manifests (URL, retrieval time, SHA-256, dates); **no page text** |
| `data/corpus_provenance.csv` | Source of each corpus document: kind (web page, web PDF, local PDF, manually saved page), URL ids, file name of local PDFs and the questions it was collected for; **no page text** |
| `data/model_check_questions.json` | The 20 questions of the small check used to choose the reasoning level (Ch. 4.1); not part of the benchmark |
| `data/cancelled_questions.csv` | The 24 questions that were cancelled during the review of the benchmark (Ch. 3.1) |
| `data/audit/s3_reviewed_fact_covered_final.csv` | Manual S3 evidence sufficiency (Fact Covered) and correctness labels per run (Ch. 4.3) |
| `outputs/scored/scored_runs_final.csv` | All 17,600 answers of the evaluation set (2 models × 10 cells × 176 questions × 5 runs) with the manual correctness label, evidence sufficiency (Fact Covered), manual S3 outcome and the judge verdict |
| `results/` | Every CSV behind the Chapter 5 tables (evaluation set) and the further numbers listed below |
| `results/test_only/` | The same tables for the 154 test questions alone (Ch. 4.6, Ch. 5.3) |
| `results/dev_check/`, `results/dev_tune/` | Inspection-only tables of Appendix E |
| `prompts/` | Prompt v4 for S0 and for the grounded systems S1–S3 (Appendix A) |
| `judge/` | Final judge instructions (G-Eval criterion) for S1/S2 and for S3 (Ch. 4.3, Appendix D) |
| `src/`, `scripts/`, `run.py` | Code (see below) |
| `config.yaml` | All settings used for the thesis runs (no keys) |

Not included: the RAG corpus and any fetched page text or chunks (the
corpus is rebuilt from the URL list, see below), raw model outputs with
evidence text, the manual review workbooks, and API keys.

## Systems and settings

- **S0** – model without evidence. **S1** – naive RAG. **S2** – coverage-aware
  RAG. **S3** – KG grounding (Ch. 3.5).
- **T0** – no temporal handling, **T1** – newest evidence first,
  **T2** – selection by the target date of the question (Ch. 3.6).
- Models: Gemini 3.5 Flash-Lite (API id `gemini-3.5-flash-lite`, key `A`) and
  GPT-5.6 Luna (API id `gpt-5.6-luna`, key `B`); reasoning level low,
  provider default temperature, 1,024 output tokens, 5 runs per question.
  Neither provider offers dated snapshots for these names: all answers were
  generated on 2–4 November 2026 (dev-check 2–3 Nov, test 4 Nov).
- Judge: G-Eval in DeepEval 4.3.2, always the other model (GPT judges Gemini
  answers and the reverse). S3 judge calls 3–8 Nov 2026, S1/S2 26 Nov 2026.
- The final settings are fixed by `config.yaml` (`generation.prompt_version: v4`
  and the retrieval/KG blocks). The code still contains switches and older
  prompt versions that were tried during development on dev-tune; they are
  off or not selected in this configuration.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.13 was used
pip install -r requirements.txt
pip install -r requirements-retrieval.txt           # only for S1/S2 (BGE-M3; GPU recommended)
cp .env.example .env                                 # add GEMINI_API_KEY / OPENAI_API_KEY
```

## Reproducing the results tables (no API calls)

All result tables can be recomputed from the scored runs:

```bash
python scripts/results_package.py --out results_check            # evaluation set → compare with results/
python scripts/results_package.py --split test --out results_check/test_only
python scripts/results_package.py --split dev-check --out results_check/dev_check
```

The CSV files are identical to those in `results/`. (`results/dev_tune/` was
built the same way from the dev-tune scored runs, which are not included.)
The package was built without matplotlib, so figures are skipped; with
matplotlib installed the optional outcome figure fails after all tables have
been written.

### Further tables and numbers

These scripts write the remaining CSVs in `results/`. Unless stated otherwise
they need only the files of this repository.

| Thesis | Script | Output in `results/` |
|---|---|---|
| Table 5.2 (correct runs per question) | `scripts/correct_runs_per_question.py` | `correct_runs_per_question.csv` |
| Table 5.3 (length of the evidence) | `scripts/evidence_length.py` (needs the raw run files, not included) | `evidence_length_per_question.csv`, `evidence_length_summary.csv` |
| Table 5.6 (RQ2 by reasoning type) and the power statement of Ch. 4.5 | `scripts/c20_c21_power_subgroups.py` | `rq2_types_ci.csv` |
| Table 5.9 (change of the evidence between conditions) | `scripts/evidence_change_by_tcond.py` | `evidence_change_by_tcond.csv` |
| Ch. 5.5, judge against the manual S3 labels by group | `scripts/s3_judge_agreement_split.py` | `s3_judge_agreement_split.csv` |
| Ch. 5.6, causes of insufficient S3 evidence | `scripts/s3_insufficiency_causes.py` | `s3_insufficiency_causes.csv` |
| Ch. 4.2.2, labelling statistics | `scripts/labelling_stats_b7.py` | `labelling_stats_b7.csv` |
| Ch. 3.1.2, Q15 with the gold answer 12 | `scripts/q15_sensitivity.py` | `q15_sensitivity_cells.csv`, `q15_sensitivity_comparisons.csv` |
| Ch. 3.3, corpus documents without chunks | `scripts/empty_documents_check.py` (needs the corpus, not included) | `empty_documents_facts.csv`, `empty_documents_questions.csv` |
| Ch. 6.2, S3 fact delivery on dev-tune and the evaluation set | `scripts/s3_fact_delivery_by_split.py` (needs the dev-tune scored runs, not included) | `s3_fact_delivery_by_split.csv` |
| Appendix E, Q27 with the gold answer 6 | `scripts/dev_tune_q27_sensitivity.py` (needs the dev-tune scored runs, not included) | `dev_tune_q27_sensitivity.csv` |

`scripts/judge_abstention_reasons.py` lists how the judge treated the
abstentions of S1 and S2 (Ch. 4.3); it needs the raw judge outputs, and its
output is not included because it quotes the evidence.

## Re-running the pipeline (API calls)

1. **KG** (Ch. 3.2): `python -m src.kg.build --locked-snapshot` rebuilds
   `data/kg/build/` from the fact bank and registry.
2. **Corpus** (Ch. 3.3): `python scripts/snapshot_web_corpus.py --full` fetches
   the web sources listed in `data/raw/source_urls.csv`;
   `python scripts/build_corpus.py --full` extracts text (PDF sources from
   `PDF_SOURCE_DIR`) and cuts the chunks; `python scripts/finalize_corpus_metadata.py`
   refreshes the manifest. Web pages change, so a new snapshot will not be
   byte-identical to the one frozen on 26 October 2026; compare with the
   SHA-256 values in the manifests. A few sources were saved by hand, and 95 PDFs were collected as local files; `data/corpus_provenance.csv` gives their file names and questions, so they can be found again.
3. **Answers** (Ch. 3.5–3.6, 4.1):
   ```bash
   python run.py --system s0 --model A --split test --thinking-level low --repeat-index 0   # repeat 0..4
   python -m src.systems.runner --system s1 --tcond T0 --split test --model A               # 5 repeats on test
   python -m src.systems.runner --system s2 --tcond T2 --split test --model B
   python -m src.systems.runner --system s3 --tcond T1 --split dev-check --model A --repeats 5
   ```
   `--mock` runs the grounded systems offline with a mock model.
4. **Judge** (Ch. 4.3): `scripts/deepeval_s3_support.py --run-file <S3 run> --split test --tcond T0 --repeat-index 0 --judge-model-key B --output <file>`
   for S3; `scripts/build_deepeval_v2_heldout_input.py` and
   `scripts/deepeval_support_pilot.py --input-file <file>` for S1/S2. Use judge
   key `B` for answers of model A and `A` for answers of model B.
5. **Manual labels and final table** (Ch. 4.2–4.4): correctness and S3 Fact
   Covered were labelled by hand in review workbooks;
   `scripts/cell_summary.py` and `scripts/build_scored_runs_final.py` turn
   them into `outputs/scored/scored_runs_final.csv`. The workbooks are not
   included, but their labels are in that file.
6. **Statistics** (Ch. 4.5–4.6): `scripts/results_package.py` (see above).

## Labels

All correctness labels and all S3 evidence sufficiency (Fact Covered) decisions were made by one
annotator, the author. The judge verdicts come from the two models as
described above.

## Licence

Code: MIT (`LICENSE`). Data (questions and gold answers, KG facts, labels,
results, URL lists, prompt and judge texts): CC BY 4.0 (`LICENSE-data`).
KG facts and gold answers are short factual statements taken from the listed
sources (NASA, JPL, IAU, Wikipedia and others), each traceable to its source
URL; no source text is redistributed and the corpus is not included.

## Citation

Estiak, A. (2026). *Evaluation of Structured and Unstructured Evidence
Grounding for Astronomy Question Answering, with a Focus on Temporal
Sensitivity*. MSc thesis, Tampere University.
