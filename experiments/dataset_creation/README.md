# Dataset creation

`build_dataset.py` turns one source dataset into its Task-1 and Task-2 versions. It runs a fixed sequence of stages. Each stage reads the cases written by the stage before it and writes its own, so you can rerun any stage and inspect its output.

## Running

```bash
python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage all
python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage corpus:relevance --limit 20
python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage corpus --set corpus.buffer_days=3
bash scripts/experiments/run_build_dataset_cpu.sh   # on Slurm: edit the settings at its top
```

| Flag | Meaning |
|---|---|
| `--dataset` | a dataset of `registry.DATASETS` |
| `--stage` | one stage, `all`, or a range `from:to` (either end may be empty) |
| `--set key=value` | override a value of `experiments/configs/build_dataset.yaml` (repeatable; YAML-parsed) |
| `--config` | another config file |
| `--limit N` | at most N input cases per stage (debugging) |

## Stages

| # | Stage | What it does | LLM | Status |
|---|---|---|---|---|
| 1 | `source` | downloads the release if missing; maps every record to a `Case` (no filtering) | no | done (openforesight) |
| 2 | `prepare` | rule-based filters: question and answer present, T1 parseable, question date ≤ T1, duplicates | no | done |
| 3 | `reference` | finds ŷ in a dated document available before the outcome, verifies the quote, sets T0, and keeps cases with y ≠ ŷ | yes | stub |
| 4 | `corpus` | builds D_c: availability = max(published, crawled) < T0 − buffer; a leakage judge (0–4) removes pages that reveal the outcome | yes | stub |
| 5 | `causes` | extracts the causes of y ≠ ŷ from post-T0 documents as developments; causes not knowable at T0 become distractors | yes | stub |
| 6 | `relevance` | grades r(d, k) blind with two judges and sets G_c; for Task 1, grades r(d, question) | yes | stub |
| 7 | `leakage` | closed-book outcome and cause probes, plus an entity-masked variant; flags cases and drops none | yes | stub |
| 8 | `export` | writes `data/<dataset>/task1/` and `task2/` (metadata and rebuild scripts, no copyrighted text) | no | stub |

Task 1 needs only stages 1, 2, 4, 6 and 8. A case without a verified ŷ still serves Task 1.

Each stage's spec is the docstring of its module in `src/dataset_creation/pipeline/`. A dataset overrides a stage by placing a module of the same name in `src/dataset_creation/datasets/<name>/`; that module can import the shared one and extend it.

## Files

```
data_raw/<dataset>/download/          the release as downloaded
data_raw/<dataset>/build/<stage>.jsonl    one Case per line (src/dataset_creation/schema.py)
data_raw/<dataset>/build/funnel.json      per stage: n_in, n_out, drops by reason, the stage's config
data/<dataset>/task1/                     queries.jsonl, qrels.txt
data/<dataset>/task2/                     cases.jsonl, qrels_causes.txt (qid cause docid rel), qrels.txt
```

## Adding a source dataset

1. Create `src/dataset_creation/datasets/<name>/source.py` with `INFO`, `download(paths, cfg)` and `load(paths, cfg) -> list[Case]`.
2. Add `<name>` to `DATASETS` in `src/dataset_creation/registry.py`.
3. Add a section `datasets.<name>` to `experiments/configs/build_dataset.yaml`.
4. Optionally, override stages (for example `prepare.py` with extra checks).

## Dataset notes

### openforesight

Default splits: `aljazeera2026Q1` (330 questions, FutureSim's evaluation set), `futureSim2026Q2` (378) and `futureSim2026Q3` (252), 960 cases in total. `prepare` drops none of them. What the release gives us, checked on 2026-12-16:

- **Answers are entity strings** (names, places, teams). The deviation is categorical: the outcome differs from the expected entity.
- **There is no ŷ.** The `reference` stage has to find an attested expectation, for example a bookmaker favourite or a "frontrunner" reported in pre-T0 news. Many questions may have none.
- **The source article reports the outcome.** It is published at or after resolution, so it is kept as a post-T0 document for the `causes` stage and never enters D_c.
- **Most splits have no retrieved context.** Only the `test` split carries retrieved articles in `prompt`. For the 2026 splits, D_c comes from forecast-news (HF `shash42/forecast-news`), the corpus FutureSim uses.
