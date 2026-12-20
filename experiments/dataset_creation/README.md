# Dataset creation

`build_dataset.py` turns one source dataset into its Task-1 and Task-2 versions. It runs a fixed sequence of stages. Each stage reads the cases written by the stage before it and writes its own, so you can rerun any stage and inspect its output.

## Running

```bash
python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage source
python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage reference --limit 50
python experiments/dataset_creation/build_dataset.py --dataset all --stage corpus
bash scripts/experiments/run_build_dataset_cpu.sh   # on Slurm: edit the settings at its top
```

| Flag | Meaning |
|---|---|
| `--dataset` | a dataset of `registry.DATASETS`, or `all` for each of them in turn |
| `--stage` | one stage, `all`, or a range `from:to` (either end may be empty) |
| `--config` | another config file (default `experiments/configs/build_dataset.yaml`) |
| `--limit N` | at most N input cases per stage (debugging) |

## Stages

| Stage | What it does | LLM | Status |
|---|---|---|---|
| `source` | downloads the release (where it has a hub), fills in what it withholds (WorldReasoner: article text, Polymarket wording), brings it into one format (`cases.jsonl`, `documents.jsonl`) and removes the invalid cases: no question, an answer that does not fit its type, no resolution date, question date after T1, duplicates. A case whose answer the release withholds is kept and marked out of Task 2 (`source/no_answer`) | no | done (all four datasets) |
| `corpus` (1) | builds the merged corpus, one JSONL file of whole documents shared by all datasets (their own documents + forecast-news articles chosen by topic, time and language); records each case's coverage | no | done (not run yet) |
| `reference` (2) | finds ŷ in a dated document available before the outcome, verifies the quote, sets T0, checks y ≠ ŷ | yes | stub |
| `causes` (3) | extracts the causes of y ≠ ŷ from post-T0 material; marks the ones knowable at T0 | yes | stub |
| `relevance` (4) | pools pre-T0 documents by several routes and judges r(d, k) blind; sets G_c | yes | stub |
| `filter` (5) | validity and difficulty rules; to be designed once stages 1 to 4 have produced data | yes | stub |
| `export` | writes `data/<dataset>/task1/` and `task2/` (metadata and rebuild scripts, no copyrighted text) | no | stub |

Each stage's spec is the docstring of its module in `src/dataset_creation/pipeline/`: its steps, its exclusion reasons, its metrics and what its sample shows. A dataset overrides a stage by placing a module of the same name in `src/dataset_creation/datasets/<name>/`; that module can import the shared one and extend it.

### A case never leaves Task 1

Only `source` removes cases: a record that fails its checks is valid for neither task, and goes to `source/removed.jsonl` with the reason. From `corpus` on, a stage writes every case it read. A case that cannot continue to Task 2 gets `task2_excluded = "<stage>/<reason>"` and stays in the file as a Task-1 case. The next stage works on the cases where that field is unset.

### What every stage leaves behind

Everything a stage writes goes to `data_build/<dataset>/`; `data_raw/` is only read.

| File | Content |
|---|---|
| `<stage>/cases.jsonl` | one `Case` per line (`src/dataset_creation/schema.py`) |
| `<stage>/documents.jsonl` | one `Doc` per line, for the stages that write documents (`source`) |
| `source/removed.jsonl` | the cases `source` removed, each with its reason |
| `<stage>/sample.jsonl` | 50 cases the stage worked on, drawn with a fixed seed, to read by hand (`report.sample_size`, `report.seed`) |
| `funnel.json` | per stage: cases in and out, removals by reason, Task-2 cases in and out, exclusions by reason, the stage's metrics and config |

A stage module can define `sample_view(case)` to show only what a reader has to check.

### The unified format (stage `source`)

A case holds the dataset's own fields under our keys, and refers to its documents by id. The document texts are in `documents.jsonl`, each once, because cases share documents.

| Case key | Meaning |
|---|---|
| `case_id`, `dataset`, `split` | `<dataset>/<split>/<source id>` |
| `question`, `background`, `resolution_criteria` | empty when the dataset has none |
| `answer`, `answer_type`, `options` | y; the type is one of `binary`, `mcq`, `entity`, `numeric`, `range`, `timeframe`, `time_series`, `text` |
| `question_start`, `t1` | the dataset's own question date and resolution date |
| `docs` | `{doc_id, role, note}`: the role the dataset gives the document (`outcome`, `supporting`, `distractor`, `unlabelled`) and its own finer label |
| `intermediate` | the dataset's reasoning: causal graphs, events, evidence statements, candidate causes |
| `derived` | the fields we built, which the dataset did not give |
| `meta` | other dataset fields |

| Document key | Meaning |
|---|---|
| `doc_id` | `<dataset>/<local id>` |
| `text`, `title`, `url`, `source` | `text` is empty when the release gives none |
| `published`, `crawled` | dates; availability = the later of the two |
| `synthetic` | generated text, not a real publication |
| `available_by_design` | undated, but the dataset declares it available at forecast time |

The loader does not interpret: it sets no T0 and does not say whether a document is before or after it. The remaining case keys (`t0`, `reference`, `causes`, ...) are filled by later stages.

### The merged corpus

The corpus is one file shared by all datasets, `data_build/corpus/corpus.jsonl`, one row per whole document (no chunking, no index):

| Key | Meaning |
|---|---|
| `id` | `<part>/<local id>`, the id the cases refer to |
| `title`, `content` | `content` is the whole text |
| `date` | availability date = max(published, crawled); `null` when undated |
| `url` | |
| `part` | the dataset, or `forecast_news` |
| `available_by_design` | undated, but the dataset declares it available at forecast time (Dr-CiK) |

It holds every dataset's documents that have text (those without are counted in the funnel), then the selected forecast-news articles. A forecast-news article that duplicates an earlier document (same URL without tracking parameters, else same normalised text) is dropped and its selections point to the kept copy. Two datasets' copies of one article are both kept. An undated document never enters a pre-T0 pool, unless it is `available_by_design`. Next to it, `selected.jsonl` lists the forecast-news documents selected for each case, and `manifest.json` the counts per part, the duplicates and the inputs. Stage `corpus` rebuilds all three whenever an input changed, for all datasets at once, then writes each case's coverage to `meta.coverage`.

forecast-news (31.9M articles) is too large to keep whole, so only a subset enters the corpus. It is chosen **by topic, time and language only** (`src/dataset_creation/corpora/selection.py`), one month at a time: per case whose window `[T1 - corpus.window_before_days, T1 + corpus.window_after_days]` overlaps the month, the `corpus.per_case_per_month` English articles of the month inside its window that best match its question, background and resolution criteria (BM25 built in memory and thrown away; a share of the quota for a month the window only partly covers), plus as many random English articles of the same days as background. English = fastText lid.176 P ≥ `corpus.english_min_prob`; articles under `corpus.min_words` words never enter. It never uses y, y_hat or causes, and it is frozen before stages reference, causes and relevance.

```bash
source scripts/_activate.sh                                   # puts src/ on PYTHONPATH
python -m dataset_creation.corpora.forecast_news days         # the days needed, and what is already here
python -m dataset_creation.corpora.forecast_news download     # to CAF_CORPUS_ROOT/forecast-news/YYYY/MM/DD/ (resumable)
python -m dataset_creation.corpora.forecast_news months       # the months to select from: done / stale / missing
python -m dataset_creation.corpora.forecast_news select --month 2025-03   # one month (pilot)
bash scripts/experiments/run_select_forecast_news.sh          # every month not done: a Slurm array
python experiments/dataset_creation/build_dataset.py --dataset all --stage corpus
```

A month's selection is tied to the cases and options it used: when the cases change (rerun of `source`, e.g. after the WorldReasoner rehydration), `months` shows it as stale and stage `corpus` refuses to build until it is selected again (`corpus.require_full_selection: false` in the config builds from the done months, for a pilot).

## Files

```
data_raw/<dataset>/                       the release's data files; never written by the pipeline
data_build/<dataset>/<stage>/             cases.jsonl, documents.jsonl, sample.jsonl
data_build/<dataset>/funnel.json          counts and metrics of all stages
data_build/corpus/corpus.jsonl            the merged corpus (+ selected.jsonl, manifest.json)
data_build/corpus/selection/forecast_news/ the selected forecast-news articles, one file per month
data/<dataset>/task1/                     queries.jsonl, qrels.txt
data/<dataset>/task2/                     cases.jsonl, qrels_causes.txt (qid cause docid rel), qrels.txt
```

## Adding a source dataset

1. Create `src/dataset_creation/datasets/<name>/source.py` with `INFO`, `download(paths, cfg)` and `load(paths, cfg) -> (list[Case], list[Doc])`.
2. Add `<name>` to `DATASETS` in `src/dataset_creation/registry.py`.
3. Add a section `datasets.<name>` to `experiments/configs/build_dataset.yaml`.
4. Optionally, add checks (a `CHECKS` list in `source.py`) or override a later stage with a module of its name.

## Dataset notes

What each release gives, checked on 2026-12-17. The numbers are in `data_build/<dataset>/funnel.json` under `source.metrics`.

### openforesight

Splits `aljazeera2026Q1` (330, FutureSim's evaluation set), `futureSim2026Q2` (378) and `futureSim2026Q3` (252): 960 cases, 945 documents.

- **Answers are entity strings** (names, places, teams). The deviation is categorical.
- **There is no ŷ.** Stage `reference` has to find an attested expectation, for example a bookmaker favourite.
- **The only document is the source article**, which reports the outcome (role `outcome`). Pre-outcome documents come from forecast-news (HF `shash42/forecast-news`), the corpus FutureSim uses.

### reform

300 finance questions, 4,062 documents. All cases have a question, an answer, a question date and a resolution date.

- **Answers** are a range label against pre-registered boundaries (190) or yes/no (110).
- **Split `test` (100)** has two sets of dated search snippets per question, `e0` and `e1`, collected before the forecast cutoff (role `unlabelled`, note `e0`, `e1` or `e0+e1`).
- **Split `memory` (200)** has a hindsight causal graph per question in `intermediate.graph`. For 95 of them the cited evidence is listed, with title, URL, date and a short summary but no article text.
- **There is no ŷ.** The release's `consensus_snapshot` field is empty for all 300.
- **The resolution document** (an SEC filing or a data page) is named with its URL and has no text (role `outcome`).
- **Text recovery.** Stage `source` recovers the text of the documents named by URL only (`src/dataset_creation/datasets/reform/recover.py`, config `datasets.reform.source.complete`): the 60 SEC filings that resolve questions and the memory split's evidence, 679 documents. It tries our forecast-news download first, then fetches the SEC filing (index page, then primary document; from sec.gov when `CAF_SEC_USER_AGENT` is set in `.env`, else from Wayback) or the page (Wayback captures nearest the publication date, then the live page). Text comes from trafilatura for HTML and pypdf for PDFs. The release has no text hashes, so a page is accepted when it has at least 80 words and 60% of the document title's words appear in its title or opening text. FRED series pages (187) stay without text, and the test split's search snippets stay as they are. Resumable, with a time budget, so run it on `staging`. `python -m dataset_creation.datasets.reform.recover --report` shows the state. `meta.recovery` holds the verdict, method and capture per document.

### worldreasoner

274 questions, 10,977 documents, hindsight events and causal links for every question.

- **The release ships no article text**, only URLs, dates and hashes of the text spans its authors kept. Stage `source` fetches it itself (`src/dataset_creation/datasets/worldreasoner/rehydrate.py`): a lookup in our forecast-news download, then Wayback captures and the live page, keeping a span only when its hash matches; first passes over the supporting articles and the ~10k pool articles, then retry passes over the failed and partly recovered ones (more captures, URL variants). Attempts only add verified spans and resume where the last run stopped; `datasets.worldreasoner.source.complete` in the config sets what runs and the time budget (`max_hours: 24`), after which the stage loads what it has and the funnel says `complete.finished: false` (run the stage again to continue). It needs internet: on Snellius run it on `staging` (`run_build_dataset_cpu.sh` with `PARTITION=staging TIME=26:00:00`). `python -m dataset_creation.datasets.worldreasoner.rehydrate --report` shows the state at any time. As of 2026-12-19, 10,024 of 10,977 articles (91%) have text, 892 of the 973 supporting ones. `meta.rehydration` holds the verdict and coverage per document.
- **88 Polymarket questions ship without question text**, context, criteria or options. Stage `source` fetches the original wording from Polymarket's public API (72 single markets by market id, 16 multi-outcome events by event id); `source` then fills the question, the criteria and the options and marks the case `meta.hydrated_from = "polymarket"`. Without that fetch (no internet), `source` removes them.
- **No question date.** `question_start` is the earliest simulated forecast date before the resolution; two cases have none.
- **Documents of key events are `supporting`** (981 references); the rest of each question's pool is `unlabelled`.
- The release's manifest says `REDUCED_DRAFT_NOT_CLEARED_FOR_PUBLICATION`.

### drcik

279 time-series tasks, 10,342 documents (3,367 `supporting`, 6,975 `distractor`, with the distractor subtype in `note`).

- **No question in words.** It is written from a fixed template (`derived = ["question"]`).
- **The answer is the future series.** It is public for the 199 synthetic tasks (split `dev`) and withheld for the 80 human tasks (split `test`). Those are kept without an answer and marked `task2_excluded = "source/no_answer"`: their documents and roles are usable, but Task 2 needs the outcome.
- **Documents are synthetic and undated**, so they are `available_by_design`. `question_start` is the last timestamp of the history. Dates are shifted by the benchmark (T1 ranges from 1996 to 2040).
- `intermediate.gt_evidence` lists the statements a forecaster has to find.
