# Dataset creation

`build_dataset.py` turns the source datasets into their Task-1 and Task-2 versions. It runs a fixed sequence of stages. Each stage reads the cases written by the stage before it and writes its own, so you can rerun any stage and inspect its output. It is the only command, and `scripts/experiments/run_build_dataset.sh` is the only launcher.

## Running

```bash
python experiments/dataset_creation/build_dataset.py --stage questions                                          # the existing datasets
python experiments/dataset_creation/build_dataset.py --stage questions --source polymarket --limit 50   # 50 new questions
python experiments/dataset_creation/build_dataset.py --stage corpus --step collect                              # the news and texts of all cases; again after new questions
python experiments/dataset_creation/build_dataset.py --stage corpus --step index                                # their search index; after every collect
python experiments/dataset_creation/build_dataset.py --stage reference --dataset polymarket                                         # rules only
python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --limit 120 --llm-backend vllm   # the rules, then the LLM for the open cases
python experiments/dataset_creation/build_dataset.py --status

STAGE=questions bash scripts/experiments/run_build_dataset.sh                    # on Slurm
STAGE=questions SOURCE=polymarket LIMIT=50 bash scripts/experiments/run_build_dataset.sh
STAGE=corpus STEP=collect bash scripts/experiments/run_build_dataset.sh
STAGE=corpus STEP=index bash scripts/experiments/run_build_dataset.sh              # a short, small job
STAGE=reference DATASET=worldreasoner bash scripts/experiments/run_build_dataset.sh               # rules only; the other cases wait for the LLM
STAGE=reference DATASET=worldreasoner BACKEND=vllm bash scripts/experiments/run_build_dataset.sh
STAGE=reference DATASET=reform BACKEND=api MODEL=openrouter/<vendor>/<model> bash scripts/experiments/run_build_dataset.sh
```

| Flag | Meaning |
|---|---|
| `--stage` | one stage, `all`, or a range `from:to` (either end may be empty) |
| `--step` | stage `corpus`: run one of its two steps alone, `collect` or `index`. Without it both run, as in a range or `all`. See [The steps of `corpus`](#the-steps-of-corpus) |
| `--source` | stage `questions`: `existing_datasets` (default), taken whole, or `polymarket`, where `--limit N` draws N new questions beside those of the runs before. Run `corpus` and `reference` after it |
| `--dataset` | for the stages per dataset: a dataset of `registry.DATASETS`, or `all` (those with cases). `questions` and `corpus` run on several datasets and refuse the flag. Each dataset has its own setup: its section of the config, and for stage `reference` its rules and what its judge is asked (`datasets/<name>/reference.py`) |
| `--max-causes`, `--max-developments` | stage `causes`: at most so many causes per case, and per passage read (3), and developments per cause (2) |
| `--days-before` | how long before (30 days): T0 is at most so long before the outcome was known, and the corpus of a case is every usable article of so many days before T0 (about 2,500 a day in 2025 and 2026, 5,000 in 2024, 9,000 in 2023). See [Which documents a stage reads](#which-documents-a-stage-reads) |
| `--days-after` | what stage `causes` reads: all documents up to so many days (30) after the outcome was known |
| `--search-space-reduction` | `yes` (default): BM25 ranks the articles of the case's days and the LLM judges the best `--top-k`; `no`: the LLM judges every article of these days, and `corpus` builds no index. See [Which articles the LLM judges](#which-articles-the-llm-judges) |
| `--top-k` | how many articles per search (500): one search per case in `reference` and `causes`, one per target in `relevance` |
| `--human-cases`, `--human-pairs`, `--human-articles` | stage `human`: how many cases, target-document pairs and post-outcome documents people check, per dataset (first run: all, 40, 10). A larger number later adds to the sample; without a number the sample stays as it is |
| `--llm-backend` | `none` (default): no LLM is called; `api`: a hosted model through litellm; `vllm`: the model served on this node's GPUs. With `none`, stage `reference` decides by rule only, prepares what the LLM will read, and leaves those cases as `waiting_for_llm`. A run with an LLM takes these first, then new cases, then those with failed calls (`--limit` counts them all). A case with a day of news that is not stored is not read and goes on waiting. What an LLM found is kept by a later run without one or with another model |
| `--llm-model` | the LLM of the LLM stages, named as its backend names it. Default: `openrouter/qwen/qwen3.8-27b` with `api`, `Qwen/Qwen3.8-27B-FP8` with `vllm` (the same model) |
| `--llm-workers` | LLM calls at once. `0`, the default, sizes them from the vLLM server the run starts: its `max_num_seqs` per copy, times the copies; 16 for an API |
| `--status` | print how far every stage and step is, and run nothing |
| `--config` | another config file (default `experiments/configs/build_dataset.yaml`) |
| `--limit N` | for `questions` from Polymarket: N new questions. For the stages per dataset: the next N cases of the dataset the stage has not done yet, in the order of `questions` (WorldReasoner's first 88 are the Polymarket questions), added to the stage's files in `data_build/<n>_<stage>/<dataset>/`. Without it: all the cases left; `--limit 0`: no new case, the files are written again. The run works on the done cases again with the new ones (their LLM answers come from the cache) and writes the files whole, so they always describe every case done so far. A stage reads only the cases the stage before has finished. To start a stage over, delete its folder of the dataset. `questions` and `corpus` always take every case and refuse `--limit`; so does `human`, also in a range: its first sample would be drawn from those few cases |
| `--quiet` | only the step lines, the result lines, the progress bars (in a Slurm log: one line every 10%, with the counts so far) and the closing table. Without it some steps also print details, such as the months selected or the documents looked up |

The launcher submits itself as a Slurm job. It takes `STAGE`, `DATASET`, `LIMIT`, `QUIET`, `CONFIG`, `MODEL`, `BACKEND`, `WORKERS`, `MAX_CAUSES`, `MAX_DEVELOPMENTS`, `DAYS_BEFORE`, `DAYS_AFTER`, `SEARCH_SPACE_REDUCTION`, `TOP_K`, `HUMAN_CASES`, `HUMAN_PAIRS` and `HUMAN_ARTICLES` from the environment and chooses the partition, time, CPUs, memory and GPUs from the stage. What calls no LLM runs on `staging`, which has internet. With `BACKEND=vllm` the LLM stages run on `gpu_h100` with one GPU and serve the model there; with `BACKEND=api` they run on `staging`. The log is `script_logging/build_<stage>_<jobid>.out`, the vLLM server's `script_logging/vllm_<jobid>.log`.

### The LLMs (`src/generator/`)

One interface, two backends, with the setup of DRA_Uncertainty's `reasoner_component` (without what only its agents use: tool calls, stop patterns, rerankers):

| Part | What it is |
|---|---|
| `base.py` | `BaseGenerator`: `complete`, `complete_with_structured_output` (JSON parsed into a Pydantic model), `disable_thinking`, `cleanup` |
| `factory.py` | `create_generator(model, backend)`; `shared(cfg)` opens the model of the config's `llm` section once per run |
| `providers/api.py`, `routing.py`, `litellm_client.py` | `api`: a hosted model through litellm (keys from the environment or `.env`: `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, ...). Transient errors are retried with backoff; `OPENROUTER_PROVIDER_ORDER` pins the OpenRouter hosts |
| `providers/vllm.py` | `vllm`: the client of a vLLM server; JSON replies are constrained to the schema |
| `vllm_server/registry.py` | one `ServerSpec` per model (weights size, allowed tensor-parallel sizes, `max_num_seqs`, vLLM flags). `llm.vllm` of the config overrides a spec key by key; a model without a spec is served with the config alone |
| `vllm_server/process.py` | starts the server on the job's GPUs for the run and stops it at the end, also on SIGTERM. Tensor parallel is the smallest that holds the weights; the server runs one copy per group of GPUs (data parallel), so `GPUS=2` doubles what it serves at once. A taken port or a GPU without free memory stops the run with the reason |

vLLM is not in this project's venv: the server runs with the Python of DRA_Uncertainty's vLLM venv (`CAF_VLLM_PYTHON`, set by the launcher). To see how a model would be served, or to run its server by hand:

```bash
python -m generator.vllm_server list
python -m generator.vllm_server serve Qwen/Qwen3.8-27B-FP8 --max-model-len 16384 --dry-run
```

A run uses a server already running with `llm.api_base` in the config, or with `CAF_REUSE_VLLM=1` when it is on the run's own port.

**Calls at once** (`--llm-workers`): threads that each wait for one call. `0` is auto: for a server the run started, `max_num_seqs` per copy (fewer, at least 8, when the copy's KV cache, read from the server's log, is under 10,000 tokens for each) times the copies; 16 for an API or a server the run did not start. The number and how it was chosen are in the funnel (`llm.workers`, `llm.workers_chosen`).

Every answer is cached in `data_build/<n>_<stage>/<dataset>/llm_cache.jsonl`, keyed by model, settings (temperature, max_tokens, thinking), step, prompt and schema, so a rerun pays only for what changed, and a `--limit` run pays only for its new cases. A prompt is a folder with `system.txt` and `user.txt` beside the code that asks it: `stages/<stage>/prompts/<step>/`. It can have one file per dataset beside them, with `---section---` blocks that fill `{placeholders}` of `system.txt` or word parts of the user prompt (`pipeline/prompts.py`, `variants`): the judge of stage `reference`.

### The retriever (`src/retriever/`)

The same idea for searching, with the setup of DRA_Uncertainty's `searcher_component` and `data_component/indexing`:

| Part | What it is |
|---|---|
| `base.py` | `BaseRetriever`: `search(query, days, k)` gives (id, score), best first. The days have no default: a search that forgets them fails, instead of returning what was published later |
| `factory.py` | `create_retriever(name, folder)`; the names are in `RETRIEVERS`, so far `bm25` |
| `bm25.py`, `java.py` | BM25 through Anserini, the Java library of Pyserini; neither PyTorch nor FAISS |
| `indexing/bm25_index.py` | builds an index from rows (`id`, `text`, `day`) and adds days to it |

Another retriever is one file here, one in `indexing/` and its name in `factory.py`.

## Stages

| Stage | Runs on | What it does | LLM | Status |
|---|---|---|---|---|
| `questions` | the datasets of one source (`--source`) | retrieves the questions (the releases, or Polymarket's events) and the dated records of what was expected (prices, forecasts), brings everything into one format (`cases.jsonl`, `documents.jsonl`) and labels the cases that clearly cannot be used for Task 2 | no | done |
| `corpus` (1) | all datasets | the news every later stage reads: downloads and stores every usable forecast-news article of the days around the outcome of each question, by date only, and fetches the text a release withholds (step `collect`); adds the articles to the one search index (step `index`) | no | done |
| `reference` (2) | one dataset | finds ŷ, what people expected before the outcome, by rule from dated records (prices, published forecasts, annotations) and for the cases no rule covers by an LLM judge; sets T0; checks y ≠ ŷ. Only a case whose ŷ and T0 are certain goes on | only for the cases no rule covers | steps done; rules and judges dataset by dataset |
| `causes` (3) | one dataset | why y came true: the causes, each quoted from a document published once the outcome was known and labelled by whether it explains y rather than ŷ, and of each the developments that led to it or were an early sign of it (hypothesised) | yes, required | done |
| `relevance` (4) | one dataset | judges, for each target (a cause or a development), the case's own documents and the articles from before T0 that BM25 ranks best for it, blind; sets G_c | yes, required | done |
| `release` (5) | one dataset | the corpus D_c of each case: all its documents from before T0, those `relevance` judged among them | no | done |
| `human` (6) | one dataset | people check a sample of what the LLM steps decided, on a local page (`python -m dataset_creation.stages.human`); reports how far they agree with the LLM and with each other. Changes no label | no | done |

The core of Task 2 are the questions that are markets themselves (`polymarket`, `forecast_dojo`): a market says every day what was expected. The other datasets add other kinds of questions; most of their cases leave Task 2 in `reference`, because only a certain ŷ and T0 count.

`questions` and `corpus` run on several datasets at once because the outside records, the articles and their index are shared. "Corpus" has two meanings: stage `corpus` holds all articles, for every case; the corpus D_c of a case is its part of them, the days before its T0, and stage `release` says which (its days, and what is left out of them). Each stage's spec is the docstring of its package in `src/dataset_creation/stages/`: its steps, its exclusion reasons, its metrics and what its sample shows. The one list of the stages is `STAGE_INFO` in `src/dataset_creation/registry.py`; `--help` prints it.

### Which documents a stage reads

The documents of a case are **one group, chosen by date only**: its own and every usable forecast-news article from K - 2B to K + A (K: the day the outcome was known). `reference`, `causes` and `relevance` take the documents of their days from it in the same way (`shared/pool/documents.py`). No word or topic is asked of a document. Of these the LLM judges the case's own and the best articles of a search ([below](#which-articles-the-llm-judges)). Of the copies of an article one is read. Only `causes` may read what the dataset marks as reporting the outcome. Dr-CiK has its own documents only, each stage by their role.

Two numbers, `--days-before` (B, 30) and `--days-after` (A, 30), hold for every stage. Each is counted from a day of the case (`src/dataset_creation/windows.py`); K is the day the outcome was known:

| Stage | From | To |
|---|---|---|
| `reference`: what the judge reads | K - B | K - `reference.buffer_days` |
| `causes` | K | K + A |
| `relevance`, and so `release` | T0 - B | T0 - `relevance.buffer_days` |

T0 is at most B days before K (else the case leaves Task 2 as `t0_too_early`; Dr-CiK, whose T0 is fixed, is exempt). So whatever T0 turns out to be, nothing outside K - 2B .. K + A is read, and stage `corpus` brings these days before `reference` has run; a day is stored once, for all. K comes from the same rules in both stages (T1, or an earlier day on which a market price settled or a figure was published), and a later stage stops when they differ. The corpus of a case is counted back from T0: a long time between T0 and the outcome does not make it larger. The `manifest.json` of stage `corpus` records both numbers: a later stage that is given a larger one stops, and one that is given a smaller one (a cheap test) says so and goes on.

With 30 days, what was said earlier than that cannot be a ŷ.

### Which articles the LLM judges

A case has some 60,000 to 75,000 articles in the 29 days a stage searches (questions of 2023 and 2024 up to 300,000), too many for one LLM call each. So **for each query, BM25 ranks the articles of the case's days, and the LLM judges the top k** (`--top-k`, 500). The method is the same in the three stages; only the query, the days and the prompt differ:

| Stage | Query | Searches |
|---|---|---|
| `reference` | the question (for the revenue of a company in ReFoRM: as the judge is asked it, which finds twice as many articles on the company); never the outcome | one per case |
| `causes` | the question and the outcome; the question alone when the outcome is "Yes" or "No", which say nothing to BM25. ReFoRM: the figure the question asks for ("What was ...?"; of revenue "<company> quarterly revenue results") | one per case |
| `relevance` | the text of the target | one per target, so each target has its own articles (see `judge.jsonl`) |

- **The case's own documents** are always judged, on top of k. Dr-CiK has no others, so nothing is searched there.
- **The corpus keeps every article of the days.** One that was not judged counts as not relevant, as in TREC. The labels favour BM25: before another retriever is compared with it, judge those of its top results that have no label.
- **The index** is one for all stages and datasets, in `data_build/1_corpus/search_index/`. Step `index` of stage `corpus` adds the days that are not in it yet, so the three stages search the same finished index; a search is limited to the days of the case, so none is needed per case. `--stage corpus --status` says how many days are in it. To build it from the start, delete its folder and run `--stage corpus --step index`; the step does so itself when the index is not what its manifest says. A case whose days are not all indexed is not judged on a part of them: `reference` leaves it waiting, `causes` and `relevance` stop.
- **The rankings** are kept in `search.jsonl` of the stage and used again, because the scores of BM25 change a little when days are added. A larger `--top-k` searches again; a smaller one uses the first of the ranking that is there.
- **Setup** (once): Java 21 (`brew install openjdk@21`; on Snellius the launcher loads the module), `pip install "pyjnius>=1.7.0"` and `pip install --no-deps pyserini==2.5.0`. Of Pyserini only its Lucene library is used, so PyTorch is not needed. Is the setup right? `python -m unittest tests.test_retriever` must skip nothing. Does the finished index work? `python src/retriever/indexing/index_test.py` searches for random articles by their own title. Neither calls an LLM.
- **Code:** indexing and searching are a component of their own, `src/retriever/`, which knows nothing of the pipeline, so that agents can use it too. What belongs to the pipeline is in `shared/search_space/`: `select.py`, which the stages call, and `news_index.py` (the index of the stored articles). BM25's k1 and b are in the config (`search`).

### The datasets' own annotations (leads)

What a dataset annotated is used as **leads** (`src/dataset_creation/shared/leads.py`): pointers, never proof. A ŷ still needs its dated source, a cause its quote, a development its gold document. Each dataset turns its annotations into one form in `datasets/<name>/leads.py`; a dataset without that file has none (OpenForesight, Forecast-Dojo, Polymarket).

| Kind of lead | From | Used by |
|---|---|---|
| `cause` | Dr-CiK: the evidence statements, read together as one passage | `causes`, step select: a cause quoted from them is marked `annotated` and comes first among those with its label (`moved_out`: causes that this puts over `--max-causes`) |
| `event` | WorldReasoner: the events, key or not. ReFoRM, memory questions: the nodes of the graph | `causes`, step link: the events from T0 - `--days-before` to T0 that led to a cause or were an early sign of it become its developments |

- **Developments** then have an origin: `hypothesised` (at most `--max-developments` per cause), `annotated` (no limit) or `both` (the same statement from the two; it is judged once). Report them apart, and average per case first: cases differ much in how many events they have.
- **Cost**: step link is one call per case with events. Each annotated development is then searched for and judged like any other target; `steps.link.relevance_calls_added` in the funnel of `causes` says how many calls that makes, before `relevance` is run.
- **Relevance** judges the same documents in the same way: leads neither choose documents (an annotated development is a target, and so a query) nor reach the judge. Afterwards its funnel compares the labels with the annotations (`against_annotations`): gold documents by the role the dataset gives them, gold distractors, and the grade of an event's own articles. An annotation used as input is no independent check; stage `human` is.
- **Results without the annotations**: leave out the developments with origin `annotated`. Only one thing cannot be undone that way, and the funnel of `causes` counts it: the causes put over the limit (`moved_out`).

Every stage package is built the same way:

| File | Content |
|---|---|
| `__init__.py` | the spec, and the function that runs the steps in order (for a stage per dataset through `run_steps` of `pipeline/runner.py`) |
| `<step>.py` | one module per step; a step of a few lines sits in the module of a neighbour |
| `contract.py` | what a dataset provides for the stage, with the defaults (`questions`, `reference`, `causes`) |
| `report.py` | what the stage prints and writes (step write), its metrics and sample view, and its part of `--status` |

The later stages read the articles through `shared/pool/store.py`. The documents of a case between two days come from `shared/pool/documents.py`, copies once: its own and every article of these days, for `reference`, `causes` and `relevance` alike; `shared/search_space/select.py` chooses those the LLM judges. A stage only names the days and the query. What they have in common is in `pipeline/state.py` (the state the steps hand on, the last step) and `shared/passages.py` (a document, or a part of a long one, as a judge reads it, and what came of it).

### The steps of `questions`

Two parts, **retrieve** and **filter**, for each of the two sources (`registry.SOURCES`). For the existing datasets, steps 1 to 4 below retrieve and step 5 filters. From Polymarket:

| # | Step | What it does | Code (`datasets/polymarket/`) |
|---|---|---|---|
| 1 | retrieve: list | the events that closed in `datasets.polymarket.period` or up to 30 days after it (`CLOSE_LATE`), one file per day of their deadline; a day is asked once | `events.py` |
| 2 | filter: rules | an event stays if one outcome won, its outcomes exclude each other, it was open for more than a week and at least $10,000 were traded. The outcome that won must have a name (not "Other" or "None"). Skipped by kind (`SKIP`: tags, and words of the title): sports (but not decisions off the field: transfers, coaches, retirements, bans, sales; `DECISIONS`, category `sports_decisions`), counts of posts or views, margins and turnout of elections, price levels. These kinds are a cheap first pass; what is left is checked by a person (below). Binary questions stay | `events.py` |
| 3 | filter: draw | N questions whose crowd was wrong for `reference.wrong_days_in_a_row` days in a row, with a wrong favourite of at least 0.60 on the day of T0 (`MIN_FAVOURITE` in `stages/reference/select.py`; T0 is chosen among the days that reach it), traded on at least 7 of the 10 days up to T0 (`ACTIVE_DAYS`), with a name, and not next to the outcome on a scale ("1.00-1.04" when it became "1.05-1.09", July 7 when it was July 9: `outcomes.py`); in turns from the category with fewest so far; kinds of question not used yet come first. Not an event that is a case of Forecast-Dojo or WorldReasoner, or matched to a question of an existing dataset (market matches, also unconfirmed ones): it stops when the existing datasets have no cases here yet. Fetches the daily prices of the events it looks at | `draw.py`, `outcomes.py` |
| 4 | filter: check | step 5 below, and the questions a person left out or has not looked at yet | `stages/questions/check.py` |
| 5 | write | step 6 below | `stages/questions/report.py` |

After steps 2 and 3 the run prints what is left after each rule, and `funnel.json` keeps it (`metrics.events.funnel`, `metrics.draw.funnel`). The second table is over every event whose prices are known, not only those of the run.

**The questions are selected using the outcome**: only those the crowd got wrong are drawn, and a person sees y when checking them. That is what Task 2 needs, but the set is no random sample of Polymarket: it cannot say how often the crowd is wrong. Most binary questions in it ended in Yes, something that was not expected and happened.

#### The check by hand

The rules cannot say whether a miss can be explained, so a person does. Every drawn question is added to `src/dataset_creation/annotations/questions/question_checks/polymarket.yaml` and is out of Task 2 (`not_checked_yet`) until it is decided:

| Key | Question | Left out when |
|---|---|---|
| `explainable` | could a specific event, decision or development explain why it became y and not y_hat? | `false` (`not_explainable`) |
| `same_event` | only on questions that look like an earlier one (`same_event_as`): is it about the same real event? | `true` (`same_event_as_another`) |

1. Draw: `--stage questions --source polymarket --limit 50`.
2. Set `explainable` (and `same_event` where it is there) to `true` or `false` in the file.
3. Optional, the LLM check: `python -m dataset_creation.stages.questions.explainable ask --llm-model <model>` asks an LLM the first question for those already decided, one short call each, and prints how often it agrees; `compare` prints it again. Its answers (`llm`, `llm_why`) decide nothing. When it agrees well enough, `ask --all` gives suggestions for new questions.
4. Run stage `questions` again with `--limit 0`, then `reference`.

`questions.unchecked: true` in the config uses the questions nobody has decided yet too, for a trial only. The code: `shared/question_checks.py`, `stages/questions/explainable.py`.

The existing datasets: each step runs over every dataset before the next begins, and skips what is already done.

| # | Step | What it does | Code |
|---|---|---|---|
| 1 | download | each release into `data_raw/<dataset>/` (ReFoRM is placed by hand) | `download` of `stages/questions/load.py` and of `datasets/<name>/questions.py` |
| 2 | load | each release as it is, in our format | `stages/questions/load.py`; `load` of `datasets/<name>/questions.py` |
| 3 | complete | what a release withholds of its questions, then put into the loaded cases: WorldReasoner, the wording and the daily prices of its Polymarket questions; Forecast-Dojo, the daily prices of its events; Dr-CiK, a date for every document, nothing fetched. The text of documents: step texts of `corpus` | `stages/questions/complete.py`, `datasets/<name>/complete.py`, `external/recovery/step.py` |
| 4 | expectations | what people expected, from public records, once: the prices of the matched Polymarket events, Kalshi's monthly markets, the EIA's Short-Term Energy Outlook, the Cleveland Fed's nowcast; for the rules of stage `reference` | `stages/questions/external.py`, `external/expectations/` |
| 5 | check | marks what clearly cannot be used for Task 2 (`status` and `reason`, see [below](#a-case-never-leaves-task-1)). No use for Task 1 either: no question or one whose answer does not fit its type, no resolution date, a question date after T1 (all `bad_question`), no answer (`no_answer`), a duplicate (`duplicate`: same question, answer and T1). Still a Task-1 case: a market whose crowd was never clearly wrong (`expectation_right`, `no_expectation`). No case is deleted | `stages/questions/check.py` |
| 6 | write | cases, documents, sample, funnel | `stages/questions/report.py` |

A run prints one block per step, one line per dataset, and a closing table:

```
12:38:06 questions 3/6 retrieve: complete
12:38:06   openforesight  nothing to complete
12:38:06   worldreasoner  88 Polymarket questions worded, 75 with daily prices, ...
12:38:06   drcik          10,342 documents dated: ...
```

- **Internet.** Steps 1, 3 and 4 need it. A service that does not answer is said, and the stage still writes what it has.
- **Time budget and resuming.** Step 3 saves every result as it comes and has one time budget for all datasets: `questions.max_hours` of the config, and inside a Slurm job never more than the job's time left minus `questions.reserve_minutes` (30). When it runs out, the line says `NOT finished` and the funnel has `complete.finished: false`: run the stage again to continue.
- **Failures.** A dataset that fails a step is reported and left out of the following steps. The others go on, and the run ends with an error. The stages per dataset do the same per stage; only a model that does not open or no longer answers ends the run at once.
- **While it runs.** `build_dataset.py --status` reads the files on disk and shows how far step 3 is.

### The steps of `corpus`

Two steps, which need different things. `--step` runs one alone; without it both run, `collect` first.

| `--step` | What it does | Needs |
|---|---|---|
| `collect` | brings the news and the texts of all cases, in the five parts below, and writes `1_corpus/` | internet; can take hours |
| `index` | adds every stored day that is not in it yet, whichever run stored it, to the BM25 index, `data_build/1_corpus/search_index/` ([which articles the LLM judges](#which-articles-the-llm-judges)); writes nothing else (`shared/search_space/news_index.py`, `src/retriever/`) | Java 21, no internet; takes minutes |

Run `index` after every `collect`: alone, `collect` ends with the number of stored days that are not indexed yet. `index` does not use `--days-before` and `--days-after`, and is not run with `--search-space-reduction no`.

The parts of `collect`:

| # | Part | What it does | Code |
|---|---|---|---|
| 1 | days | per case, the day K its outcome became known, by the rules of `reference` (no LLM), and the days it can read: K - 2B .. K + A | `stages/corpus/build.py` |
| 2 | download | the forecast-news days of the cases, once for all datasets. A case leaves Task 2 when the repository has no day at all before its outcome, or none after it (`outside_news`, in `corpus.jsonl`) | `external/forecast_news.py`; `mark_outside` of `stages/corpus/build.py` |
| 3 | store | stores the usable articles of these days, `news.workers` days at once, in `data_build/1_corpus/news/`; a day stored before is not read again | `external/news.py`, `stages/corpus/build.py` |
| 4 | texts | the text of the own documents a release names by URL only (WorldReasoner, ReFoRM), of those a stage can read: looked up in the news days that are here, then fetched from the web and verified. A document that is undated or from outside the days of its cases is never read, so it is not fetched, unless it reports the outcome. What was recovered is in `data_raw/<dataset>/recovered/`; the documents, with their text, in `1_corpus/<dataset>/documents.jsonl`, which the later stages read over those of `questions` | `stages/corpus/texts.py`, `datasets/<name>/texts.py`, `external/recovery/` |
| 5 | coverage | per case, K and how many documents its days have, before and after the outcome: own, articles (copies counted), missing forecast-news days (`1_corpus/<dataset>/corpus.jsonl`); then the manifest | `stages/corpus/coverage.py`, `stages/corpus/build.py` |

**There is no topic filter here.** Stage `corpus` stores by date only, and the search comes later, in the stages with an LLM. So a case has every usable article of its days: with 30 days some 60,000 to 75,000 in 2025 and 2026, more before (without a gap in the download). Usable means English (fastText lid.176 P ≥ `news.english_min_prob`) and at least `news.min_words` words. A dataset with `news.use: false` has its own documents only: Dr-CiK, whose world is synthetic. Its corpora are much smaller, so report results per dataset.

It takes every case on the way to Task 2, before there is a T0: that costs some news days of cases `reference` then takes out, but no LLM call. Run it again after new questions (a later stage stops when `corpus` ran for other cases of its dataset), and after a market match was confirmed, which can move K. What `reference` decides does not make it old.

- **Internet.** Parts 2 and 4 need it (on Snellius: `staging`). Without huggingface.co no news is fetched, without the Wayback Machine part 4 runs only its lookup in the news. `collect` says so, goes on with what is here and reports the missing days: run it again. When the Wayback Machine stops answering during part 4, the part ends after a few minutes for all datasets, and the pages it was on do not count as tried: the next run takes them again. Too many requests can get our address blocked, so part 4 sends it at most one request per second (`interval`) and one search of its index per 3 seconds (`index_interval`). On an HTTP 429 (too many requests) all workers pause for at least a minute, or as long as it asks; each 429 is printed, and the funnel counts them (`too_many_requests`). After five in a row the part ends in the same way.
- **Time budget and resuming.** Part 4 saves every result as it comes and has one time budget for all datasets: `corpus.max_hours` of the config, and inside a Slurm job never more than the job's time left minus `corpus.reserve_minutes` (360). When it runs out, the line says `NOT finished` and the funnel has `texts.finished: false`: run `collect` again to continue. An article already being fetched is finished first.
- **Retries.** A retry pass redoes the failed documents. A WorldReasoner article recovered only in part (under `partial_below` % of its text) is retried `partial_retries` times (1): such retries cost as much as any other and almost never add text.
- **Version.** `manifest.json` has a `version` per dataset (`datasets`), a hash of what its cases read: its documents, and the days of its cases with the articles they have. The stages after `corpus`, except `human`, record the version they used in their funnel (`pool_version`). When a dataset's part changes, the stage names those that worked on the old version, and `--status` marks them `CHANGED: run again`; their LLM calls on unchanged documents come from the cache.

### The steps of `reference`

Every dataset goes through the same steps. Rules come first; an LLM judge is the second choice, for the cases the rules leave open; it adds a few cases to those of the markets. The options are `reference` of the config.

| # | Step | What it does | Code |
|---|---|---|---|
| 1 | prepare | the cases (those done and, with `--limit N`, the next N; the same ones for both parts) and y in the form ŷ is compared in | `stages/reference/prepare.py` |
| 2 | rules | no LLM: the dataset's gold fields, prices and annotations, and the public records of what was expected (`external/expectations/`). Each case is **found** (with dated expectations), **impossible** (with a reason) or **open**. Only an open case needs an LLM (of Dr-CiK also a found one: most distractors must agree) | `stages/reference/prepare.py`; `rules` of `datasets/<name>/reference.py` |
| 3 | documents | no LLM; only for the cases that need one: the news of the days the judge reads and the text of their own documents, should stage `corpus` have missed some. Normally there is nothing to do, and no internet is needed | `stages/reference/documents.py`, `external/news.py` |
| 4 | passages | no LLM: what the judge will read of each case (its own documents and the top k of the search), and how many calls that makes at most | `stages/reference/judge.py` |
| 5 | judge | one task for every dataset. An LLM reads one passage at a time and grades, from 0 to 3, how far it says what the outcome is expected to be, without seeing y. Only a 3 counts: an expectation many share, not the opinion of one person or firm (except in Dr-CiK). An open case becomes **found** or stays **open** (see below) | `stages/reference/judge.py`, `prompts/judge/`; `judge_question`, `judge_value` of `datasets/<name>/reference.py` |
| 6 | select | T0 and ŷ, the same way for every source (see below) | `stages/reference/select.py` |
| 7 | check | y ≠ ŷ, ŷ prevailed at T0, T0 is before the outcome was known | `stages/reference/check.py` |
| 8 | confirm | a ŷ the judge found counts once a person has confirmed it (see below; not for Dr-CiK) | `stages/reference/confirm.py` |
| 9 | write | `reference.jsonl` (the kept cases), `excluded.jsonl` and `pending.jsonl` (the others, with the reason), `judge.jsonl` when an LLM read cases (one row per case it read: what it said), the funnel (counts); see the files below | `stages/reference/report.py` |

#### One chain, one decision

What was expected is put into one form, whatever its source: a **chain** with, for every calendar day, the favourite answer, its share and the share of y. Only building it depends on the source:

| Source (`kind` of ŷ) | Share of an answer | A day without anything new |
|---|---|---|
| `market` | its price | the last price |
| `forecast`: a published forecast, a nowcast | its probability, else 1; one record is enough | the last record |
| `statement`: the judge's statements, one per document | how many of the documents of the last `view_days` (30) say it; at least two different documents (`MIN_DOCUMENTS`; copies count as one) | the documents of the last `view_days` |

A price or a record also holds for at most `view_days`. A favourite has a share above 0.5. Of numbers and dates it is the median, and its share is that of the documents that miss y on the same side.

The **decision** is the same for all: T0 is a day on which the favourite was wrong, for `wrong_days_in_a_row` (3) days up to it, with a share of at least 0.60 (`MIN_FAVOURITE`), and at most `--days-before` days before the outcome was known. Of these, the day y had its lowest share; of equal ones the day with the newest source, and the first one this source holds for (with a price a day: the latest of them). So an old forecast is not taken for what people expected weeks later, when the outcome could be seen coming. ŷ is the favourite of that day; its source is the newest one that states it, which can be from some days before T0. Dr-CiK's T0 is fixed: the days in a row do not apply there, the 0.60 and the two documents do.

A share of documents is not a probability: 0.75 means that three of four documents say it. Report the kinds apart (`kind` in `result` of the funnel).

#### Confirming what the judge found

A market's price is a record; what the judge read in an article is a reading, so a person looks at it. Step confirm writes each such case to `src/dataset_creation/annotations/reference/y_hat_checks/<dataset>.yaml`, with ŷ, T0, how many documents state it, and of the newest of them the judge's reason and the passage it read. Set `confirmed: true` or `false` and run the stage again (the judge's answers come from the cache). Until then the case is out of Task 2 as `y_hat_not_confirmed`; one that is `false`, as `y_hat_rejected`. When ŷ, T0 or that document changes, it is asked again. `reference.unconfirmed_y_hat: true` uses the unconfirmed ones too, for a trial.

#### The judge

The judge never looks for ŷ and never picks T0. It gets one passage of a case and one question, and grades how far the passage says what the outcome is expected to be:

| Grade | The passage |
|---|---|
| 3 | gives a shared expectation of the outcome (of most people, a market, experts or the organisation responsible), for the exact event, quantity and period asked about |
| 2 | is about the outcome, but gives no shared expectation of it: a hint, the opinion of one person or firm, or a report that it has already happened |
| 1 | is about the subject, but not about the outcome asked about |
| 0 | is about another subject |

The scale is adapted from [UMBRELA](https://arxiv.org/abs/2406.06519) (TREC RAG 2024). Grade 3 follows the attribution principle of the [TREC RAG support evaluation](https://arxiv.org/abs/2504.15205): the passage itself must say it. Putting what it says in the answer form is allowed. **Only a 3 can become ŷ.** The other grades are recorded; an open case whose best passage is a 2 is counted as a near miss.

- **Input**, the same for every dataset (`prompts/judge/user.txt`): the question, the form of the answer, and the passage with its title and publication date (no date in a dataset that fixes T0: Dr-CiK). It is not given y, the dataset's reasoning or the outcome documents.
- **Output**, kept short: `reason` (one sentence, first; only to read, no step uses it), `grade` and, of a 3 only, `value` (the expected answer, in the answer form; a number, a date or a name as the passage writes it). There is no quote, so nothing checks by code that the passage says it: the two documents a ŷ needs and the person who confirms it do.
- **Per dataset** (`prompts/judge/<dataset>.txt`): the wording of the question (`---question---`, or `---question_<kind>---` when the dataset has several kinds), the answer form (`---answer...---`, else `answer_forms.txt` by answer type), a rule of its own only for a choice the model cannot know (Dr-CiK: an expectation counts whoever holds it; a cause, a part, the present state or a general outlook of the series is not enough for a 3; the direction is that of the whole series, and staying at the level just before the window is "stable"), and two examples on one question: a 3, and a 1 that gives an expectation of the wrong thing (another event or period). The annotations make the question specific (`judge_question`; ReFoRM: the company and the quarter, the series and the month; Dr-CiK: the series, the entity and the window). They choose no documents.
- **A passage** is a document of the case, its own or an article, dated in the days the judge reads: all of them. The whole text is read; one of more than 12,000 characters in parts, split between paragraphs (`shared/passages.py`). Of the copies of one article the earliest is read.
- **After the answer**, without an LLM: only a grade 3 is used. `judge_value` puts the value in the question's form (ReFoRM: a dollar figure or a percentage becomes the question's option); one that is missing or cannot be put in it ("spring 2025" for a day) is dropped (`value_not_usable`). A document has one say, whatever its parts say (`same_document`). The statements then go to step select like any other expectation. The judge does not move the day the outcome was known: when that day is too late, the person who confirms ŷ has to see it.

- **The cases the rules found** are read only in Dr-CiK, where the judge's statements must give the ŷ of the rules too: the rules keep ŷ and T0, and the judge's statements are recorded (`judge.jsonl`). This is the measure of the judge. For every such case, with a T0 or not, step select records whether the judge's statements give the expectation of the rules at the fixed T0 (`vs_rules`: `agree`, `disagree`, or `no_view` when they have no favourite). A passage whose call failed counts as not read: the case records how many (`failed`), and one still open is pending as `judge_failed` when more than 5% of its passages were not read (`MAX_UNREAD`). With fewer it is decided without them, and a later run with the same model asks for them again. After 20 failed calls in a row the run stops and writes nothing.

Files, in `data_build/2_reference/<dataset>/`:

Each thing is written once.

| File | One per | Content |
|---|---|---|
| `reference.jsonl` | kept case (a row) | what the stage decided: `outcome_known_date` (the day the outcome became known: T1, or before it), `t0`, `y_hat` and `llm` (the model that worked on the case). `y_hat` has `value`, `kind` (`market`, `forecast` or `statement`), `doc_id`, `support` (the price, or the share of the documents; none for a forecast without a probability) and `statements` (how many documents say it; only of statements). What is empty is not written, nor what the case already holds (`0_questions/<dataset>/cases.jsonl`): `y` is there only when the form ŷ is compared in is not the case's `answer` (Dr-CiK: a direction), `date` of `y_hat` only when it is not T0, and `quote` only for a record whose numbers are not in the case (not for Polymarket and Forecast-Dojo, whose prices are there, nor when the judge found ŷ) |
| `excluded.jsonl` | case that is out for good (a row); no file when there is none | `reason` (see below), `outcome_known_date` and, when there are any, the other fields of `reference.jsonl` |
| `pending.jsonl` | case that waits for an LLM or a person (a row); no file when there is none | the same |
| `judge.jsonl` | case an LLM read (a row); no file when it read none | what the LLM said: `grades` (the case's documents by their best grade), `failed` (passages not read), `passages`, those with a grade of 2 or 3, by date: `place` (the document, and which part of a long one), `grade`, the judge's `reason` and, of a 3, `value`, `value_used` (its form in the question, when that is another one) and `used` (what came of it: `statement`, `value_not_usable`, `same_document`); for a case of the rules `vs_rules`; `exact_reason` when the saved reason stands for several. The texts are not repeated: they are in the documents and the articles, and for a ŷ a person confirms in `y_hat_checks` |
| `funnel.json` | | `run` (when, the input, the progress), `cases` and `task2` (in, out, pending and excluded by reason), `steps` (the counts of the steps that took cases out, by the exact reason, or read them with an LLM), `result` (the cases with a ŷ: by kind, days from T0 to T1, support), `llm` (calls and tokens), `config` |
| `llm_cache.jsonl` | LLM call (a row) | the cache of the calls, so that a rerun pays for nothing twice; not a result |

The log has the counts of every step, one per line. What happened to one case is not printed; it is in its rows.

The stages after `reference` read the cases of `questions` with these rows laid over them (`apply` of `stages/reference/report.py`).

A case that is not kept has one of these reasons. The exact reason is in the counts of the steps and, for a case an LLM read, in `judge.jsonl`.

| Status | Reason (`reference/...`) | Exact reasons it stands for |
|---|---|---|
| `pending` | `waiting_for_llm` | no rule covers the case, and no LLM has worked on it yet, or not all of its news is stored |
| `pending` | `judge_failed` | nothing found, and calls on more than 5% of its passages failed: run again |
| `pending` | `y_hat_not_confirmed` | a person has not looked at the ŷ yet |
| `excluded` | `expectation_right` | `expectation_right_throughout` |
| `excluded` | `no_expectation` | `open` (no rule covers the case, and the judge found nothing), `no_market_prices`, `no_daily_prices`, `market_opened_too_late`, `no_valid_t0`, `too_few_documents` (never two documents that say what was expected), `no_prevailing_view`, `weak_favourite` (the wrong favourite never reached 0.60 on a day that can be T0), `no_majority_view` (Dr-CiK) |
| `excluded` | `not_comparable` | `answer_not_comparable`, `value_not_comparable`, `name_unclear`, `several_answers`, `answer_not_in_market`, `answer_disagrees_with_market`, `conversion_does_not_give_y` |
| `excluded` | `wrong_too_briefly`, `t0_too_early`, `y_hat_rejected` | the same |

Step check works by the same rules as step select. A case that breaks one there is an error in the code: the run of the dataset stops and names the case.

How strong the expectation was is recorded (`support`).

Between the steps a case travels as a `Work` record (`stages/reference/work.py`). What a dataset can define is in `stages/reference/contract.py`. So far:

| Dataset | Rules | Judge |
|---|---|---|
| polymarket, forecast_dojo | every case, from the market's daily prices | none |
| worldreasoner | the 88 Polymarket questions, from their daily prices; the news questions a Polymarket event also asked, by the match file | the case's question |
| reform | the families with a published expectation: Kalshi's traders, the EIA, the Cleveland Fed | the question worded with the company and quarter, or the series and month |
| openforesight | the questions a Polymarket event also asked, by the match file | the case's question |
| drcik | a forecast sentence about the series in its distractor documents | the direction of the series, read in all its distractor documents |

**Market matches.** `src/dataset_creation/annotations/reference/market_matches/<dataset>.yaml` says which Polymarket event is about which question and how its outcomes give the question's options. A match is used once someone set `confirmed: true` (`false`: a wrong match, never proposed again; `null`: not looked at). `suggested` and `why` are a proposal for it, with its reason; `accept` below takes over the proposals of all that are still `null`. `reference.unconfirmed_matches: true` uses the unconfirmed ones too, for a trial. The y of the case only rejects events that ended otherwise; whether the market was wrong plays no part in the matching. A day has a favourite only when it is certain: prices of excluding outcomes that add up to more than 1.5 are placeholders of a market nobody trades yet, and outcomes without a price yet must not be able to hide a higher one (`stages/reference/markets.py`).

```bash
python -m dataset_creation.stages.questions.match_markets propose --dataset openforesight   # look for matches (internet)
python -m dataset_creation.stages.questions.match_markets review --dataset openforesight    # print them
python -m dataset_creation.stages.questions.match_markets accept --dataset openforesight    # set confirmed as suggested
python -m dataset_creation.stages.questions.match_markets fetch                             # what is missing (also step 5 of questions)
```


- **worldreasoner**: the expectation of a day is the market's favourite at its price (step complete of `questions` fetches the prices). In a cumulative market ("by <date>", "at least <x>") it is the midpoint: the narrowest option priced above 0.5, or none of them ("below 70%"); it is wrong when the range it stands for leaves out y. Impossible: `no_market_prices`; `several_answers` (several options won and are not such a ladder: "what will pass?"); `market_opened_too_late` (no price up to `min_gap_days` before the outcome was known); `answer_disagrees_with_market` (the closing favourite is not y). T0 is then the wrong day with y's price lowest. The gold key events (`intermediate.events`) are reported against T0, not used to place it: they are often the outcome itself. WorldReasoner's question date does not bound T0.
- **reform**: what is expected is put in the question's options with the release's own numbers (`datasets/reform/reference.py`). CPI, core CPI, payrolls, unemployment, Fed funds, gasoline: the probability of each option from Kalshi's ladder of "above x" markets. PCE prices: the Cleveland Fed's daily nowcast. WTI, Brent, natural gas, diesel (and gasoline without a usable market): the EIA's forecast of the month's averages; the questions compare month ends, taken as the mean of two monthly averages, which is approximate. So the conversion is tried on the averages as they turned out (the EIA issue two months on, fetched by step expectations of `questions`): when that does not give y, the expectation cannot be compared with y and the case is impossible (`conversion_does_not_give_y`); without that issue it is used unchecked (`conversion_checked: false`). `answer_disagrees_with_market`: the figure as first published gives another option than y (payrolls are revised later). The other families are open. T1 is up to weeks after the figure came out, so `known` is the day of the results for revenue (`src/dataset_creation/annotations/reference/earnings_dates/reform.yaml`, from SEC 8-K filings), the end of the month for prices and other daily or weekly series, and for a monthly statistic the day its market or nowcast shows it, else the earliest day it usually comes out.
- **drcik**: only its own documents; T0 fixed at the forecast date (the end of the history); y as a direction, the mean over the forecast window against the level just before it, the mean of the last 30 values of a daily or slower series and of the last 24 of a faster one (`increase`, `stable`, `decrease`; `ts_band_std` standard deviations of the history). Most documents that state a forecast are distractors written to mislead, so report Dr-CiK apart. The rules accept a sentence "<the series> is expected to / will <go up, go down, stay flat>" without a condition, a part of the period or a level that says no direction; when the sentences disagree the case is open. They miss a forecast worded otherwise, so when the judge ran, its statements must give the same ŷ, by the measure of every ŷ of the judge (a share of 0.60, two documents), else the case is excluded (`no_majority_view`); the votes are in `judge.votes`, and `vs_rules` is the measure of the judge.

### The steps of `causes`

The stage works on the cases with a ŷ and writes two levels:

- A **cause** happened or held in the world, and a document published once the outcome was known gives it as a reason for y. Whether it also explains the deviation, y rather than ŷ, is a label. It may date from after T0. Every cause has a quote that code finds in the document; an LLM never makes one up.
- A **development** came before the cause and led to it or was an early sign of it. An LLM proposes it (`hypothesised`), so it may be untrue, and it counts only once a document from before T0 reports it.

What stage `relevance` looks for before T0 are the **targets** of a case: its causes and their developments. When a cause happened is not asked: a document from before T0 that reports it shows that it was there. A cause or development whose own text names a day after T0 is marked (`after_t0`) and is not a target; one about a plan or a forecast may name a later day (`dates.py`).

| # | Step | What it does | Code (`stages/causes/`) |
|---|---|---|---|
| 1 | prepare | how the miss is worded, and the passages to read: the case's own documents and the top k articles for the query of the case, from the day the outcome was known to `--days-after` later | `prepare.py` |
| 2 | extract | prompt 1, one call per passage: how far does it say why the outcome came about, from 0 to 3? Only a 3 gives causes, each with its quote. It sees neither ŷ (step select does) nor the passage's date. Code checks every quote | `cause_extraction.py` |
| 3 | select | prompt 2, one call per case (one with more than 40 statements has them put together in batches first; the last call gets at most 40: the annotated ones, then those of the most documents. The others are saved as `over_limit`): puts the causes that say the same together and labels each group: does it explain the deviation, y rather than ŷ (`explains_deviation`)? A "no" is kept, after those with a "yes"; whether such causes count is decided at the end. One the answer leaves out becomes a cause of its own, last and without a label. It words no cause: code copies the most specific statement of the group | `cause_selection.py` |
| 4 | develop | prompt 3, one call per case: proposes the developments of each cause (`hypothesised`): what led to it or was an early sign of it. It sees neither ŷ nor T0, and of each cause at most 5 quotes (also in step link; all are saved) | `development_proposal.py` |
| 5 | link | prompt 4, one call per case that has annotated events: which of the dataset's events are a development of which cause (`annotated`), or of none | `event_link.py` |
| 6 | write | the files below | `report.py` |

`--max-causes` (default 3) is the limit per passage in prompt 1 and per case in step select; another value asks every passage again. `--max-developments` (per cause, default 2) does not touch prompt 1.

A case leaves Task 2 as `no_outcome_passage` or `no_stated_cause`; as `judge_failed` (run again) when it would leave for one of these and the calls on more than 5% of its passages failed, or when the call of step select failed. A case with nothing to look for before T0 (every cause names a day after T0 and none has a development) stays. The strict subset are the cases with a gold document for a cause itself (`by` is `cause` in `info.causes` of stage `relevance`). The stage does not run with `--llm-backend none`.

Files, in `data_build/3_causes/<dataset>/`, as in `reference`: `causes.jsonl` (the kept cases: `causes` with their evidence and developments), `excluded.jsonl` and `pending.jsonl` (the others, with the reason), `judge.jsonl` (what the LLM said of a case: its passages by grade, those with a 2 or 3 with the reason, every statement found and what became of it), `funnel.json` and `llm_cache.jsonl`.

### The steps of `relevance`

| # | Step | What it does | Code (`stages/relevance/`) |
|---|---|---|---|
| 1 | prepare | the documents of the case (`shared/pool/documents.py`): its own and every usable article, dated from T0 - `--days-before` to T0 - `buffer_days`. Of the articles, per target the top k for its text; never those the dataset marks as reporting the outcome. Copies (same title and text) are judged once; the copies of a gold document are listed in `copies` of the row and are not in the corpus. Which documents were judged for which target is in `judge.jsonl`. Dr-CiK: the case's own documents only, whatever their dates | `prepare.py` |
| 2 | judge | prompt 5, one call per target and document (a long one: per part; the best grade counts), graded 0 to 3. Only a 3 whose quote is in the text makes a gold document. The judge sees the question, the target (each cause and each development is given to it as a "statement") and the document; not y, ŷ or any date, nor whether the target is a cause or a development. It answers with the grade alone, and the quote with a 3 | `judge.py` |
| 3 | write | `relevance.jsonl`, `excluded.jsonl`, `pending.jsonl`, `judge.jsonl` (per target its documents by grade, those with a 2 or 3 with the quote), `funnel.json` | `report.py` |

A development without a gold document is dropped. A case without any gold document stays, with a label: `info.pre_t0` of its row is `gold`, `no_gold_passage` or `no_target`. `info.causes` labels each cause the same way (also `no_document` and `judge_failed`), with what its evidence reports (`by`: the `cause` itself, or only a `hypothesised` development) or the best grade reached; `info.coverage` says whether `all`, `some` or `none` of the causes have evidence (`unsettled`: too many calls failed to say). The counts are in `result` of funnel.json; whether cases without evidence stay is decided from them. Dropping such cases would leave the misses that could be seen coming; whether they belong in Task 2 is decided at the end, from their numbers. Only a case on which the calls of more than 5% of its pairs (a target and a document) failed leaves, as `judge_failed` (run again), with gold documents or without; a cause without a gold document gets that label by the same rule. Of the other cases a document whose call failed counts as not judged. A gold document of a development says that the development was true, not that it led to the cause; funnel.json counts causes and developments apart. 

**The number of calls.** At most k plus the case's own documents, per target here and per case in `reference` and `causes`; a long document is read in parts, one call each. Nothing stops a large run: look at the number of passages first (`reference` prints it with `--llm-backend none`).

**The prompts of all stages** have one structure, described in `pipeline/prompts.py`. A *passage judge* reads one passage, grades it 0 to 3 and quotes it (that of `reference` gives the expected answer instead); a *statement step* works on such statements by their ids. The sections are Task, Grades or Definitions, Rules, Output, Examples. The prompt of `relevance`, asked most often, asks for no reason.

### The steps of `release`

| # | Step | What it does | Code |
|---|---|---|---|
| 1 | collect | per case, all its documents of the days `relevance` worked on, copies once; checks that those judged (from `judge.jsonl` of `relevance`) are among them, and the gold ones among those judged | `stages/release/collect.py` |
| 2 | write | `release.jsonl` (per case which documents are in its corpus), `documents.jsonl` (the dataset's own documents of all corpora, in the row format of an article; no file when there is none), `funnel.json` | `stages/release/report.py` |

The articles are not copied: they stay in `data_build/1_corpus/news/`, each once for all cases. A row of `release.jsonl` has the `days` of the case, and every article of these days is in its corpus except those in `left_out` (copies); `articles` is how many that are. Beside them `own`, `gold` and `judged`, the ids of these documents. `stages/release/read.py` puts the whole corpus of a case together, with the texts. To give the dataset to others, the store goes with it.

A case is searched in its own corpus only: a document of another case has no label for it and may be from after its T0. The articles from after the outcome, which `causes` read, are never in it, and of the copies of a document one is kept. The stage takes no case out: one on which too many calls of `relevance` failed waits there. A case without a target has a corpus of which nothing was judged. Cases that are in Task 1 only have no corpus yet; that is to be decided with `export`.

### The steps of `human`

| # | Step | What it does | Code (`stages/human/`) |
|---|---|---|---|
| 1 | sample | draws the items once and keeps them: pairs of a target and a document from before T0, and documents from after the outcome, in equal numbers per LLM grade; cases at random | `sample.py` |
| 2 | write | the sample; from the answers so far `report.md` (all datasets; Dr-CiK only in a section of its own, since its causes and gold documents come from the same documents) and `disagreements.jsonl` | `report.py`, `agreement.py` |

```bash
python experiments/dataset_creation/build_dataset.py --stage human --human-pairs 40 --human-articles 10   # 1. draw the sample
python -m dataset_creation.stages.human                                                              # 2. people answer, in the browser
python experiments/dataset_creation/build_dataset.py --stage human                                        # 3. write data_build/6_human/report.md
```

The page runs on your own computer only (127.0.0.1). It asks for a name first, and anyone can add theirs. Everybody gets the items in the same order, so the answers overlap however far each person gets. It never shows what the LLM answered. All documents from before the outcome are graded first. The other parts show outcomes, so they open only after that: whether those documents reveal the outcome, documents from after it, cases. Questions on which people differ appear in a last part, "Disagreements", for someone else to settle: with two people they stay open.

Someone on another computer needs the repository and the folder `data_build/6_human`, and sends back their file of `src/dataset_creation/annotations/human/`.

- **Answers**: `src/dataset_creation/annotations/human/<name>.jsonl`, one line per click (ids and answers, no document text). Tracked by git, unlike `data_build/`.
- **Wording**: all questions and answers are in `questions.yaml`, the instructions in `guideline.html`. The two grade scales are those of the LLM judges: keep them the same.
- **A new sample**: delete `data_build/6_human/<dataset>`. An item's id is made of what it shows, so answers to items that are drawn again still count.

### A case never leaves Task 1

No stage deletes a case. Every case has a `status`: `kept` (on the way to Task 2), `pending` (it waits for an LLM, a person or another run) or `excluded`. One that is not kept has a `reason`, `"<stage>/<reason>"`, also in `questions`, and stays in the files; whether it can serve Task 1 is to be decided there (a case without a question or an answer cannot). The next stage works on the kept cases. Similar reasons are saved as one (`MERGED` in `src/dataset_creation/schema.py`); the counts of the steps in `funnel.json` have the exact ones.

What is empty is not written in `cases.jsonl` and `documents.jsonl`: a missing key has its default.

### What every stage leaves behind

`data_build/` has one folder per stage, numbered in run order (`0_questions`, `1_corpus`, `2_reference`, `3_causes`, `4_relevance`, `5_release`, `6_human`). A stage writes one folder per dataset there, `data_build/<n>_<stage>/<dataset>/`, and what all datasets share at the stage's root: in `1_corpus/` the manifest, the articles (`news/`) and their index (`search_index/`), which all later stages read. Deleting `1_corpus/` deletes these too; they are built again from `data_raw/` without a download. A row of `corpus.jsonl` has the `status` and `reason` of the case, K (`known`) and its `coverage`. The stage after it, `reference`, reads the cases as `questions` left them, without those `corpus` excluded.

Only `questions` writes the cases. A later stage writes one row per case with what it decided, and never the case again: `reference`, `causes`, `relevance` and `release` the kept ones in `<stage>.jsonl`, the others in `excluded.jsonl` and `pending.jsonl`; the stage after it reads the cases of `questions` with the rows of the stages between laid over them (`apply(case, row)` of each of those stages; `pipeline/context.py`). `data_raw/` holds what was downloaded or fetched: by `questions` (releases, prices, forecasts) and `corpus` (news, withheld text).

| File | Content |
|---|---|
| `cases.jsonl` | stage `questions`: one `Case` per line (`src/dataset_creation/schema.py`) |
| `<stage>.jsonl` | a later stage: one row per case, `case_id` and what the stage decided. Of `reference`, `causes`, `relevance` and `release` the kept cases only |
| `excluded.jsonl`, `pending.jsonl` | the same four stages: the rows of the cases that are not kept, with the reason; no file without a row |
| `documents.jsonl` | one `Doc` per line, of `questions`, and of `corpus` those whose text was recovered; of `release`, the dataset's own documents of all corpora, in the format of an article |
| `judge.jsonl` | `reference`, `causes` and `relevance`: what the LLM said, one row per case it read; no file without a row. A passage is named by its `place`, its text is not repeated |
| `search.jsonl`, `llm_cache.jsonl` | working files of these three: the articles the search found, and the answers of the LLM, so that a run again asks nothing twice |
| `funnel.json` | what the stage did to this dataset: `run` (when it finished, the file it read with its date and size, the version of the articles and the progress of a stage after `corpus`), `cases` (in, out), `task2` (in, out, pending and excluded by reason), the stage's own numbers (`metrics`, or blocks of its own: `reference` has `steps`, `result`, `llm`) and the `config` it ran with |

`--status` compares the file a stage read with the file as it is now: when a stage before it has run again since, also an earlier one, the stage's row says `CHANGED: run again`, and a stage that reads it prints a warning. Files are recorded by their path inside the build root, so `data_build/` can be moved.

### The unified format (stage `questions`)

A case holds the dataset's own fields under our keys, and refers to its documents by id. The document texts are in `documents.jsonl`, each once, because cases share documents.

| Case key | Meaning |
|---|---|
| `case_id` | `<dataset>/<split>/<source id>`; the three parts have no keys of their own (in the code: `case.dataset`, `case.split`, `case.source_id`) |
| `question`, `background`, `resolution_criteria` | empty when the dataset has none |
| `answer`, `answer_type`, `options` | y; the type is one of `binary`, `mcq`, `multi`, `entity`, `numeric`, `range`, `timeframe`, `time_series`, `text` |
| `question_start`, `t1` | the dataset's own question date and resolution date |
| `docs` | `{doc_id, role}`: the role the dataset gives the document (`outcome`, `supporting`, `distractor`, `unlabelled`) |
| `intermediate` | the dataset's reasoning that a stage uses: graph nodes, events, evidence statements, candidate causes. The rest is in the release (`data_raw/`) |
| `derived` | the fields of this case that are not the release's (`worldreasoner`: an answer or a T1 taken from the market) |
| `meta` | other fields, only those a stage or a table of results uses. The rest is in the release (`data_raw/`) |

| Document key | Meaning |
|---|---|
| `doc_id` | `<dataset>/<local id>` |
| `text`, `title`, `url` | `text` is empty when the release gives none |
| `published`, `crawled` | dates; availability = the later of the two |
| `available_by_design` | undated, but the dataset declares it available at forecast time (`drcik`, whose documents are generated) |

The loader does not interpret: it sets no T0 and does not say whether a document is before or after it. The remaining case keys (`t0`, `reference`, `causes`, ...) are filled by later stages.

### The articles

The usable forecast-news articles are stored a day at a time, for all stages and datasets, in `data_build/1_corpus/news/<YYYY-MM>/`:

| File | Content |
|---|---|
| `<day>.jsonl` | the articles of the day, one row each: `id`, `title`, `content` (the whole text), `date` (availability date = max(published, crawled), ignoring a publication date later than the crawl date), `url`, `part` (`forecast_news`), `available_by_design` |
| `<day>.lookup.jsonl` | first the options the day was read with, the counts and a hash; then per article its place in the file, length, title and the keys that find copies. The documents of a case are chosen from it without reading a text |

Which articles a case has is written nowhere: its days say it. Which articles it gets never depends on y, ŷ or causes. The own documents of a case stay in the `documents.jsonl` of `questions`, those whose text was recovered in that of `corpus`. An undated document never enters a corpus, unless it is `available_by_design`.

Two documents are copies when they have the same URL without tracking parameters, the same normalised text, or the same title and nearly the same text. Of the copies a case reads its own, else the earliest of its days, and none when one of them is its outcome document.

`data_build/1_corpus/manifest.json` has the versions, the days and the options the articles were chosen with. The counts are in the `funnel.json` of each dataset.

## Files

```
data_raw/<dataset>/                         the release, and what was recovered of it (recovered/)
data_raw/expectations/                      market prices and official forecasts (polymarket/, kalshi/, steo/, cleveland_nowcast.json)
data_raw/forecast_dojo/daily_prices.jsonl    the daily prices of its events
data_raw/polymarket/                        the events per day, the prices looked at, and drawn.jsonl: the questions drawn so far
data_raw/corpora/forecast-news/             the downloaded days of the external corpus
data_build/0_questions/<dataset>/           cases.jsonl, documents.jsonl, funnel.json
data_build/1_corpus/news/<YYYY-MM>/         the usable articles, two files per day (<day>.jsonl, <day>.lookup.jsonl)
data_build/1_corpus/search_index/           the search index of these articles
data_build/1_corpus/manifest.json           the days, the options, the versions
data_build/1_corpus/<dataset>/              corpus.jsonl (each case's days and coverage), funnel.json; documents.jsonl: the own documents whose text was recovered
data_build/2_reference/<dataset>/           reference.jsonl (the kept cases), excluded.jsonl, pending.jsonl, funnel.json; when an LLM read cases
                                            also judge.jsonl (what it said) and llm_cache.jsonl
src/dataset_creation/annotations/reference/market_matches/       which market is about which question, confirmed by a person
src/dataset_creation/annotations/reference/y_hat_checks/         what the judge found, confirmed by a person
src/dataset_creation/annotations/questions/question_checks/      the questions drawn from Polymarket, checked by a person
src/dataset_creation/annotations/questions/article_dates/        publication dates corrected by hand
src/dataset_creation/annotations/reference/earnings_dates/       the day each company published its results
src/dataset_creation/annotations/human/                          the answers of people in stage human, one file per person
data_build/<n>_<stage>/<dataset>/           the same files for 3_causes, 4_relevance and 5_release (no LLM: no judge.jsonl, no cache; but
                                            documents.jsonl, the own documents in a corpus);
                                            6_human: see its steps
```

## Adding a source dataset

A dataset is one package with one part per stage, each written against that stage's contract.

1. Create the package `src/dataset_creation/datasets/<name>/`: `__init__.py` (what the release is; `INFO`, `RAW`) and `questions.py` with `download(cfg) -> str` and `load(cfg) -> (list[Case], list[Doc])`. The contract is `stages/questions/contract.py`.
2. If the release withholds something that can be fetched, add `complete.py` (of the questions: wording, prices) or `texts.py` (the text of documents) with `DEFAULTS`, `fetch`, `apply`, `report` and `summary` (see `datasets/reform/texts.py`; the contract is `external/recovery/step.py`). `FETCHES = False` when it only fills in (`datasets/drcik/complete.py`).
3. Add `<name>` to `existing_datasets` of `SOURCES` in `src/dataset_creation/registry.py`.
4. Add a section `datasets.<name>` to `experiments/configs/build_dataset.yaml`.
5. For stage `reference`, add `reference.py` with `rules`, and for the judge `stages/reference/prompts/judge/<name>.txt` and, if the default (the question) is not enough, `judge_question`, `judge_value` (`stages/reference/contract.py` lists everything it may define). Without the module every case stays open; without the prompt file the judge is not asked.
6. For stage `causes`, only if the defaults do not fit: `causes.py` with `miss` (how y and ŷ are worded), `documents` (what is read) or `search_query` (what the articles are searched for) (`stages/causes/contract.py`). The prompts are the same for every dataset.

## Dataset notes

What each release gives, checked on 2026-12-20. The numbers are in `data_build/0_questions/<dataset>/funnel.json` under `metrics`.

### openforesight

Splits `aljazeera2026Q1` (330, FutureSim's evaluation set), `futureSim2026Q2` (378) and `futureSim2026Q3` (252): 960 cases, 945 documents.

- **Answers are entity strings** (names, places, teams). The deviation is categorical.
- **There is no ŷ.** Stage `reference` has to find an attested expectation, for example a bookmaker favourite.
- **The only document is the source article**, which reports the outcome (role `outcome`). Pre-outcome documents come from forecast-news (HF `shash42/forecast-news`), the corpus FutureSim uses.

### reform

300 finance questions, 4,062 documents. All cases have a question, an answer, a question date and a resolution date.

- **Answers** are a range label against pre-registered boundaries (190) or yes/no (110).
- **Split `test` (100)** has two sets of dated search snippets per question, `e0` and `e1`, collected before the forecast cutoff (role `unlabelled`; which set one is from is not kept).
- **Split `memory` (200)** has a hindsight causal graph per question; its events (the nodes that are no outcome) are in `intermediate.graph`. For 95 of them the cited evidence is listed, with title, URL, date and a short summary but no article text.
- **There is no ŷ.** The release's `consensus_snapshot` field is empty for all 300.
- **The resolution document** (an SEC filing or a data page) is named with its URL and has no text (role `outcome`).
- **Text recovery.** Step texts of `corpus` recovers the text of the documents named by URL only, of the days of their cases (`src/dataset_creation/datasets/reform/texts.py`, config `datasets.reform.corpus.texts`): the 60 SEC filings that resolve questions and the memory split's evidence, 679 documents. It tries our forecast-news download first, then fetches the SEC filing (index page, then primary document; from sec.gov when `CAF_SEC_USER_AGENT` is set in `.env`, else from Wayback) or the page (Wayback captures nearest the publication date, then the live page). Text comes from trafilatura for HTML and pypdf for PDFs. The release has no text hashes, so a page is accepted when it has at least 80 words and 60% of the document title's words appear in its title or opening text. FRED series pages (187) stay without text, and the test split's search snippets stay as they are. As of 2026-12-20, 588 of the 679 documents have text (42 of the 60 filings). `meta.recovery` holds the verdict, method and capture per document.

### worldreasoner

274 questions, 10,977 documents, hindsight events and causal links for every question.

- **The release ships no article text**, only URLs, dates and hashes of the text spans its authors kept. Step texts of `corpus` fetches it for those of the days of their cases (`src/dataset_creation/datasets/worldreasoner/texts.py`, `spans.py`): a lookup in our forecast-news download, then Wayback captures and the live page, keeping a span only when its hash matches; first passes over the supporting articles and the ~10k pool articles, then retry passes over the failed ones, and once over the partly recovered ones (more captures, URL variants). Attempts only add verified spans. `datasets.worldreasoner.corpus.texts` in the config sets what runs; the time budget is `corpus.max_hours`. As of 2026-12-20, 10,024 of 10,977 articles (91%) have text, 892 of the 973 supporting ones. `meta.recovery` holds the verdict and coverage per document.
- **Some publication dates are wrong**, months too early. Those found are corrected in step load, with the events dated by them, from `src/dataset_creation/annotations/questions/article_dates/worldreasoner.yaml` (checked on the article's page). `texts.dates_to_check` of the `corpus` funnel lists the documents whose text names a date more than 7 days after their own, to look at by hand; it misses an article that names no full date.
- **88 Polymarket questions ship without question text**, context, criteria or options. Step complete fetches the original wording from Polymarket's public API (`datasets/worldreasoner/polymarket.py`, through the one Polymarket client in `external/expectations/polymarket.py`: 72 single markets by market id, 16 multi-outcome events by event id), fills the question, the criteria and the options; such a case has a `meta.market`. Without that fetch (no internet on the first run), step check marks them (`questions/no_question`).
- **Their daily prices** are fetched too (Polymarket's data API, `v2/prices-history`, at most 15 days per request; the CLOB price history was retired), one series per outcome, into `data_raw/worldreasoner/recovered/prices.jsonl`, and put in `meta.market.prices` ({option: [[day, price], ...]}). Stage `reference` builds ŷ and T0 from them (direct path).
- **No question date.** `question_start` is the earliest simulated forecast date before the resolution; two cases have none.
- **Documents of key events are `supporting`** (981 references); the rest of each question's pool is `unlabelled`.
- The release's manifest says `REDUCED_DRAFT_NOT_CLEARED_FOR_PUBLICATION`.

### drcik

279 time-series tasks, 10,342 documents (3,367 `supporting`, 6,975 `distractor`).

- **No question in words.** It is written from a fixed template. Of the series, the case keeps the values of the history (`meta.history_values`); their times are in the release.
- **The answer is the future series.** It is public for the 199 synthetic tasks (split `dev`) and withheld for the 80 human tasks (split `test`). Those are kept without an answer and excluded as `questions/no_answer`: their documents and roles are usable, but Task 2 needs the outcome.
- **Documents are synthetic and undated**, so they are `available_by_design`. `question_start` is the last timestamp of the history. Dates are shifted by the benchmark (T1 ranges from 1996 to 2040).
- **Step complete dates every document** (`datasets/drcik/complete.py`, nothing fetched): the date its header states ("DATE: October 24, 2023"; a month alone: its last day) when on or before the forecast date (`date_source = in_text`), else the forecast date (`by_design`). 1,348 of the 3,587 header dates fall after the forecast date (`in_text_after`): they are artefacts of the generating model ("October 24, 2023" heads 93 documents, supporting ones among them, of series that end in 2018 or 2021), so those documents keep the forecast date and are flagged, not taken out. `meta.header_date` keeps the stated date.
- `intermediate.gt_evidence` lists the statements a forecaster has to find.

### forecast_dojo

1,568 resolved Polymarket events (split `train` 1,338, `eval` 230; T1 from 2025-06-09 to 2026-05-01), checked on 2026-12-28. 642 are yes/no questions, 926 have several outcomes.

- **ŷ is the market's favourite**, so the rules cover every case and there is no judge prompt. The release has the price of every outcome on three or more dates per event. That cannot show that the crowd was wrong for days in a row, so step complete of `questions` fetches the daily prices from Polymarket (`datasets/forecast_dojo/complete.py`; about 20 minutes for all events, resumable). An event whose prices cannot be read, or do not agree with the release, leaves Task 2 as `no_daily_prices`.
- **At most 354 events have a clear wrong favourite on the release's dates**: an outcome with a price over 0.5 that did not come true. In 361 more the favourite was wrong but never over 0.5 (events with many outcomes, such as the daily bitcoin price ranges): nobody expected it. Daily prices can add events and the 3-day rule takes some away. The others are excluded as `questions/expectation_right` or `questions/no_expectation`.
- **There are no documents**, also none that reports the outcome. Stage `causes` depends on what stage `corpus` finds in forecast-news.
- **T1 is the day the market closed**, which can be before the deadline in the question and then tells the outcome. It is not in the question or its criteria.
- **Questions asked again and again** (144 of the 354) have the same title without dates and numbers (`series_key` in `datasets/common.py`). Average per series, or take a few of each.
- **16 events are also cases of `worldreasoner`** (`meta.also_in`; the list is in the config). None has the title of an `openforesight` question.
- `meta.category` is the release's own category (crypto, sports, geopolitics, ...).

### polymarket

Resolved events from Polymarket's public API, drawn N at a time (see [The steps of `questions`](#the-steps-of-questions)). Not a release: the set is `data_raw/polymarket/drawn.jsonl`. Keep that file, and delete it only to start over.

- **ŷ is the market's favourite of every day**, from its price history, so T0 can be any day up to `reference.min_gap_days` before the outcome was known. No judge is asked.
- **Only questions the crowd got wrong**: the day stage `reference` takes as T0 has a favourite of at least 0.60 that did not come true (its price is `support` in `reference.jsonl`, so a stricter set can be taken from it), and on the days before it, three in all, one over 0.5. **y was used to draw the questions**: they say nothing about how often markets are wrong.
- **Only kinds of question that earlier news can explain**: about three of four events that pass the other rules are sports, where a wrong favourite is mostly chance. They are skipped, except decisions off the field (category `sports_decisions`), with counts of posts, election margins and price levels. So the set is no sample of all surprises. Weather, earthquakes and quarterly earnings are not skipped.
- **A question drawn under older rules** stays in `drawn.jsonl` but is no case when it does not fit those of today; the funnel counts them (`drawn_before_but_left_out`).
- A category with few events runs out first and is then passed over.
- **T1 is the day the market closed**, often one or more days after the outcome was known. The outcome counts as known from the day before the price of y reaches 0.99 and stays there, so T0 lies before that.
- **There are no documents**: everything comes from forecast-news.
