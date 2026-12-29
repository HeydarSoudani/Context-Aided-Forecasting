"""The LLM calls of a stage: many at once, each answer kept in a cache, so a rerun pays for nothing twice.

    calls = LLMCalls(ctx, cfg["llm"])        # the model opens at the first call that is not cached
    answers = calls.run("extract", items, messages_of, Schema)   # [Schema | None], in the order of items

Calls at once (``--llm-workers``): a number, or 0 = auto, as DRA_Uncertainty sizes its
query threads (``auto_workers``): per copy of the vLLM server this run started, as many as it serves at
once (``max_num_seqs``), fewer when its KV cache is small; ``API_AUTO_WORKERS`` for a hosted API or a
server the run did not start. The threads only wait for the model.

The cache is one JSONL file per stage and dataset, ``data_build/<n>_<stage>/<dataset>/llm_cache.jsonl``
(apart from the stage's results: it is what a rerun does not pay for again, and says nothing of a case):
one row per answer, keyed by a hash of the model, the settings that change a reply (``KEYED``), the step,
the messages and the schema. A --limit run adds to it: the cases done before are answered from it. Answers
are valid by construction (the schema checked them).

Failed calls are not cached: the next run asks again. Asking again within a run is the generator's
(src/generator/providers/). When nothing works any more (``STOP_AFTER`` failures in a row, or every call of
a run, at least ``STOP_ALL``) the run raises: a stage must not write its cases as if they had been read. Once
the run has an answer, also one of the cache, a failure of the item alone (no valid reply, a prompt too
long: ``generator.is_item_error``) does not count for this: the model works, and the item would fail every time.
"""

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Callable, Sequence, TypeVar

from pydantic import BaseModel

from generator import is_item_error
from utils import console
from utils.io import append_row, iter_appended, open_to_append

T = TypeVar("T", bound=BaseModel)

#: Calls at once with workers 0 (auto) for a hosted API (it takes them in parallel, within the
#: provider's rate limits) or a server this run did not start.
API_AUTO_WORKERS = 16
#: ... and per copy of a vLLM server this run started, when its spec sets no ``max_num_seqs``.
LOCAL_AUTO_WORKERS = 64
#: The KV cache tokens of a server's copy per call at once: a copy whose cache (from its log) is
#: smaller than its calls at once times this gets fewer, at least ``LOCAL_MIN_WORKERS``. A call of
#: the pipeline is short (a prompt of a few thousand tokens, most of it the shared system prompt).
KV_TOKENS_PER_WORKER = 10_000
LOCAL_MIN_WORKERS = 8
#: The options of the ``llm`` section, beside the model, that change what is answered.
KEYED = ("temperature", "max_tokens", "thinking")
STOP_AFTER = 20
STOP_ALL = 5


def auto_workers(gen) -> tuple[int, str]:
    """(the calls at once for the generator ``gen``, how they were chosen)."""
    server = getattr(gen, "server", None)
    if server is None or server.reused:
        return API_AUTO_WORKERS, "no vLLM server of this run: the default for an API"
    per_copy = server.spec.max_num_seqs or LOCAL_AUTO_WORKERS
    note = f"max_num_seqs {per_copy}"
    kv = server.kv_cache_tokens()
    if kv:
        per_copy = max(LOCAL_MIN_WORKERS, min(per_copy, kv // KV_TOKENS_PER_WORKER))
        note += f", {kv:,} KV cache tokens per copy / {KV_TOKENS_PER_WORKER:,} per call"
    return per_copy * server.dp, f"{per_copy} per copy x {server.dp} ({note})"


@lru_cache(maxsize=None)
def schema_of(schema: type[BaseModel]) -> dict:
    return schema.model_json_schema()


class Cache:
    """The answers of a stage and dataset: its file, read once and added to as they come."""

    def __init__(self, file):
        self.file, self.lock, self.out = file, threading.Lock(), None   # out: the file, opened at the first new answer
        self.answers: dict[str, dict] = {row["key"]: row["answer"] for row in iter_appended(file)} if file.is_file() else {}

    def add(self, key: str, row: dict) -> None:
        with self.lock:
            self.answers[key] = row["answer"]
            if self.out is None:
                self.out = open_to_append(self.file)
            append_row(self.out, {"key": key, **row})   # an interrupted run keeps what it paid for

    def close(self) -> None:
        with self.lock:
            if self.out is not None:
                self.out.close()
                self.out = None


class LLMUnavailable(RuntimeError):
    """The model does not open, or no longer answers. It ends the run: the other datasets would ask the same one."""


class LLMCalls:
    """``cache_of``: other calls of the same stage and dataset, with other settings, whose cache is this one's too: the
    file is read once."""

    def __init__(self, ctx, llm_cfg: dict, say=console.detail, cache_of: "LLMCalls | None" = None):
        self.cfg, self.say = llm_cfg, say
        self.model = (llm_cfg.get("model") or "").removeprefix("vllm/")
        self._gen = None
        self._lock = threading.Lock()
        self.workers = max(0, int(llm_cfg.get("workers") or 0))   # 0: auto, set at the first run that calls the model
        self.workers_note = "set by --llm-workers" if self.workers else ""
        self.store = cache_of.store if cache_of else Cache(ctx.paths.llm_cache(ctx.stage))
        self.file, self.cache = self.store.file, self.store.answers
        self.counts = {"cached": 0, "called": 0, "failed": 0}
        self.errors: dict[str, int] = {}
        self._service_failed = 0
        self._failed_in_a_row, self._last_error = 0, ""
        self._answered = False   # the current run has an answer
        # The model is shared by the steps, stages and datasets of a run, and so is its count of tokens:
        # what each ``run`` of this object added is summed here.
        self.tokens: dict[str, int] | None = None
        self._meter: dict[str, int] = {}

    @property
    def gen(self):
        """The model, opened once per run (``generator.shared``: a vLLM server starts here, not before)."""
        if self._gen is None:
            import generator
            with self._lock:
                if self._gen is None:
                    try:
                        gen = generator.shared(self.cfg, say=self.say)
                    except Exception as e:
                        raise LLMUnavailable(f"the model {self.model} did not open: {type(e).__name__}: {e}") from e
                    self._meter = gen.token_meter.snapshot()
                    self._gen = gen
        return self._gen

    def key(self, step: str, messages: list[dict], schema: type[BaseModel]) -> str:
        blob = json.dumps([self.model, {k: self.cfg.get(k) for k in KEYED}, step, messages, schema_of(schema)], sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()

    def one(self, step: str, messages: list[dict], schema: type[T]) -> T | None:
        key = self.key(step, messages, schema)
        if key in self.cache:
            with self._lock:
                self.counts["cached"] += 1
                self._answered = True
            return schema.model_validate(self.cache[key])
        gen = self.gen   # a model that does not open ends the run
        try:
            answer = gen.complete_with_structured_output(messages, schema)
        except Exception as e:   # no valid reply, or an API or server error: counted, the item gets no answer
            name = type(e).__name__
            with self._lock:
                self.counts["failed"] += 1
                self.errors[name] = self.errors.get(name, 0) + 1
                if not (self._answered and is_item_error(e)):
                    self._failed_in_a_row += 1
                    self._service_failed += 1
                self._last_error = f"{name}: {str(e)[:200]}"
            console.detail(f"{step}: call failed: {name}: {str(e)[:200]}")
            return None
        self.store.add(key, {"step": step, "model": self.model, "answer": answer.model_dump()})
        with self._lock:
            self.counts["called"] += 1
            self._answered, self._failed_in_a_row = True, 0
        return answer

    def run(self, step: str, items: Sequence[Any], messages_of: Callable[[Any], list[dict]],
            schema: type[T], label: str | None = None, on_done: Callable[[int, T | None], str | None] | None = None,
            ) -> list[T | None]:
        """One call per item, ``workers`` at once, with a progress bar; answers in the order of items.
        ``on_done(i, answer)`` is called after each, one at a time; what it returns is shown on the bar
        after the counts of the calls. Raises LLMUnavailable when the calls keep failing (module docstring)."""
        if not items:
            return []
        out: list[T | None] = [None] * len(items)
        if not self.workers:
            # Auto needs the model open (its server's copies and KV cache); a run that finds every
            # answer in the cache opens none.
            if all(self.key(step, messages_of(item), schema) in self.cache for item in items):
                workers = API_AUTO_WORKERS
            else:
                self.workers, self.workers_note = auto_workers(self.gen)
                self.say(f"{self.workers} calls at once: {self.workers_note}")
                workers = self.workers
        else:
            workers = self.workers
        bars = console.worker_bars(len(items), label or step, workers)
        slots = threading.local()
        free = list(range(workers))
        free_lock, done_lock = threading.Lock(), threading.Lock()
        before = dict(self.counts)
        self._failed_in_a_row, self._service_failed, self._answered = 0, 0, False
        if self._gen is not None:
            self._meter = self._gen.token_meter.snapshot()
        stop = threading.Event()

        def work(i: int) -> None:
            if stop.is_set():
                return
            if not hasattr(slots, "n"):
                with free_lock:
                    slots.n = free.pop() if free else 0
            bars.status(slots.n, f"{step} {i + 1}")
            out[i] = self.one(step, messages_of(items[i]), schema)
            if self._failed_in_a_row >= STOP_AFTER:
                stop.set()
            with done_lock:
                more = on_done(i, out[i]) if on_done else None
            bars.note = (f"cached {self.counts['cached']}, called {self.counts['called']}, failed {self.counts['failed']}"
                         + (f" | {more}" if more else ""))
            bars.done(slots.n, str(i), "ok" if out[i] is not None else "failed", ok=out[i] is not None)

        try:
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(work, range(len(items))))
        finally:
            bars.close()
            self.store.close()
            self._count_tokens()
        failed, called = (self.counts[k] - before[k] for k in ("failed", "called"))
        if stop.is_set() or (self._service_failed >= STOP_ALL and not called):
            raise LLMUnavailable(f"{step}: stopped, the LLM calls keep failing ({failed} failed, {called} answered; the last: "
                               f"{self._last_error}). The answers so far are in {self.file}: run again to go on from there")
        return out

    def _count_tokens(self) -> None:
        """Adds what the model's meter counted since ``run`` began (or opened the model)."""
        if self._gen is not None:
            now, had = self._gen.token_meter.snapshot(), self.tokens or {}
            self.tokens = {k: had.get(k, 0) + n - self._meter.get(k, 0) for k, n in now.items()}

    def report(self) -> dict:
        return {"model": self.model, "workers": self.workers or None, "workers_chosen": self.workers_note or None,
                **self.counts, "errors": self.errors, "tokens": self.tokens}
