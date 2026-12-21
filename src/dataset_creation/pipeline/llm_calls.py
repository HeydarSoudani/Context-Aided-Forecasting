"""The LLM calls of a stage: many at once, each answer kept in a cache, so a rerun pays for nothing twice.

    calls = LLMCalls(ctx, cfg["llm"])        # the model opens at the first call that is not cached
    answers = calls.run("extract", items, messages_of, Schema)   # [Schema | None], in the order of items

The cache is one JSONL file per stage and dataset, ``data_build/<n>_<stage>/<dataset>/llm_cache.jsonl``:
one row per answer, keyed by a hash of the model, the step, the messages and the schema. A --limit run
reads the real cache too and writes its own (under data_build/_limit/). Failed calls are not cached:
the next run asks again. Answers are valid by construction (the schema checked them).
"""

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Sequence, TypeVar

from pydantic import BaseModel

from dataset_creation.pipeline import console
from utils.io import iter_jsonl

T = TypeVar("T", bound=BaseModel)


class LLMCalls:
    def __init__(self, ctx, llm_cfg: dict, say=console.detail):
        self.cfg, self.say = llm_cfg, say
        self.model = (llm_cfg.get("model") or "").removeprefix("vllm/")
        self._gen = None
        self._lock = threading.Lock()
        self.workers = max(1, int(llm_cfg.get("workers") or 8))
        self.file = ctx.paths.stage_dir(ctx.stage) / "llm_cache.jsonl"
        self.cache: dict[str, dict] = {}
        for path in dict.fromkeys([ctx.inputs.stage_dir(ctx.stage) / "llm_cache.jsonl", self.file]):
            if path.is_file():
                for row in iter_jsonl(path):
                    self.cache[row["key"]] = row["answer"]
        self.counts = {"cached": 0, "called": 0, "failed": 0}
        self.errors: dict[str, int] = {}

    @property
    def gen(self):
        """The model, opened once per run (``llm.shared``: a vLLM server starts here, not before)."""
        if self._gen is None:
            import llm
            with self._lock:
                if self._gen is None:
                    self._gen = llm.shared(self.cfg, say=self.say)
        return self._gen

    def key(self, step: str, messages: list[dict], schema: type[BaseModel]) -> str:
        blob = json.dumps([self.model, step, messages, schema.model_json_schema()], sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()

    def _save(self, key: str, step: str, answer: dict) -> None:
        with self._lock:
            self.cache[key] = answer
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "step": step, "model": self.model, "answer": answer},
                                   ensure_ascii=False) + "\n")

    def one(self, step: str, messages: list[dict], schema: type[T]) -> T | None:
        key = self.key(step, messages, schema)
        if key in self.cache:
            with self._lock:
                self.counts["cached"] += 1
            return schema.model_validate(self.cache[key])
        last: Exception | None = None
        for _ in range(2):   # a reply that does not parse is asked once more
            try:
                answer = self.gen.complete_json(messages, schema)
                self._save(key, step, answer.model_dump())
                with self._lock:
                    self.counts["called"] += 1
                return answer
            except ValueError as e:
                last = e
            except Exception as e:  # an API or server error: counted, the item gets no answer
                last = e
                break
        with self._lock:
            self.counts["failed"] += 1
            name = type(last).__name__ if last else "unknown"
            self.errors[name] = self.errors.get(name, 0) + 1
        console.detail(f"{step}: call failed: {type(last).__name__}: {str(last)[:200]}")
        return None

    def run(self, step: str, items: Sequence[Any], messages_of: Callable[[Any], list[dict]],
            schema: type[T], label: str | None = None) -> list[T | None]:
        """One call per item, ``workers`` at once, with a progress bar; answers in the order of items."""
        if not items:
            return []
        out: list[T | None] = [None] * len(items)
        bars = console.worker_bars(len(items), label or step, self.workers)
        slots = threading.local()
        free = list(range(self.workers))
        free_lock = threading.Lock()

        def work(i: int) -> None:
            if not hasattr(slots, "n"):
                with free_lock:
                    slots.n = free.pop() if free else 0
            bars.status(slots.n, f"{step} {i + 1}")
            out[i] = self.one(step, messages_of(items[i]), schema)
            bars.note = f"cached {self.counts['cached']}, called {self.counts['called']}, failed {self.counts['failed']}"
            bars.done(slots.n, str(i), "ok" if out[i] is not None else "failed", ok=out[i] is not None)

        try:
            with ThreadPoolExecutor(self.workers) as pool:
                list(pool.map(work, range(len(items))))
        finally:
            bars.close()
        return out

    def report(self) -> dict:
        tokens = self._gen.token_meter.snapshot() if self._gen is not None else None
        return {"model": self.model, **self.counts, "errors": self.errors, "tokens": tokens}
