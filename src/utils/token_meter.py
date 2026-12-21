"""Token accounting of an LLM client: calls, input and output tokens, across threads.

Ported from DRA_Uncertainty (src/utils/token_meter.py), without the per-step cursor.
"""

import threading
from dataclasses import dataclass, field


@dataclass
class TokenMeter:
    input_tokens: int = 0
    output_tokens: int = 0
    num_calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record(self, prompt_tokens: int | None = 0, completion_tokens: int | None = 0) -> None:
        with self._lock:
            self.input_tokens += int(prompt_tokens or 0)
            self.output_tokens += int(completion_tokens or 0)
            self.num_calls += 1

    def record_usage(self, usage) -> None:
        """From a response's ``usage`` (object or dict; chat or responses API names); None is ignored."""
        if usage is None:
            return
        get = usage.get if isinstance(usage, dict) else lambda k: getattr(usage, k, None)
        prompt = get("prompt_tokens")
        completion = get("completion_tokens")
        self.record(prompt if prompt is not None else get("input_tokens"),
                    completion if completion is not None else get("output_tokens"))

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {"calls": self.num_calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens}
