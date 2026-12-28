"""The generator interface every backend implements, and the reply handling they share.

As DRA_Uncertainty's ``reasoner_component/base.py``, without what only its agents use (tool calls,
stop patterns):

    complete(messages)                                  -> str     the answer, thinking dropped
    complete_with_structured_output(messages, Model)    -> Model   the answer as JSON, validated
    disable_thinking()                                  -> self    a reasoning model answers at once
    cleanup()

A reasoning model's thinking comes out of band (``reasoning_content`` / ``reasoning``) or inline in
``<think>...</think>``; both are dropped from the answer.
"""

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel

from utils.token_meter import TokenMeter

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class BaseGenerator(ABC):
    """One model behind a uniform chat interface. Thread-safe: the pipeline calls it from a pool."""

    model_name: str
    backend: str
    token_meter: TokenMeter
    server = None   # the vLLM server this run started for it (vllm_server.process.VLLMServer); None: none

    @abstractmethod
    def complete(self, messages: list[dict[str, Any]], **kwargs) -> str: ...

    @abstractmethod
    def complete_with_structured_output(self, messages: list[dict[str, Any]], response_format: type[T], **kwargs) -> T: ...

    def disable_thinking(self) -> "BaseGenerator":
        """Switch the model's own reasoning off for every call; returns the generator."""
        return self

    def cleanup(self) -> None:
        pass


def is_context_window_error(exc: BaseException) -> bool:
    """True when *exc* says the prompt does not fit the model's context window.

    Covers LiteLLM's ``ContextWindowExceededError`` and the 400 replies of an
    OpenAI-compatible server (vLLM says "maximum context length" or "longer
    than the maximum model length", depending on the version).
    """
    text = str(exc).lower()
    return ("ContextWindowExceededError" in type(exc).__name__
            or "context length" in text or "maximum model length" in text)


def is_item_error(exc: BaseException) -> bool:
    """True when *exc* is about one request, not about the service: a reply that is not valid JSON for the schema
    (``ValueError``: ``parse_structured``), or a prompt past the context window. The same for every backend."""
    return isinstance(exc, ValueError) or is_context_window_error(exc)


# ── Replies ─────────────────────────────────────────────────────────────────

def reply_text(message: Any, finish_reason: str | None = None, model: str | None = None) -> str:
    """The answer of a chat-completion message, its thinking (inline or out of band) dropped. A reply
    cut off while thinking (an unclosed ``<think>``) has no answer: ""."""
    content = getattr(message, "content", None) or ""
    if finish_reason == "length":
        logger.warning("reply of %s hit the output-token limit; it is truncated", model)
    if "</think>" in content:
        return content.rsplit("</think>", 1)[1].strip()
    if content.lstrip().startswith("<think>"):
        return ""
    return content.strip()


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def parse_structured(text: str | None, schema: type[T]) -> T:
    """``text`` as ``schema``: thinking and a Markdown fence dropped, else the first {...} block.
    Raises ValueError when no valid object is found."""
    text = (text or "").split("</think>")[-1].strip()
    text = _FENCE.sub("", text).strip()
    try:
        return schema.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValueError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return schema.model_validate(json.loads(text[start:end + 1]))
        except (json.JSONDecodeError, ValueError) as e:
            raise ValueError(f"reply is not a valid {schema.__name__}: {e}; reply: {text[:300]!r}") from e
    raise ValueError(f"reply has no JSON object; reply: {text[:300]!r}")


def json_schema_format(schema: type[BaseModel]) -> dict[str, Any]:
    """The ``response_format`` that constrains a reply to ``schema`` (OpenAI / vLLM guided decoding)."""
    return {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
