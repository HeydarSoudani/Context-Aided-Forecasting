"""``LiteLLMClient``: the transport to every hosted API.

As DRA_Uncertainty's ``reasoner_component/providers/litellm_client.py``, without what only its
agents use (tool calls, stop patterns, context limits, call metadata).

One client wraps one LiteLLM config (model string, endpoint, key, default sampling parameters; built
by ``routing.get_litellm_client``). Every call retries transient failures with exponential backoff
(each request cut at a wall-clock limit, the whole call at a deadline), records its token usage on
``token_meter``, and turns the reply into text through the helpers of ``generator.base``, so it
answers like ``VLLMGenerator``.

The async methods do the work; each sync method runs its async twin, on this thread's persistent
event loop or, when a loop is already running here, on the persistent loop of one shared background
thread. Loops are never opened and closed per call: LiteLLM caches its async HTTP clients, bound to
the loop they were opened on, for every client of the process.
"""

import asyncio
import logging
import threading
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Type

import litellm

from utils.token_meter import TokenMeter

from ..base import T, json_schema_format, parse_structured, reply_text

logger = logging.getLogger(__name__)


# ── LiteLLM patches ─────────────────────────────────────────────────────────

# LiteLLM prints a bare, un-attributed banner to stdout whenever it cannot infer
# a provider from a model string:
#
#     Provider List: https://docs.litellm.ai/docs/providers
#
# It comes from a raw print() in get_llm_provider (no logger, no traceback, no
# model name), and several of LiteLLM's own metadata helpers trigger it on model
# slugs we never passed -- then swallow the exception, so the banner is noise
# with no matching failure.  Route every provider problem through logging
# instead: resolve_provider_config validates our own model strings up front
# (see providers.routing), and real call failures surface through the retry
# wrapper below.
litellm.suppress_debug_info = True


# After every async call LiteLLM queues its success callbacks on one global
# LoggingWorker, whose background task lives on a single event loop.  We call
# LiteLLM from many threads, each with its own loop (see _thread_loop), so
# every call from another thread rebinds the worker and drops its task on the
# previous loop, which asyncio then reports as "Task was destroyed but it is
# pending!".  We register no LiteLLM callbacks, so the queued handlers have
# nothing to run: close them instead of queuing them, and only fall back to the
# worker when a callback is set.
def _patch_logging_worker() -> None:
    try:
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    except ImportError:
        return
    enqueue = GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue

    # Newer LiteLLM versions also pass ``on_discard``, to be called when the handler is dropped.
    def enqueue_if_callbacks(async_coroutine, **kwargs):
        if litellm.callbacks or litellm.success_callback or litellm._async_success_callback:
            return enqueue(async_coroutine, **kwargs)
        async_coroutine.close()
        on_discard = kwargs.get("on_discard")
        if on_discard is not None:
            on_discard()

    GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue = enqueue_if_callbacks


_patch_logging_worker()


# ── Errors and retries ──────────────────────────────────────────────────────

# Attempts of a structured-output call whose reply is not valid JSON for the
# model: the request is sent again (a sampled reply can come out right), then
# the ``ValueError`` raises.
STRUCTURED_PARSE_ATTEMPTS = 3

# Wall-clock seconds of one request, when the call sets no ``timeout``: past
# it the request is cancelled and counts as a transient failure.  LiteLLM's
# own timeout bounds each read of the connection, not the request, so a
# connection that keeps sending bytes without a reply can hold a call for
# hours.
REQUEST_TIMEOUT = 600.0

# Wall-clock seconds of one call, all its attempts and waits included: past
# it the last error raises (``_with_retries``).
CALL_DEADLINE = 1200.0

# HTTP statuses worth retrying: timeout, conflict, rate limit (5xx too).
_TRANSIENT_STATUSES = frozenset({408, 409, 429})


def is_context_window_error(exc: BaseException) -> bool:
    """True when *exc* says the prompt does not fit the model's context window.

    Covers LiteLLM's ``ContextWindowExceededError`` and the 400 replies of an
    OpenAI-compatible server (vLLM says "maximum context length" or "longer
    than the maximum model length", depending on the version).
    """
    text = str(exc).lower()
    return ("ContextWindowExceededError" in type(exc).__name__
            or "context length" in text or "maximum model length" in text)


def is_transient_error(exc: BaseException) -> bool:
    """True when retrying *exc* can help: a timeout, a dropped connection, a
    rate limit or a server error.  A bad request, a bad key, an unknown model
    or a prompt past the context window fails the same way every time.

    LiteLLM's exceptions carry the HTTP ``status_code`` of the reply (its
    timeouts 408, its connection errors 500); an exception without one is
    transient when it is a timeout, a connection / OS error, or a reply with
    no choices (``IndexError``: a provider hiccup).
    """
    if is_context_window_error(exc):
        return False
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in _TRANSIENT_STATUSES or status >= 500
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError, OSError, IndexError)):
        return True
    name = type(exc).__name__
    return "Timeout" in name or "Connection" in name


def _attempt_timeout(request: Dict[str, Any]) -> float:
    """The wall-clock limit of one request of *request*: its ``timeout``
    when a number, else :data:`REQUEST_TIMEOUT`."""
    timeout = request.get("timeout")
    return float(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else REQUEST_TIMEOUT


async def _with_retries(call: Callable[[], Awaitable[Any]], *, attempt_timeout: float = REQUEST_TIMEOUT,
                        deadline: float = CALL_DEADLINE, max_total_wait: float = 60.0,
                        initial_wait: float = 1.0, max_wait: float = 32.0, backoff: float = 2.0) -> Any:
    """Await ``call()`` until it succeeds, backing off exponentially between
    attempts.  Each attempt is cancelled after *attempt_timeout* seconds
    (a transient failure).  An error retrying cannot help
    (``is_transient_error``) raises at once; the last transient error
    raises as a ``RuntimeError`` ("query skipped") after *max_total_wait*
    seconds of backoff waits or *deadline* seconds since the first attempt,
    whichever comes first."""
    start = time.monotonic()
    waited, wait, attempt = 0.0, initial_wait, 0
    while True:
        limit = max(1.0, min(attempt_timeout, deadline - (time.monotonic() - start)))
        try:
            try:
                result = await asyncio.wait_for(call(), limit)
            except asyncio.TimeoutError:
                raise TimeoutError(f"no reply within {limit:.0f}s") from None
            if attempt:
                logger.info("Query succeeded after %d retry attempt(s) and %.1fs of waiting", attempt, waited)
            return result
        except Exception as e:
            attempt += 1
            if not is_transient_error(e):
                logger.error("%s on attempt %d, not retrying: %s", type(e).__name__, attempt, e)
                raise
            elapsed = time.monotonic() - start
            if waited >= max_total_wait or elapsed >= deadline:
                msg = (f"Query skipped after {attempt} attempts, {elapsed:.0f}s in all "
                       f"({waited:.1f}s of waiting). Last error: {e}")
                logger.error(msg)
                raise RuntimeError(msg) from e
            pause = min(wait, max_wait, max_total_wait - waited, deadline - elapsed)
            logger.warning("Attempt %d failed (%s); retrying in %.1fs (waited %.1fs so far)",
                           attempt, e, pause, waited)
            await asyncio.sleep(pause)
            waited += pause
            wait = min(wait * backoff, max_wait)


# ── Running async calls from sync code ──────────────────────────────────────

_thread_local = threading.local()

# The loop sync calls made from inside a running loop run on (see _run_sync).
_bridge_lock = threading.Lock()
_bridge_loop: Optional[asyncio.AbstractEventLoop] = None


def _thread_loop() -> asyncio.AbstractEventLoop:
    """This thread's persistent event loop (created on first use)."""
    loop = getattr(_thread_local, "loop", None)
    if loop is None or loop.is_closed():
        loop = _thread_local.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop


def _bridge() -> asyncio.AbstractEventLoop:
    """The persistent loop of the background thread that runs the sync calls
    made from inside a running loop (started on first use, a daemon)."""
    global _bridge_loop
    with _bridge_lock:
        if _bridge_loop is None or _bridge_loop.is_closed():
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, name="litellm-sync-bridge", daemon=True).start()
            _bridge_loop = loop
        return _bridge_loop


def _close_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Close LiteLLM's async HTTP clients, cancel pending tasks, close *loop*.

    Must run on the thread that owns the loop, before the loop is abandoned:
    aiohttp connectors left bound to a stale loop raise "Future attached to a
    different loop" on the next call.  LiteLLM's client cache is shared by the
    whole process, so this also closes the clients other threads use (they
    reopen on their next call).
    """
    try:
        loop.run_until_complete(litellm.close_litellm_async_clients())
    except Exception:
        pass
    pending = asyncio.all_tasks(loop)
    for task in pending:
        task.cancel()
    if pending:
        try:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        except Exception:
            pass
    try:
        loop.close()
    except Exception:
        pass
    asyncio.set_event_loop(None)


def _run_sync(make_coro: Callable[[], Awaitable[Any]]) -> Any:
    """Run the coroutine ``make_coro()`` to completion from sync code.

    On this thread's persistent loop; or, when a loop is already running on
    this thread (sync code called from async code), on the shared background
    loop (``_bridge``), blocking this thread until it is done.
    """
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        return _thread_loop().run_until_complete(make_coro())
    bridge = _bridge()
    if running is bridge:
        raise RuntimeError("a sync LiteLLMClient method was called from a coroutine on its own background "
                           "loop: await the async method instead")
    return asyncio.run_coroutine_threadsafe(make_coro(), bridge).result()


# ── Client ──────────────────────────────────────────────────────────────────

class LiteLLMClient:
    """A LiteLLM model with its default request parameters.

    Args:
        config:   LiteLLM parameters: ``model`` (required), ``api_key``, ``api_base``,
                  ``temperature``, ``top_p``, ``max_tokens``, ``timeout`` / ``request_timeout``,
                  ``extra_body``, ...  Keyword arguments are merged on top.

    Every call takes the same per-call overrides as keyword arguments.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, **kwargs):
        self.config: Dict[str, Any] = {**(config or {}), **kwargs}
        self.token_meter = TokenMeter()  # cumulative usage of every call
        # Whether the provider takes a JSON schema as ``response_format``; without it a structured
        # reply is asked for by the prompt alone and parsed.
        try:
            self._schema_ok = bool(litellm.supports_response_schema(model=str(self.config.get("model"))))
        except Exception:  # noqa: BLE001 - a model LiteLLM has no metadata for
            self._schema_ok = False

    # ── Configuration ───────────────────────────────────────────────────────

    def set_extra_body(self, **fields: Any) -> "LiteLLMClient":
        """Merge *fields* into the ``extra_body`` sent with every call; returns the client."""
        self.config["extra_body"] = {**(self.config.get("extra_body") or {}), **fields}
        return self

    def disable_thinking(self) -> "LiteLLMClient":
        """Switch the model's own reasoning off for every call; returns the client.

        OpenRouter takes ``reasoning.enabled``; other APIs are left alone (they may reject the
        field). A vLLM server is ``VLLMGenerator``'s.
        """
        if str(self.config.get("model", "")).startswith("openrouter/"):
            self.set_extra_body(reasoning={"enabled": False})
        return self

    # ── Plain completion ────────────────────────────────────────────────────

    def complete(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        """Sync version of :meth:`acomplete`."""
        return _run_sync(lambda: self.acomplete(messages, **kwargs))

    async def acomplete(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        """The reply text to *messages*."""
        request = self._request(messages, kwargs)

        async def call() -> str:
            response = await litellm.acompletion(**request)
            self.token_meter.record_usage(getattr(response, "usage", None))
            choice = response.choices[0]
            return reply_text(choice.message, getattr(choice, "finish_reason", None), request["model"])

        return await _with_retries(call, attempt_timeout=_attempt_timeout(request))

    # ── Structured output ───────────────────────────────────────────────────

    def complete_with_structured_output(self, messages: List[Dict[str, Any]], response_format: Type[T], **kwargs) -> T:
        """Sync version of :meth:`acomplete_with_structured_output`."""
        return _run_sync(lambda: self.acomplete_with_structured_output(messages, response_format, **kwargs))

    async def acomplete_with_structured_output(self, messages: List[Dict[str, Any]], response_format: Type[T],
                                               **kwargs) -> T:
        """The reply to *messages* parsed into *response_format*. A reply that is not valid JSON for
        it is asked again, up to :data:`STRUCTURED_PARSE_ATTEMPTS` requests, then raises
        ``ValueError``."""
        fields = {"response_format": json_schema_format(response_format)} if self._schema_ok else {}
        request = self._request(messages, kwargs, **fields)

        async def call() -> T:
            response = await litellm.acompletion(**request)
            self.token_meter.record_usage(getattr(response, "usage", None))
            choice = response.choices[0]
            return parse_structured(reply_text(choice.message, getattr(choice, "finish_reason", None), request["model"]),
                                    response_format)

        for attempt in range(1, STRUCTURED_PARSE_ATTEMPTS + 1):
            try:
                return await _with_retries(call, attempt_timeout=_attempt_timeout(request))
            except ValueError:
                if attempt == STRUCTURED_PARSE_ATTEMPTS:
                    raise
                logger.warning("Structured reply not valid for %s (attempt %d of %d); asking again",
                               response_format.__name__, attempt, STRUCTURED_PARSE_ATTEMPTS)
        raise AssertionError("unreachable")

    # ── Cleanup ─────────────────────────────────────────────────────────────

    def cleanup(self) -> None:
        """Close this thread's persistent event loop and LiteLLM's async HTTP clients (those of
        every client in the process: call it once the process is done with LiteLLM, not per
        client). Safe to call repeatedly: the next call opens a new loop and new clients."""
        loop = getattr(_thread_local, "loop", None)
        if loop is not None and not loop.is_closed() and not loop.is_running():
            _close_loop(loop)
            _thread_local.__dict__.pop("loop", None)

    # ── Internals ───────────────────────────────────────────────────────────

    def _request(self, messages: List[Dict[str, Any]], overrides: Dict[str, Any], **fields: Any) -> Dict[str, Any]:
        """The ``litellm.acompletion`` arguments of one call: the config, the caller's *overrides*,
        then the call's own *fields*."""
        request = {**self.config, **overrides, **fields}
        if "model" not in request:
            raise ValueError("Model must be specified in config")
        request["messages"] = messages
        if "request_timeout" in request:
            request["timeout"] = request.pop("request_timeout")
        # Claude rejects a request that sets both temperature and top_p.
        model = str(request["model"]).lower()
        if ("claude" in model or "anthropic" in model) and "temperature" in request:
            request.pop("top_p", None)
        # Let LiteLLM drop what the provider does not take (e.g. presence_penalty on Anthropic).
        request["drop_params"] = True
        return request
