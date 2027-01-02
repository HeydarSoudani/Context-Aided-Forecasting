"""Requests to the outside: a throttle, GET with retries, a service that stops answering or refuses us, the forms of a page's URL, and a
check of which services this machine reaches. (The Wayback captures of a page: external/recovery/wayback.py.)
"""

import re
import threading
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from utils import console

USER_AGENT = "Mozilla/5.0 (compatible; dataset-rehydration; research use)"
WAYBACK = "https://web.archive.org/"
BROWSER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


class Throttle:
    """At most one request per ``interval`` seconds across threads (the Wayback Machine asks for this)."""

    def __init__(self, interval: float):
        self.interval, self.lock, self.next = interval, threading.Lock(), 0.0
        self.paused = 0.0    # no request before this moment

    def wait(self, url: str = "") -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                start = max(now, self.next)
                self.next = start + self.interval
            if start > now:
                time.sleep(start - now)
            if time.monotonic() >= self.paused:    # else paused while this thread slept: take a new turn
                return

    def pause(self, seconds: float) -> None:
        """No thread sends a request for ``seconds``, also not one that already has its turn."""
        with self.lock:
            self.paused = max(self.paused, time.monotonic() + seconds)
            self.next = max(self.next, self.paused)

    def result(self, url: str, response) -> bool:
        """``fetch`` tells how a request went (``response``: None without an answer). True: it was refused because of our rate, which
        says nothing about the page, so it is sent again and is not one of its tries. Only a ``Service`` uses it."""
        return False


class ServiceDown(Exception):
    """A service does not answer any more: what was being fetched is not a failure of the page."""


class Service(Throttle):
    """The throttle of one service, shared by the threads that use it, which notices when the service stops answering or refuses us.
    ``slower``: the paths with a limit of their own, {start of the path: seconds between two requests}.

    No answer: after ``FAILURES`` requests in a row without one (any HTTP status is one) its ``home`` page is asked, ``PROBES`` times
    with ``PAUSE`` seconds between them, so that a short outage ends nothing.
    Too many requests (HTTP 429): no thread sends anything for ``PAUSE`` seconds, twice as long each time it happens again right
    after a pause, and never shorter than the server asks for (``Retry-After``). Each one is printed, also with --quiet.
    If the home page does not answer, or after ``REFUSALS`` refusals in a row, or when the server asks for more than ``PATIENCE``
    seconds, this request and every later one raise ``ServiceDown``."""

    FAILURES = 3    # not more than the tries of a ``fetch``: else a page could fail before it is noticed
    PROBES = 3
    PAUSE = 60
    REFUSALS = 5    # pauses of 1, 2, 4 and 8 minutes, then the end
    PATIENCE = 1800

    def __init__(self, interval: float, home: str, name: str, slower: dict[str, float] | None = None):
        super().__init__(interval)
        self.home, self.name = home, name
        self.slower = {path: Throttle(seconds) for path, seconds in (slower or {}).items()}
        self.failures, self.down, self.checking = 0, "", threading.Lock()    # down: why, when it is
        self.refusals, self.refused = 0, 0    # 429s: in a row (one per pause), and all of them

    def _stop_if_down(self) -> None:
        if self.down:
            raise ServiceDown(self.down)

    def wait(self, url: str = "") -> None:
        self._stop_if_down()
        super().wait()
        for path, throttle in self.slower.items():
            if urlsplit(url).path.startswith(path):
                throttle.wait()
        self._stop_if_down()   # noticed by another thread meanwhile

    def pause(self, seconds: float) -> None:
        for throttle in self.slower.values():
            throttle.pause(seconds)
        super().pause(seconds)

    def result(self, url: str, response) -> bool:
        # an archived page that was itself a 429 when it was captured has the header Memento-Datetime
        if response is not None and response.status_code == 429 and "Memento-Datetime" not in response.headers:
            self._refused(url, response)
            return True
        if response is not None and time.monotonic() >= self.paused:    # not one that was on its way when the pause began
            self.refusals = 0
        if urlsplit(url).hostname == urlsplit(self.home).hostname:
            self._answered(response is not None)
        return False

    def _refused(self, url: str, response) -> None:
        header = response.headers.get("Retry-After")
        said = f"{self.name}: HTTP 429 (too many requests) on {url[:100]}, Retry-After {header or 'not given'}"
        with self.checking:
            self.refused += 1
            if self.down or time.monotonic() < self.paused:    # of the same burst
                console.say(f"    {said}; already pausing")
                self._stop_if_down()
                return
            self.refusals += 1
            seconds = max(self.PAUSE * 2 ** (self.refusals - 1), retry_after(header))
            if self.refusals >= self.REFUSALS or seconds > self.PATIENCE:
                console.say(f"    {said}; no more requests in this run")
                self.down = f"{self.name} refuses our requests (HTTP 429)"
                self._stop_if_down()
            console.say(f"    {said}; all requests to it pause for {seconds:.0f} s")
            self.pause(seconds)

    def _answered(self, answered: bool) -> None:
        if answered:
            self.failures = 0
            return
        with self.checking:    # the other threads wait for the outcome
            self._stop_if_down()
            self.failures += 1
            if self.failures < self.FAILURES:
                return
            for k in range(self.PROBES):
                if k:
                    time.sleep(self.PAUSE)
                if reachable(self.home):
                    self.failures = 0
                    return
            self.down = f"{self.name} stopped answering"
            self._stop_if_down()


def retry_after(header: str | None) -> float:
    """The seconds a ``Retry-After`` header asks for: a number of seconds or a date; 0 without one."""
    try:
        return max(0.0, float(header or 0))
    except ValueError:
        pass
    try:
        return max(0.0, parsedate_to_datetime(header).timestamp() - time.time())
    except ValueError:
        return 0.0


def fetch(session, url: str, throttle: Throttle | None, timeout: int = 40, tries: int = 4, **kw):
    """(response or None, status): ``ok``; ``gone`` (403/404/410/451: final); ``error`` (timeouts,
    rate limits, server errors after every try: worth trying again later). Raises ``ServiceDown`` when ``throttle`` is a
    ``Service`` that does not answer any more or keeps refusing us."""
    import requests

    attempt = 0
    while attempt < tries:
        if throttle:
            throttle.wait(url)
        try:
            r = session.get(url, timeout=timeout, **kw)
        except requests.RequestException:
            r = None
        if throttle and throttle.result(url, r):
            continue
        if r is not None and r.status_code == 200:
            return r, "ok"
        if r is not None and r.status_code in (403, 404, 410, 451):
            return None, "gone"
        attempt += 1
        if attempt < tries:
            time.sleep(min(120, 5 * 2 ** (attempt - 1)))
    return None, "error"


_ARCHIVED = re.compile(r"^https?://web\.archive\.org/web/(\d{14})(?:id_)?/(.+)$")


def original_url(url: str) -> tuple[str, str | None]:
    """Some release URLs are already Wayback URLs: (the page's own URL, that capture's timestamp)."""
    m = _ARCHIVED.match(url)
    return (m.group(2), m.group(1)) if m else (url, None)


def url_variants(url: str, extended: bool = False) -> list[str]:
    """The URL, then without its query string: tracking parameters hide a page from the Wayback index.

    ``extended`` adds the forms a page is often archived under: the other trailing slash, the
    AMP page (``/amp``) and the mobile host (``m.``). Scheme and ``www.`` need no variant:
    the Wayback index ignores them.
    """
    bare = url.split("#", 1)[0].split("?", 1)[0]
    out = [url] if bare == url else [url, bare]
    if extended:
        from urllib.parse import urlunsplit

        p = urlsplit(bare)
        path = p.path.rstrip("/")
        host = p.netloc.removeprefix("www.")
        for variant in (urlunsplit((p.scheme, p.netloc, path if p.path.endswith("/") else path + "/", "", "")),
                        urlunsplit((p.scheme, p.netloc, path + "/amp", "", "")) if path and not path.endswith("/amp") else None,
                        urlunsplit((p.scheme, "m." + host, p.path, "", "")) if host and not host.startswith("m.") else None):
            if variant and variant not in out:
                out.append(variant)
    return out


def reachable(url: str, timeout: int = 15) -> bool:
    import requests

    try:
        return requests.head(url, timeout=timeout).status_code < 500
    except requests.RequestException:
        return False


@dataclass(frozen=True)
class Online:
    """Which services this machine reaches (Snellius compute nodes reach none). Checked one by
    one: the Wayback Machine is often down while the rest of the internet is not."""

    hub: bool        # huggingface.co: the releases, forecast-news, the language model
    wayback: bool    # web.archive.org: the captures step complete fetches

    @property
    def any(self) -> bool:
        return self.hub or self.wayback

    def __str__(self) -> str:
        if self.hub and self.wayback:
            return ""
        if not self.any:
            return "(no internet here)"
        return "(the Wayback Machine does not answer)" if self.hub else "(huggingface.co does not answer)"


def online() -> Online:
    return Online(hub=reachable("https://huggingface.co/"), wayback=reachable(WAYBACK))
