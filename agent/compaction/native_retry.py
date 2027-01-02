"""Bounded retry policy for the native ``compaction_trigger`` request (issue #192 P3).

The native checkpoint is a single, safely replayable request: transient transport errors and
429/5xx responses may be retried a couple of times within the attempt's total budget, while
auth/parameter errors fall back immediately. Cancellation is checked between attempts and
inside the backoff sleep so a user stop neither retries nor steps into a fallback summary.
"""

from __future__ import annotations

import time
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Optional

# Per-request no-progress window for the native checkpoint path (still clamped by the remaining
# total budget inside ``_CodexStreamGuard``).
NATIVE_NO_PROGRESS_SECONDS = 180.0
# Bounded retry backoff ladder; attempts beyond the ladder are clamped to the last value.
NATIVE_RETRY_BACKOFFS = (1.0, 3.0)
# Never honour a server Retry-After larger than this many seconds.
MAX_RETRY_AFTER_SECONDS = 30.0

_BACKOFF_POLL_SECONDS = 0.2

_RETRY_ERRNOS = frozenset({32, 54, 60, 104, 110})  # EPIPE, ECONNRESET (macOS/Linux), ETIMEDOUT (macOS=60, Linux=110)
_RETRY_TYPE_NAMES = frozenset({"APIConnectionError", "APITimeoutError"})


def _status_code(exc: BaseException) -> Optional[int]:
    for holder in (exc, getattr(exc, "response", None)):
        if holder is None:
            continue
        code = getattr(holder, "status_code", None)
        if isinstance(code, int) and not isinstance(code, bool):
            return code
    return None


def _is_http_error(exc: BaseException, names: tuple[str, ...]) -> bool:
    try:
        import httpx
    except Exception:
        return False
    types = tuple(getattr(httpx, name, None) for name in names)
    types = tuple(t for t in types if isinstance(t, type))
    return bool(types) and isinstance(exc, types)


def _exception_chain(exc: BaseException):
    """Yield *exc* and its ``__cause__``/``__context__`` chain without cycles."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for attr in ("__cause__", "__context__"):
            nxt = getattr(current, attr, None)
            if isinstance(nxt, BaseException) and id(nxt) not in seen:
                stack.append(nxt)


def classify_failure(exc: BaseException) -> str:
    """``'retry'`` for bounded-retryable transport/rate errors, else ``'fallback'``.

    Unclassified exceptions are conservatively ``'fallback'`` (never guessed retryable).
    SDK-wrapped connection/timeout errors are unwrapped: ``openai.responses.create`` commonly
    raises ``openai.APIConnectionError``/``APITimeoutError`` around ``httpx`` failures before a
    stream exists, not the raw ``httpx`` exception.
    """
    for current in _exception_chain(exc):
        if type(current).__name__ in _RETRY_TYPE_NAMES:
            return "retry"
        if isinstance(current, TimeoutError):
            return "retry"
        if _is_http_error(current, ("ReadError", "ConnectError", "ReadTimeout", "ConnectTimeout",
                                    "WriteError", "PoolTimeout", "RemoteProtocolError", "TimeoutException")):
            return "retry"
        code = _status_code(current)
        if code is not None:
            if code == 429 or 500 <= code <= 599:
                return "retry"
            return "fallback"
        if isinstance(current, OSError):
            return "retry" if getattr(current, "errno", None) in _RETRY_ERRNOS else "fallback"
    return "fallback"


def _header_retry_after(exc: BaseException) -> Optional[float]:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    if not headers:
        return None
    value: Any = None
    getter = getattr(headers, "get", None)
    if callable(getter):
        value = getter("retry-after")
        if value is None:
            value = getter("Retry-After")
    if value is None and isinstance(headers, dict):
        for key, raw in headers.items():
            if str(key).lower() == "retry-after":
                value = raw
                break
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except (TypeError, ValueError):
        try:
            when = parsedate_to_datetime(text)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = when.timestamp() - time.time()
        except Exception:
            return None
    if seconds != seconds or seconds == float("inf") or seconds == float("-inf"):
        return None
    return max(0.0, seconds)


def retry_delay(exc: BaseException, attempt: Any) -> float:
    """Backoff for retry *attempt* (0-based), honouring a bounded ``Retry-After`` header."""
    index = attempt if isinstance(attempt, int) and not isinstance(attempt, bool) and attempt >= 0 else 0
    base = float(NATIVE_RETRY_BACKOFFS[min(index, len(NATIVE_RETRY_BACKOFFS) - 1)])
    retry_after = _header_retry_after(exc)
    if retry_after is None:
        return base
    return max(base, min(retry_after, MAX_RETRY_AFTER_SECONDS))


def _interrupted(target: Any) -> bool:
    if getattr(target, "_interrupt_requested", False) is True:
        return True
    check: Optional[Callable[[], Any]] = getattr(target, "cancel_requested", None)
    if callable(check):
        try:
            return bool(check())
        except Exception:
            return False
    return False


def interruptible_backoff(target: Any, seconds: Any) -> bool:
    """Sleep up to *seconds*; return True immediately/early when *target* is interrupted."""
    if _interrupted(target):
        return True
    remaining = max(0.0, float(seconds or 0.0))
    if remaining <= 0:
        return _interrupted(target)
    deadline = time.monotonic() + remaining
    while True:
        if _interrupted(target):
            return True
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(_BACKOFF_POLL_SECONDS, left))


__all__ = [
    "NATIVE_NO_PROGRESS_SECONDS",
    "NATIVE_RETRY_BACKOFFS",
    "MAX_RETRY_AFTER_SECONDS",
    "classify_failure",
    "retry_delay",
    "interruptible_backoff",
]
