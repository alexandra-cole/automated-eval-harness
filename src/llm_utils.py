"""Retry with exponential backoff + jitter for OpenAI calls (avoids 429 storms in CI)."""
from __future__ import annotations

import asyncio
import random
from typing import Awaitable, Callable, TypeVar

from src.config import MAX_RETRIES

T = TypeVar("T")


def _is_retryable(exc: Exception) -> bool:
    try:
        import openai
    except ImportError:  # pragma: no cover
        return False
    return isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ),
    )


async def call_with_backoff(fn: Callable[[], Awaitable[T]], *, retries: int = MAX_RETRIES) -> T:
    delay = 1.0
    for attempt in range(retries + 1):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001
            if attempt >= retries or not _is_retryable(exc):
                raise
            await asyncio.sleep(delay + random.uniform(0, 0.5))
            delay = min(delay * 2, 20.0)
    raise RuntimeError("unreachable")
