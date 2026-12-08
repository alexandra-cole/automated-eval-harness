import asyncio

import pytest

from src.config import make_async_client, resolve_mode
from src.judge import make_judge


@pytest.fixture  # function scope: each test gets a fresh client
def judge():
    """The judge under test: the OpenAI judge when OPENAI_API_KEY is set (CI),
    otherwise the deterministic offline rubric judge.

    Function-scoped on purpose: every test calls asyncio.run(), which creates and then
    closes its own event loop. An AsyncOpenAI client shared across tests keeps its HTTP
    connection pool bound to the first loop, so the second test fails with
    "RuntimeError: Event loop is closed"."""
    mode = resolve_mode()
    client = make_async_client() if mode == "live" else None
    return make_judge(mode, client)


@pytest.fixture
def run_async():
    return asyncio.run
