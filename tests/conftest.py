import asyncio

import pytest

from src.config import make_async_client, resolve_mode
from src.judge import make_judge


@pytest.fixture(scope="session")
def judge():
    """The judge under test: the OpenAI judge when OPENAI_API_KEY is set (CI),
    otherwise the deterministic offline rubric judge."""
    mode = resolve_mode()
    client = make_async_client() if mode == "live" else None
    return make_judge(mode, client)


@pytest.fixture
def run_async():
    return asyncio.run
