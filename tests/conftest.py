"""Test isolation. Runs before `app` is imported, so settings never see real keys or services."""

import os
import tempfile

for _k in (
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "UPSTASH_REDIS_REST_URL",
    "UPSTASH_REDIS_REST_TOKEN",
    "UPSTASH_VECTOR_REST_URL",
    "UPSTASH_VECTOR_REST_TOKEN",
):
    os.environ[_k] = ""  # an empty env var overrides the same key in .env
os.environ["USAGE_DB_PATH"] = tempfile.mkstemp(suffix=".db")[1]

import httpx  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    async def blocked(self, request, **kw):
        raise AssertionError(f"test tried to make a real HTTP call to {request.url}")

    monkeypatch.setattr(httpx.AsyncClient, "send", blocked)
