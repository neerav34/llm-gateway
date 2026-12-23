"""Startup/health check that each provider's configured model is still served."""

import asyncio

from fastapi.testclient import TestClient

from app import http
from app.providers.groq import GroqProvider


class FakeResp:
    def __init__(self, status, payload):
        self.status_code, self._p = status, payload

    def json(self):
        return self._p


class FakeClient:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc, self.calls = resp, exc, []

    async def get(self, url, **kw):
        self.calls.append(url)
        if self.exc:
            raise self.exc
        return self.resp


def check(monkeypatch, client, key="k"):
    monkeypatch.setattr(http, "_client", client)
    p = GroqProvider()
    monkeypatch.setattr(type(p), "api_key", property(lambda self: key))
    monkeypatch.setattr(type(p), "default_model", property(lambda self: "m-ok"))
    return asyncio.run(p.check_model())


def test_model_listed_is_ok(monkeypatch):
    c = FakeClient(FakeResp(200, {"data": [{"id": "m-ok"}, {"id": "other"}]}))
    r = check(monkeypatch, c)
    assert r["ok"] is True and r["provider"] == "groq" and r["model"] == "m-ok"
    assert c.calls[0].endswith("/models")


def test_model_missing_is_reported(monkeypatch):
    r = check(monkeypatch, FakeClient(FakeResp(200, {"data": [{"id": "other"}]})))
    assert r["ok"] is False and "not served" in r["detail"]


def test_http_error_and_network_error_are_reported_not_raised(monkeypatch):
    assert check(monkeypatch, FakeClient(FakeResp(401, {})))["ok"] is False
    import httpx

    assert check(monkeypatch, FakeClient(exc=httpx.ConnectError("boom")))["ok"] is False


def test_missing_key_skips_the_call(monkeypatch):
    c = FakeClient(FakeResp(200, {}))
    r = check(monkeypatch, c, key="")
    assert r["ok"] is False and "key" in r["detail"] and c.calls == []


def test_health_providers_route_and_plain_health_unchanged(monkeypatch):
    import app.main as main

    async def fake_check(self):
        return {"provider": self.name, "model": "x", "ok": True, "detail": ""}

    for p in main.router.providers:
        monkeypatch.setattr(type(p), "check_model", fake_check)
    c = TestClient(main.app)
    assert c.get("/health").json() == {"status": "ok"}
    body = c.get("/health/providers").json()
    assert [x["provider"] for x in body["providers"]] == ["groq", "openrouter"]
    assert body["ok"] is True
    calls = []

    async def counting(self):
        calls.append(1)
        return {"provider": self.name, "model": "x", "ok": True, "detail": ""}

    for p in main.router.providers:
        monkeypatch.setattr(type(p), "check_model", counting)
    c.get("/health/providers")
    c.get("/health/providers")
    assert len(calls) == 0  # second call within 30s is served from cache; first was cached above
