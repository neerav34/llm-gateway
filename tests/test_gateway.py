"""Characterization tests: pin what the gateway does today, with the PII shield off AND on.

Every test in the first half runs in both modes and must pass unchanged; that is the guarantee
that enabling the shield does not break existing behaviour. The second half tests the shield.
Providers, Redis and the vector store are stubbed; no real service is ever contacted.
"""

import importlib
import json

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.providers.base import ProviderError
from app.router import AllProvidersFailed

PAN = "ABCPE1234F"  # synthetic
PHONE = "+91 98765 43210"
HAS_SHIELD = hasattr(settings, "pii_shield")


class FakeRouter:
    """Stands in for the provider router: echoes the last user message."""

    def __init__(self):
        self.seen = []
        self.fail = False

    def _echo(self, request):
        self.seen.append([m.model_dump() for m in request.messages])
        return "You said: " + request.messages[-1].content

    async def chat_completion(self, request):
        text = self._echo(request)
        if self.fail:
            raise AllProvidersFailed([ProviderError("fake", "boom", status_code=502)])
        resp = {
            "id": "r1",
            "model": "fake-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
        }
        return "fake", resp, []

    async def chat_completion_stream(self, request):
        text = self._echo(request)
        if self.fail:
            raise AllProvidersFailed([ProviderError("fake", "boom", status_code=502)])

        def ev(obj):
            return f"data: {json.dumps(obj)}\n\n"

        base = {"id": "s1", "object": "chat.completion.chunk", "model": "fake-model"}
        events = [ev({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}}]})]
        for i in range(0, len(text), 4):  # 4-char pieces: tokens get split across events
            d = {"content": text[i : i + 4]}
            events.append(ev({**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]}))
        events.append(ev({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))
        usage = {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
        events.append(ev({**base, "choices": [], "usage": usage}))
        events.append("data: [DONE]\n\n")
        raw = "".join(events).encode()

        async def gen():
            for i in range(0, len(raw), 17):  # arbitrary byte boundaries, like aiter_bytes()
                yield raw[i : i + 17]

        return "fake", gen(), []


@pytest.fixture(params=["off", "on"])
def gw(request, monkeypatch):
    on = request.param == "on"
    if on and not HAS_SHIELD:
        pytest.skip("shield not integrated yet")
    if on:
        pytest.importorskip("pii_shield")
    if HAS_SHIELD:
        monkeypatch.setattr(settings, "pii_shield", on)
    import app.main as main

    main = importlib.reload(main)  # rebuild the app so the flag takes effect
    fake = FakeRouter()
    monkeypatch.setattr(main, "router", fake)
    main.fake, main.on = fake, on
    return main


def chat(main, content="hello there", stream=False, key="k1", **extra):
    body = {"messages": [{"role": "user", "content": content}], "stream": stream, **extra}
    return TestClient(main.app).post(
        "/v1/chat/completions", json=body, headers={"x-api-key": key}
    )


def stream_text(resp):
    out = ""
    for line in resp.text.splitlines():
        if line.startswith("data: {"):
            for c in json.loads(line[6:]).get("choices", []):
                out += c.get("delta", {}).get("content", "") or ""
    return out


# ---- behaviour that must be identical with the shield off and on ----------------------------
def test_health(gw):
    assert TestClient(gw.app).get("/health").json() == {"status": "ok"}


def test_non_stream_response_and_headers(gw):
    r = chat(gw)
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "You said: hello there"
    assert r.headers["x-gateway-provider"] == "fake"
    assert r.headers["x-gateway-cache"] == "BYPASS"
    assert "x-gateway-latency-ms" in r.headers
    assert int(r.headers["content-length"]) == len(r.content)


def test_stream_passthrough(gw):
    r = chat(gw, stream=True)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-gateway-provider"] == "fake"
    assert stream_text(r) == "You said: hello there"
    assert r.text.rstrip().endswith("data: [DONE]")
    assert '"usage"' in r.text  # the usage-only chunk (empty choices) still reaches the client


def test_all_providers_failed_is_502(gw):
    gw.fake.fail = True
    for stream in (False, True):
        r = chat(gw, stream=stream)
        assert r.status_code == 502 and r.json()["error"]["message"] == "all providers failed"


def test_rate_limit_429(gw, monkeypatch):
    async def deny(api_key):
        return False

    monkeypatch.setattr(gw.limiter, "check", deny)
    r = chat(gw)
    assert r.status_code == 429 and "retry-after" in r.headers
    assert gw.fake.seen == []  # nothing reached the provider


def test_validation_error_is_422(gw):
    r = TestClient(gw.app).post("/v1/chat/completions", json={"messages": "nope"})
    assert r.status_code == 422


def test_non_chat_routes_untouched(gw):
    r = TestClient(gw.app).get("/v1/usage")
    assert r.status_code == 200 and "totals" in r.json()


def test_usage_is_tracked_for_both_modes(gw):
    before = gw.usage_tracker.summary(api_key="uk")["totals"]["requests"]
    chat(gw, key="uk")
    chat(gw, key="uk", stream=True)
    assert gw.usage_tracker.summary(api_key="uk")["totals"]["requests"] == before + 2


def test_cache_hit_path(gw, monkeypatch):
    store = {}

    async def get(key):
        return store.get(key)

    async def set_(key, value):
        store[key] = value

    monkeypatch.setattr(type(gw.cache), "enabled", property(lambda self: True))
    monkeypatch.setattr(gw.cache, "get", get)
    monkeypatch.setattr(gw.cache, "set", set_)
    first, second = chat(gw), chat(gw)
    assert first.headers["x-gateway-cache"] == "MISS"
    assert second.headers["x-gateway-cache"] == "HIT"
    assert second.json() == first.json()
    assert len(gw.fake.seen) == 1  # second request never reached the provider


# ---- the shield itself ----------------------------------------------------------------------
PII = f"my pan is {PAN} and phone {PHONE}"


def test_shield_off_sends_raw_unchanged(gw):
    if gw.on:
        pytest.skip("off-mode check")
    r = chat(gw, PII)
    assert PAN in gw.fake.seen[-1][-1]["content"]
    assert "x-pii-shield-redactions" not in r.headers


def test_shield_on_provider_sees_tokens_client_sees_values(gw):
    if not gw.on:
        pytest.skip("on-mode check")
    r = chat(gw, PII)
    sent = gw.fake.seen[-1][-1]["content"]
    assert PAN not in sent and "98765" not in sent and "[PAN_1]" in sent
    assert r.json()["choices"][0]["message"]["content"] == f"You said: {PII}"
    assert r.headers["x-pii-shield-redactions"] == "2"
    assert int(r.headers["content-length"]) == len(r.content)


def test_shield_on_stream_restores_split_tokens(gw):
    if not gw.on:
        pytest.skip("on-mode check")
    r = chat(gw, PII, stream=True)
    assert PAN not in gw.fake.seen[-1][-1]["content"]
    assert stream_text(r) == f"You said: {PII}"
    assert r.text.rstrip().endswith("data: [DONE]")


def test_shield_on_history_is_redacted_consistently(gw):
    if not gw.on:
        pytest.skip("on-mode check")
    body = {
        "messages": [
            {"role": "user", "content": f"pan {PAN}"},
            {"role": "assistant", "content": f"noted {PAN}"},
            {"role": "user", "content": "what was it again?"},
        ]
    }
    TestClient(gw.app).post("/v1/chat/completions", json=body)
    sent = [m["content"] for m in gw.fake.seen[-1]]
    assert sent[:2] == ["pan [PAN_1]", "noted [PAN_1]"]


def test_shield_on_caches_and_vector_store_never_see_raw(gw, monkeypatch):
    if not gw.on:
        pytest.skip("on-mode check")
    store, vector_texts = {}, []

    async def get(key):
        return store.get(key)

    async def set_(key, value):
        store[key] = value

    async def sem_store(request, key):
        vector_texts.append(gw.semantic_cache._text(request))

    async def sem_lookup(request):
        vector_texts.append(gw.semantic_cache._text(request))

    monkeypatch.setattr(type(gw.cache), "enabled", property(lambda self: True))
    monkeypatch.setattr(type(gw.semantic_cache), "enabled", property(lambda self: True))
    monkeypatch.setattr(gw.cache, "get", get)
    monkeypatch.setattr(gw.cache, "set", set_)
    monkeypatch.setattr(gw.semantic_cache, "store", sem_store)
    monkeypatch.setattr(gw.semantic_cache, "lookup", sem_lookup)

    first, second = chat(gw, PII), chat(gw, PII)
    assert second.headers["x-gateway-cache"] == "HIT"
    stored = json.dumps(store) + " ".join(vector_texts)
    assert PAN not in stored and "98765" not in stored and "[PAN_1]" in stored
    # a cache hit is restored with the caller's own mapping
    assert second.json()["choices"][0]["message"]["content"] == f"You said: {PII}"
    assert first.json() == second.json()


def test_shield_on_request_without_pii_is_a_noop(gw):
    if not gw.on:
        pytest.skip("on-mode check")
    r = chat(gw, "nothing sensitive here")
    assert gw.fake.seen[-1][-1]["content"] == "nothing sensitive here"
    assert r.headers["x-pii-shield-redactions"] == "0"


def test_flag_on_without_the_package_refuses_to_start(monkeypatch):
    """Fail closed: never silently run without protection when it was asked for."""
    if not HAS_SHIELD:
        pytest.skip("shield not integrated yet")
    import sys

    monkeypatch.setattr(settings, "pii_shield", True)
    monkeypatch.setitem(sys.modules, "pii_shield", None)  # makes `import pii_shield` fail
    import app.main as main

    with pytest.raises(ImportError):
        importlib.reload(main)
    monkeypatch.setattr(settings, "pii_shield", False)
    importlib.reload(main)  # leave the module in a sane state for later tests


def test_shield_on_redacts_identifiers_typed_in_devanagari_digits(gw):
    if not gw.on:
        pytest.skip("on-mode check")
    from pii_shield.detectors.verhoeff import verhoeff_check_digit

    aadhaar = "29876543210" + verhoeff_check_digit("29876543210")
    raw = aadhaar.translate(str.maketrans("0123456789", "०१२३४५६७८९"))
    r = chat(gw, f"aadhaar {raw}")
    sent = gw.fake.seen[-1][-1]["content"]
    assert raw not in sent and "[AADHAAR_1]" in sent
    assert r.json()["choices"][0]["message"]["content"] == f"You said: aadhaar {raw}"
