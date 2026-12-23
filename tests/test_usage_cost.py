from app.usage import estimate_cost


def test_current_groq_model_has_a_price():
    # 1M prompt + 1M completion tokens at $0.075 in / $0.30 out
    assert estimate_cost("openai/gpt-oss-20b", 1_000_000, 1_000_000) == 0.375


def test_unknown_model_costs_zero():
    assert estimate_cost("some/free-model:free", 1000, 1000) == 0.0
