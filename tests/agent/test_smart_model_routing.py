from agent.smart_model_routing import choose_cheap_model_route, choose_coding_model_route


_BASE_CONFIG = {
    "enabled": True,
    "cheap_model": {
        "provider": "openrouter",
        "model": "google/gemini-2.5-flash",
    },
    "coding_model": {
        "provider": "openai-codex",
        "model": "gpt-5.3-codex",
    },
}


def test_returns_none_when_disabled():
    cfg = {**_BASE_CONFIG, "enabled": False}
    assert choose_cheap_model_route("what time is it in tokyo?", cfg) is None


def test_routes_short_simple_prompt():
    result = choose_cheap_model_route("what time is it in tokyo?", _BASE_CONFIG)
    assert result is not None
    assert result["provider"] == "openrouter"
    assert result["model"] == "google/gemini-2.5-flash"
    assert result["routing_reason"] == "simple_turn"


def test_routes_explicit_coding_prefix_to_codex():
    result = choose_coding_model_route("coding: 帮我修一下 dashboard 的 bug", _BASE_CONFIG)
    assert result is not None
    assert result["provider"] == "openai-codex"
    assert result["model"] == "gpt-5.3-codex"
    assert result["routing_reason"] == "coding_turn"


def test_routes_unprefixed_coding_prompt_to_codex():
    result = choose_coding_model_route("帮我修一下 dashboard 的 bug，并补一个测试", _BASE_CONFIG)
    assert result is not None
    assert result["provider"] == "openai-codex"
    assert result["model"] == "gpt-5.3-codex"


def test_does_not_route_general_question_to_codex():
    assert choose_coding_model_route("what time is it in tokyo?", _BASE_CONFIG) is None


def test_does_not_route_code_explanation_prompt_to_codex():
    assert choose_coding_model_route("解释一下这段代码是什么意思", _BASE_CONFIG) is None


def test_does_not_route_repo_visibility_question_to_codex():
    assert choose_coding_model_route("你能看到这个 repo 里的代码吗？", _BASE_CONFIG) is None


def test_does_not_route_code_review_chat_to_codex_without_execution_signal():
    assert choose_coding_model_route("帮我看看这段函数在做什么", _BASE_CONFIG) is None


def test_skips_long_prompt():
    prompt = "please summarize this carefully " * 20
    assert choose_cheap_model_route(prompt, _BASE_CONFIG) is None


def test_skips_code_like_prompt():
    prompt = "debug this traceback: ```python\nraise ValueError('bad')\n```"
    assert choose_cheap_model_route(prompt, _BASE_CONFIG) is None


def test_skips_tool_heavy_prompt_keywords():
    prompt = "implement a patch for this docker error"
    assert choose_cheap_model_route(prompt, _BASE_CONFIG) is None


def test_resolve_turn_route_falls_back_to_primary_when_route_runtime_cannot_be_resolved(monkeypatch):
    from agent.smart_model_routing import resolve_turn_route

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("bad route")),
    )
    result = resolve_turn_route(
        "what time is it in tokyo?",
        _BASE_CONFIG,
        {
            "model": "anthropic/claude-sonnet-4",
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_mode": "chat_completions",
            "api_key": "sk-primary",
        },
    )
    assert result["model"] == "anthropic/claude-sonnet-4"
    assert result["runtime"]["provider"] == "openrouter"
    assert result["label"] is None


def test_resolve_turn_route_prefers_coding_route_over_cheap_route(monkeypatch):
    from agent.smart_model_routing import resolve_turn_route

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kwargs: {
            "provider": kwargs.get("requested"),
            "base_url": "https://chatgpt.com/backend-api/codex",
            "api_mode": "codex_responses",
            "api_key": "codex-token",
            "command": None,
            "args": [],
            "credential_pool": None,
        },
    )

    result = resolve_turn_route(
        "coding: 帮我修一下 dashboard 的 bug",
        _BASE_CONFIG,
        {
            "model": "qwen/qwen3.5-35b-a3b",
            "provider": "custom",
            "base_url": "http://127.0.0.1:1234/v1",
            "api_mode": "chat_completions",
            "api_key": "sk-primary",
        },
    )
    assert result["model"] == "gpt-5.3-codex"
    assert result["runtime"]["provider"] == "openai-codex"
    assert "coding" in (result["label"] or "").lower()
