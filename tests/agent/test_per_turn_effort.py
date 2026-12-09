"""Tests for cache-preserving per-turn effort updates (Anthropic Messages & OpenAI Responses)."""
from __future__ import annotations

import pytest

from agent.anthropic_adapter import build_anthropic_kwargs
from agent.codex_responses_adapter import _chat_messages_to_responses_input
from agent.per_turn_effort import (
    ANTHROPIC_MID_EFFORT_BETA,
    current_history_effort,
    inject_effort_update,
    make_effort_update_message,
    supports_anthropic_mid_effort,
    supports_openai_mid_effort,
)


def test_model_support_matrix():
    for m in (
        "claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5-1",
        "claude-mythos-5-1", "claude-opus-5-5", "claude-opus-5",
        "claude-sonnet-5-5", "claude-haiku-5-5",
    ):
        assert supports_anthropic_mid_effort(m, thinking_type="adaptive")
        assert not supports_anthropic_mid_effort(m, thinking_type="disabled")
        assert not supports_anthropic_mid_effort(m, thinking_type="between_tools")

    assert not supports_anthropic_mid_effort("claude-fable-5", thinking_type="adaptive")
    assert not supports_anthropic_mid_effort("claude-sonnet-4-6", thinking_type="adaptive")

    assert supports_openai_mid_effort("gpt-6.2-astra", native_compaction=False)
    assert supports_openai_mid_effort("openai/gpt-6.2-sol", native_compaction=False)
    assert not supports_openai_mid_effort("gpt-6.2-astra", native_compaction=True)
    assert not supports_openai_mid_effort("gpt-5.4", native_compaction=False)


def test_inject_effort_update_guards():
    # No user turn yet -> do not inject
    msgs, injected = inject_effort_update([{"role": "system", "content": "sys"}], "high", initial_effort="low")
    assert not injected
    assert len(msgs) == 1

    # Same as initial -> no-op
    base = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
    msgs, injected = inject_effort_update(base, "low", initial_effort="low")
    assert not injected

    # Change -> injects marker
    msgs, injected = inject_effort_update(base, "high", initial_effort="low")
    assert injected
    assert current_history_effort(msgs, initial_effort="low") == "high"

    # Adjacent second change replaces trailing marker rather than duplicating
    msgs2, injected2 = inject_effort_update(msgs, "xhigh", initial_effort="low")
    assert injected2
    assert len(msgs2) == len(msgs)
    assert current_history_effort(msgs2, initial_effort="low") == "xhigh"


def test_anthropic_build_kwargs_emits_beta_and_preserves_top_level_effort():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Reply 1"},
        make_effort_update_message("high"),
        {"role": "user", "content": "Turn 2 hard"},
    ]
    kwargs = build_anthropic_kwargs(
        model="claude-opus-5-5",
        messages=messages,
        tools=None,
        max_tokens=1024,
        reasoning_config={"effort": "low"},
    )
    # Top-level effort stays constant so prompt cache prefix is preserved
    assert kwargs["output_config"] == {"effort": "low"}
    assert ANTHROPIC_MID_EFFORT_BETA in kwargs["extra_headers"]["anthropic-beta"]
    assert kwargs["messages"][2] == {"role": "system", "content": [], "output_config": {"effort": "high"}}
    assert kwargs["messages"][0]["role"] == "user"
    assert kwargs["messages"][3]["role"] == "user"


def test_anthropic_strips_effort_update_when_thinking_disabled_or_third_party():
    messages = [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Reply 1"},
        make_effort_update_message("high"),
        {"role": "user", "content": "Turn 2"},
    ]
    # Disabled thinking -> must strip update and NOT send beta header
    kwargs_off = build_anthropic_kwargs(
        model="claude-opus-5-5",
        messages=messages,
        tools=None,
        max_tokens=1024,
        reasoning_config={"enabled": False},
    )
    assert all(m.get("role") != "system" for m in kwargs_off["messages"])
    assert ANTHROPIC_MID_EFFORT_BETA not in (kwargs_off.get("extra_headers") or {}).get("anthropic-beta", "")

    # Third-party relay -> must strip update and NOT send beta header
    kwargs_3p = build_anthropic_kwargs(
        model="claude-opus-5-5",
        messages=messages,
        tools=None,
        max_tokens=1024,
        reasoning_config={"effort": "low"},
        base_url="http://127.0.0.1:4000",
    )
    assert all(m.get("role") != "system" for m in kwargs_3p["messages"])
    assert ANTHROPIC_MID_EFFORT_BETA not in (kwargs_3p.get("extra_headers") or {}).get("anthropic-beta", "")


def test_codex_responses_emits_configuration_update_for_gpt6_only():
    messages = [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Reply 1"},
        make_effort_update_message("high"),
        {"role": "user", "content": "Turn 2"},
    ]
    items = _chat_messages_to_responses_input(
        messages,
        current_issuer_model="gpt-6.2-astra",
        native_compaction_eligible=False,
    )
    assert {"type": "configuration_update", "reasoning": {"effort": "high"}} in items
    idx = items.index({"type": "configuration_update", "reasoning": {"effort": "high"}})
    assert items[idx + 1]["role"] == "user"

    # Native compaction active -> must omit configuration_update
    items_compact = _chat_messages_to_responses_input(
        messages,
        current_issuer_model="gpt-6.2-astra",
        native_compaction_eligible=True,
    )
    assert not any(i.get("type") == "configuration_update" for i in items_compact)

    # Non-GPT-6 model -> must omit configuration_update
    items_gpt5 = _chat_messages_to_responses_input(
        messages,
        current_issuer_model="gpt-5.4",
        native_compaction_eligible=False,
    )
    assert not any(i.get("type") == "configuration_update" for i in items_gpt5)
