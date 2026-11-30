"""Cache-preserving mid-conversation effort updates for Anthropic Messages and OpenAI Responses.

Both providers support changing reasoning effort mid-conversation WITHOUT busting the cached
prompt prefix, as long as the top-level effort stays constant and prior updates are replayed
in their original positions in history:

- Anthropic Messages (beta ``mid-conversation-output-config-2026-07-01``):
  ``{"role": "system", "content": [], "output_config": {"effort": level}}``
  Supported on Claude Fable/Mythos 5.1/5.2, Opus 5/5.5, Sonnet 5.5, Haiku 5.5 with adaptive thinking.
- OpenAI Responses (GPT-6 family, incompatible with native ``context_management`` compaction):
  ``{"type": "configuration_update", "reasoning": {"effort": level}}``

Internal Hermes history represents an effort transition as a lightweight system marker:
``{"role": "system", "content": "", "_hermes_effort_update": "<effort>"}``.
Unsupported models and endpoints drop the marker cleanly so they never receive an invalid field.
"""
from __future__ import annotations

from typing import Any, Optional

EFFORT_UPDATE_KEY = "_hermes_effort_update"
ANTHROPIC_MID_EFFORT_BETA = "mid-conversation-output-config-2026-07-01"

VALID_MID_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})

_ANTHROPIC_SUPPORTED_SUBSTRINGS = (
    "claude-fable-5-2", "claude-fable-5.2",
    "claude-mythos-5-2", "claude-mythos-5.2",
    "claude-fable-5-1", "claude-fable-5.1",
    "claude-mythos-5-1", "claude-mythos-5.1",
    "claude-opus-5-5", "claude-opus-5.5",
    "claude-opus-5",
    "claude-sonnet-5-5", "claude-sonnet-5.5",
    "claude-haiku-5-5", "claude-haiku-5.5",
)

_OPENAI_SUPPORTED_PREFIXES = ("gpt-6",)


def is_effort_update_message(msg: Any) -> bool:
    """Return True if ``msg`` is an internal Hermes per-turn effort marker."""
    return isinstance(msg, dict) and isinstance(msg.get(EFFORT_UPDATE_KEY), str)


def extract_effort_update(msg: Any) -> Optional[str]:
    """Return the normalized effort level from an effort marker, or None if invalid."""
    if not is_effort_update_message(msg):
        return None
    level = msg[EFFORT_UPDATE_KEY].strip().lower()
    return level if level in VALID_MID_EFFORTS else None


def make_effort_update_message(effort: str) -> dict[str, Any]:
    """Build an internal Hermes effort-transition marker for conversation history."""
    level = str(effort).strip().lower()
    if level not in VALID_MID_EFFORTS:
        raise ValueError(f"Unsupported mid-conversation effort: {effort!r}")
    return {"role": "system", "content": "", EFFORT_UPDATE_KEY: level}


def is_anthropic_effort_wire_message(msg: Any) -> bool:
    """Return True if ``msg`` is an Anthropic wire-level mid-conversation output_config item."""
    return (
        isinstance(msg, dict)
        and msg.get("role") == "system"
        and msg.get("content") == []
        and isinstance(msg.get("output_config"), dict)
        and "effort" in msg["output_config"]
    )


def supports_anthropic_mid_effort(model: Optional[str], *, thinking_type: str = "adaptive") -> bool:
    """True when ``model`` accepts in-history Anthropic ``output_config.effort`` updates."""
    if not model or thinking_type in ("disabled", "between_tools"):
        return False
    m = model.lower()
    return any(sub in m for sub in _ANTHROPIC_SUPPORTED_SUBSTRINGS)


def supports_openai_mid_effort(model: Optional[str], *, native_compaction: bool = False) -> bool:
    """True when ``model`` accepts OpenAI Responses ``configuration_update`` effort items."""
    if not model or native_compaction:
        return False
    m = model.lower().split("/")[-1]
    return any(m.startswith(prefix) for prefix in _OPENAI_SUPPORTED_PREFIXES)


def current_history_effort(messages: list[dict[str, Any]], initial_effort: str = "medium") -> str:
    """Return the active effort level implied by ``messages`` (or ``initial_effort``)."""
    active = str(initial_effort).strip().lower()
    for msg in messages:
        lvl = extract_effort_update(msg)
        if lvl:
            active = lvl
    return active


def inject_effort_update(
    messages: list[dict[str, Any]],
    desired_effort: Optional[str],
    *,
    initial_effort: str = "medium",
) -> tuple[list[dict[str, Any]], bool]:
    """Append an internal effort marker if ``desired_effort`` differs from the active level.

    Never injects before any user turn exists and never creates adjacent update markers
    (replaces a trailing marker instead). Returns ``(new_messages, injected)``.
    """
    if not desired_effort:
        return list(messages), False
    level = str(desired_effort).strip().lower()
    if level not in VALID_MID_EFFORTS:
        return list(messages), False
    out = list(messages)
    if not any(isinstance(m, dict) and m.get("role") == "user" for m in out):
        return out, False
    if current_history_effort(out, initial_effort=initial_effort) == level:
        return out, False
    marker = make_effort_update_message(level)
    if out and is_effort_update_message(out[-1]):
        out[-1] = marker
    else:
        out.append(marker)
    return out, True
