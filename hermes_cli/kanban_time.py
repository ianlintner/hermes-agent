"""Time-gate input/output helpers for the kanban ``not_before`` / ``release_after`` card fields.

Pure functions (no DB): ``parse_when`` turns the user-facing ``<when>`` syntax into unix epoch
seconds (UTC); ``iso_local`` and ``task_time_fields`` render them back for ``show``/``list --json``
and the agent tools. The DB side lives in ``kanban_db_time``.
"""

from __future__ import annotations

import re
import time
from datetime import datetime, tzinfo
from typing import Any, Optional

_RELATIVE = re.compile(r"^\+(\d+(?:\.\d+)?)([smhdw])$")
_RELATIVE_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}

WHEN_SYNTAX = (
    "ISO-8601 (2026-12-01T02:00, '2026-12-01 02:00-06:00', 2026-12-01 = local midnight) "
    "or relative (+30m, +2h, +3d)"
)


def parse_when(
    value: Any, *, now: Optional[int] = None, tz: Optional[tzinfo] = None
) -> int:
    """``<when>`` -> unix epoch seconds. Naive ISO times are read in ``tz`` (default: the host's
    local zone); a past time is valid (it means "eligible now"). ValueError names the accepted
    syntax when ``value`` does not parse."""
    text = str(value).strip() if value is not None else ""
    if not text:
        raise ValueError(f"empty time; expected {WHEN_SYNTAX}")
    rel = _RELATIVE.match(text.lower())
    if rel:
        base = int(time.time()) if now is None else int(now)
        try:
            return base + int(float(rel.group(1)) * _RELATIVE_SECONDS[rel.group(2)])
        except OverflowError:
            raise ValueError(
                f"time out of range: {text!r}; expected {WHEN_SYNTAX}"
            ) from None
    try:
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = (
                parsed.replace(tzinfo=tz) if tz is not None else parsed.astimezone()
            )
        return int(parsed.timestamp())
    except (ValueError, OverflowError):
        raise ValueError(
            f"cannot parse time {text!r}; expected {WHEN_SYNTAX}"
        ) from None


def iso_local(ts: Optional[int]) -> Optional[str]:
    """Epoch -> ISO-8601 string in the host's local zone (``None`` stays ``None``)."""
    if ts is None:
        return None
    return datetime.fromtimestamp(int(ts)).astimezone().isoformat(timespec="seconds")


def task_time_fields(task: Any) -> dict[str, Any]:
    """The four JSON keys every surface exposes for a task's time gates."""
    nb, ra = getattr(task, "not_before", None), getattr(task, "release_after", None)
    return {
        "not_before": nb,
        "not_before_iso": iso_local(nb),
        "release_after": ra,
        "release_after_iso": iso_local(ra),
    }


def short_marker(ts: int) -> str:
    """``⏳ 12-01 02:00`` — the compact ``list`` marker for a future ``not_before``."""
    return "⏳ " + time.strftime("%m-%d %H:%M", time.localtime(ts))
