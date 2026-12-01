"""Kanban time gates, DB side: ``not_before`` parking/release and ``set_task_dates``.

``not_before`` — a card with a future value is parked in ``scheduled`` (event ``not_before_wait``)
and released by the dispatcher tick / ``recompute_ready`` once the time passes, through the same
parent re-gate ``unblock_task`` uses. A ``scheduled`` card is only auto-released when its newest
parking event is ``not_before_wait``: a card parked by ``hermes kanban schedule`` (event
``scheduled``) waits for a human or its own agent, whatever ``not_before`` says.

``release_after`` is stored and exposed only; ``kanban_db.release_hold_active`` is the predicate
external merge/deploy scripts import.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound via ``_kb``.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Optional

import hermes_cli.kanban_db as _kb

NOT_BEFORE_WAIT = "not_before_wait"
UNSET: Any = object()  # distinguishes "leave the column alone" from "clear it" (None)


def _gate_park_payload(
    conn: sqlite3.Connection, task_id: str
) -> Optional[dict[str, Any]]:
    """Newest parking event's payload when the gate parked ``task_id``, else None.

    A card parked by ``hermes kanban schedule`` (event ``scheduled``) is never
    mistaken for a gate-parked one, whatever ``not_before`` says.
    """
    row = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? AND kind IN ('scheduled', ?) "
        "ORDER BY id DESC LIMIT 1",
        (task_id, NOT_BEFORE_WAIT),
    ).fetchone()
    if row is None or row["kind"] != NOT_BEFORE_WAIT:
        return None
    return _kb._json_dict(row["payload"])


def _gate_parked(conn: sqlite3.Connection, task_id: str) -> bool:
    return _gate_park_payload(conn, task_id) is not None


def park_for_not_before(
    conn: sqlite3.Connection,
    task_id: str,
    not_before: int,
    *,
    resume_status: Optional[str] = None,
) -> bool:
    """``todo``/``ready`` (unclaimed) -> ``scheduled`` until ``not_before``. Caller holds the txn.

    A ``todo`` card inherits its resume phase from its event history (e.g.
    ``descendant_invalidated`` leaves ``todo`` + ``resume_status: review``);
    a ``ready`` card resumes as ``ready``.
    """
    row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None:
        return False
    if resume_status is None:
        resume_status = (
            _kb._resume_status_from_events(conn, task_id)
            if row["status"] == "todo"
            else "ready"
        )
    cur = conn.execute(
        "UPDATE tasks SET status = 'scheduled' "
        "WHERE id = ? AND status IN ('todo', 'ready') AND claim_lock IS NULL",
        (task_id,),
    )
    if cur.rowcount != 1:
        return False
    _kb._append_event(
        conn,
        task_id,
        NOT_BEFORE_WAIT,
        {
            "not_before": int(not_before),
            "from_status": row["status"],
            "resume_status": resume_status,
        },
    )
    return True


def _release(
    conn: sqlite3.Connection,
    task_id: str,
    not_before: Optional[int],
    *,
    resume_status: str = "ready",
) -> Optional[str]:
    """``scheduled`` -> ready/todo/review (parent re-gated); the new status, None when the CAS lost."""
    landing_status = _kb._landing_status_after_parents(conn, task_id)
    new_status = (
        "review"
        if landing_status == "ready" and resume_status == "review"
        else landing_status
    )
    cur = conn.execute(
        "UPDATE tasks SET status = ? WHERE id = ? AND status = 'scheduled'",
        (new_status, task_id),
    )
    if cur.rowcount != 1:
        return None
    payload = {
        "reason": "not_before_reached",
        "not_before": not_before,
        "status": new_status,
    }
    if resume_status != "ready":
        payload["resume_status"] = resume_status
    _kb._append_event(conn, task_id, "released", payload)
    return new_status


def release_due(conn: sqlite3.Connection, now: Optional[int] = None) -> int:
    """Release every gate-parked ``scheduled`` card whose ``not_before`` has passed (or was
    cleared); returns the count. Caller holds the write txn."""
    now = int(time.time()) if now is None else int(now)
    rows = conn.execute(
        "SELECT id, not_before FROM tasks WHERE status = 'scheduled' AND claim_lock IS NULL "
        "AND (not_before IS NULL OR not_before <= ?)",
        (now,),
    ).fetchall()
    released = 0
    for row in rows:
        payload = _gate_park_payload(conn, row["id"])
        if payload is None:
            continue
        if (
            _release(
                conn,
                row["id"],
                row["not_before"],
                resume_status=payload.get("resume_status", "ready"),
            )
            is not None
        ):
            released += 1
    return released


def set_task_dates(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    not_before: Any = UNSET,
    release_after: Any = UNSET,
    now: Optional[int] = None,
) -> bool:
    """Set (epoch int) or clear (``None``) the time gates; ``UNSET`` leaves one alone.

    A future ``not_before`` parks a ``todo``/``ready`` card; moving it to the past (or clearing it)
    releases a card the gate itself parked. False when the task does not exist."""
    now = int(time.time()) if now is None else int(now)
    changes = {
        col: (None if val is None else int(val))
        for col, val in (("not_before", not_before), ("release_after", release_after))
        if val is not UNSET
    }
    with _kb.write_txn(conn):
        if (
            conn.execute("SELECT 1 FROM tasks WHERE id = ?", (task_id,)).fetchone()
            is None
        ):
            return False
        if not changes:
            return True
        sets = ", ".join(f"{col} = ?" for col in changes)
        conn.execute(
            f"UPDATE tasks SET {sets} WHERE id = ?", (*changes.values(), task_id)
        )
        _kb._append_event(conn, task_id, "dates_updated", dict(changes))
        if "not_before" in changes:
            nb = changes["not_before"]
            if nb is not None and nb > now:
                park_for_not_before(conn, task_id, nb)
            elif _kb._task_status(conn, task_id) == "scheduled":
                payload = _gate_park_payload(conn, task_id)
                if payload is not None:
                    _release(
                        conn,
                        task_id,
                        nb,
                        resume_status=payload.get("resume_status", "ready"),
                    )
        return True
