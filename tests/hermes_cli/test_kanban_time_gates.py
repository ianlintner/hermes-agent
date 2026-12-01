"""Kanban time gates: ``not_before`` (backlog until) and ``release_after`` (hold release).

Time is injected (``now=``) everywhere; nothing sleeps.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from hermes_cli import kanban as kb_cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_time as kbt
from hermes_cli.kanban_time import iso_local, parse_when

HOUR = 3600
T0 = 1_800_000_000  # fixed "now" for the injectable-clock tests


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.discard(str(kb.kanban_db_path(board="default").resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c


def _events(conn, tid):
    return [e.kind for e in kb.list_events(conn, tid)]


# --- parser (pure) -----------------------------------------------------------

LOCAL = timezone(timedelta(hours=-6))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("2026-12-01T02:00", datetime(2026, 12, 1, 2, 0, tzinfo=LOCAL)),
        ("2026-12-01 02:00", datetime(2026, 12, 1, 2, 0, tzinfo=LOCAL)),
        (
            "2026-12-01",
            datetime(2026, 12, 1, 0, 0, tzinfo=LOCAL),
        ),  # date-only = local midnight
        ("2026-12-01 02:00-06:00", datetime(2026, 12, 1, 2, 0, tzinfo=LOCAL)),
        (
            "2026-12-01T08:00:00Z",
            datetime(2026, 12, 1, 2, 0, tzinfo=LOCAL),
        ),  # tz-aware wins over tz=
        (
            "2026-12-01T02:00+02:00",
            datetime(2026, 12, 1, 2, 0, tzinfo=timezone(timedelta(hours=2))),
        ),
    ],
)
def test_parse_when_iso(text, expected):
    assert parse_when(text, tz=LOCAL) == int(expected.timestamp())


@pytest.mark.parametrize(
    "text,delta",
    [
        ("+30m", 1800),
        ("+2h", 2 * HOUR),
        ("+3d", 3 * 86400),
        ("+45s", 45),
        ("+1w", 7 * 86400),
        ("+1.5h", 5400),
        ("  +2H ", 2 * HOUR),
    ],
)
def test_parse_when_relative(text, delta):
    assert parse_when(text, now=T0) == T0 + delta


def test_parse_when_naive_uses_host_local_zone_by_default():
    # No tz given: the naive time is read in the host zone, i.e. matches astimezone().
    want = int(datetime(2026, 12, 1, 2, 0).astimezone().timestamp())
    assert parse_when("2026-12-01T02:00") == want


def test_parse_when_past_is_allowed():
    assert parse_when("2001-01-01", tz=UTC) < T0


@pytest.mark.parametrize(
    "bad",
    ["", "   ", "tomorrow", "+h", "+3x", "2026-13-45", "12/01/2026", None, "+-2h"],
)
def test_parse_when_rejects_garbage(bad):
    with pytest.raises(ValueError, match="expected"):
        parse_when(bad)


def test_parse_when_overflow_is_a_parse_error():
    with pytest.raises(ValueError, match="expected"):
        parse_when("+" + "9" * 400 + "d")


def test_iso_local_roundtrip():
    assert iso_local(None) is None
    assert parse_when(iso_local(T0)) == T0


# --- migration ---------------------------------------------------------------


def test_migration_adds_columns_to_old_schema_db(kanban_home):
    path = kb.kanban_db_path(board="default")
    with kbc.connect() as c:
        tid = kb.create_task(c, title="old card", assignee="a")
        c.execute("ALTER TABLE tasks DROP COLUMN not_before")
        c.execute("ALTER TABLE tasks DROP COLUMN release_after")
        c.commit()
        assert "not_before" not in {r[1] for r in c.execute("PRAGMA table_info(tasks)")}
    kb._INITIALIZED_PATHS.discard(str(path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(tasks)")}
        assert {"not_before", "release_after"} <= cols
        task = kb.get_task(c, tid)
        assert (task.status, task.not_before, task.release_after) == (
            "ready",
            None,
            None,
        )
        assert kbt.set_task_dates(c, tid, release_after=T0 + HOUR)


# --- create / claim gate ------------------------------------------------------


def test_create_without_gates_is_unchanged(conn):
    tid = kb.create_task(conn, title="plain", assignee="a")
    task = kb.get_task(conn, tid)
    assert (task.status, task.not_before, task.release_after) == ("ready", None, None)
    assert "not_before_wait" not in _events(conn, tid)


def test_create_with_future_not_before_parks_in_scheduled(conn):
    nb = parse_when("+2h")
    tid = kb.create_task(conn, title="later", assignee="a", not_before=nb)
    task = kb.get_task(conn, tid)
    assert task.status == "scheduled" and task.not_before == nb
    ev = [e for e in kb.list_events(conn, tid) if e.kind == "not_before_wait"]
    assert ev and ev[-1].payload["not_before"] == nb


def test_create_with_past_not_before_is_immediately_ready(conn):
    tid = kb.create_task(conn, title="past", assignee="a", not_before=T0 - HOUR)
    # a real now is far past T0-1h only if T0 is old; use an unmistakably past value instead
    tid = kb.create_task(conn, title="past2", assignee="a", not_before=1)
    assert kb.get_task(conn, tid).status == "ready"


def test_future_not_before_card_is_not_claimable_or_dispatched(conn):
    tid = kb.create_task(
        conn, title="later", assignee="a", not_before=parse_when("+2h")
    )
    assert kb.claim_task(conn, tid) is None
    assert [r["id"] for r in kbd._lane_rows(conn, "ready")] == []
    assert kb.get_task(conn, tid).status == "scheduled"


def test_claim_cas_refuses_a_ready_card_with_future_not_before(conn):
    """Defence in depth: even a ``ready`` card (e.g. manually unblocked) is not claimable."""
    tid = kb.create_task(conn, title="x", assignee="a")
    conn.execute(
        "UPDATE tasks SET not_before = ? WHERE id = ?", (parse_when("+2h"), tid)
    )
    conn.commit()
    assert kb.claim_task(conn, tid) is None
    assert kbd._lane_rows(conn, "ready") == []
    # ...and once the gate is in the past it claims normally
    conn.execute("UPDATE tasks SET not_before = 1 WHERE id = ?", (tid,))
    conn.commit()
    assert kb.claim_task(conn, tid) is not None


# --- release on tick ----------------------------------------------------------


def test_tick_releases_parked_card_after_time_passes(conn):
    tid = kb.create_task(conn, title="later", assignee="a", not_before=T0 + 2 * HOUR)
    # card was created against the real clock; park it explicitly relative to T0
    conn.execute("UPDATE tasks SET status = 'scheduled' WHERE id = ?", (tid,))
    conn.commit()
    assert kb.recompute_ready(conn, now=T0 + HOUR) == 0
    assert kb.get_task(conn, tid).status == "scheduled"
    assert kb.recompute_ready(conn, now=T0 + 2 * HOUR) == 1
    assert kb.get_task(conn, tid).status == "ready"
    released = [e for e in kb.list_events(conn, tid) if e.kind == "released"]
    assert released and released[-1].payload["reason"] == "not_before_reached"


def test_gate_release_preserves_review_phase_from_blocked(conn):
    """Release replays ``unblock_task``'s phase: review -> review, not review -> ready."""
    control = kb.create_task(conn, title="control", assignee="a")
    gated = kb.create_task(conn, title="gated", assignee="a")
    for tid, nb in ((control, None), (gated, T0 + 2 * HOUR)):
        kb._append_event(conn, tid, "crashed", {"source_status": "review"})
        conn.execute(
            "UPDATE tasks SET status = 'blocked', not_before = ? WHERE id = ?",
            (nb, tid),
        )
    conn.commit()

    assert kb.recompute_ready(conn, now=T0) == 1  # control promoted, gated parked
    assert kb.get_task(conn, control).status == "review"
    assert kb.get_task(conn, gated).status == "scheduled"
    parked = [e for e in kb.list_events(conn, gated) if e.kind == "not_before_wait"]
    assert parked[-1].payload["resume_status"] == "review"

    assert kb.recompute_ready(conn, now=T0 + 2 * HOUR) == 1
    assert kb.get_task(conn, gated).status == "review"
    released = [e for e in kb.list_events(conn, gated) if e.kind == "released"]
    assert released[-1].payload["resume_status"] == "review"


def test_clearing_not_before_releases_gated_review_card(conn):
    tid = kb.create_task(conn, title="gated", assignee="a")
    kb._append_event(conn, tid, "crashed", {"source_status": "review"})
    conn.execute(
        "UPDATE tasks SET status = 'blocked', not_before = ? WHERE id = ?",
        (T0 + 2 * HOUR, tid),
    )
    conn.commit()
    assert kb.recompute_ready(conn, now=T0) == 0
    assert kb.get_task(conn, tid).status == "scheduled"
    assert kbt.set_task_dates(conn, tid, not_before=None, now=T0)
    assert kb.get_task(conn, tid).status == "review"


def test_release_lands_in_todo_when_parent_not_done(conn):
    parent = kb.create_task(conn, title="parent", assignee="a")
    child = kb.create_task(
        conn, title="child", assignee="a", parents=[parent], not_before=T0 + HOUR
    )
    conn.execute("UPDATE tasks SET status = 'scheduled' WHERE id = ?", (child,))
    conn.commit()
    kb.recompute_ready(conn, now=T0 + 2 * HOUR)
    assert kb.get_task(conn, child).status == "todo"
    # parent finishes -> normal promotion path takes over (gate is elapsed on the real clock)
    conn.execute("UPDATE tasks SET not_before = 1 WHERE id = ?", (child,))
    conn.commit()
    kb.claim_task(conn, parent)
    kb.complete_task(conn, parent, result="ok")
    assert kb.get_task(conn, child).status == "ready"


def test_todo_card_with_future_not_before_parks_instead_of_promoting(conn):
    parent = kb.create_task(conn, title="parent", assignee="a")
    child = kb.create_task(
        conn,
        title="child",
        assignee="a",
        parents=[parent],
        not_before=parse_when("+3h"),
    )
    assert kb.get_task(conn, child).status == "scheduled"
    # when the parent finishes while the gate still holds, the child must not become ready
    kb.claim_task(conn, parent)
    kb.complete_task(conn, parent, result="ok")
    assert kb.get_task(conn, child).status in {"scheduled", "todo"}
    assert kb.claim_task(conn, child) is None


def test_manual_schedule_without_not_before_is_never_auto_released(conn):
    tid = kb.create_task(conn, title="pr pause", assignee="a")
    assert kb.schedule_task(conn, tid, reason="waiting on review")
    assert kb.get_task(conn, tid).status == "scheduled"
    assert kb.recompute_ready(conn, now=T0 + 10 * 365 * 86400) == 0
    assert kb.get_task(conn, tid).status == "scheduled"


def test_manual_schedule_with_elapsed_not_before_is_not_auto_released(conn):
    """A human/agent ``schedule`` wins over the gate: the gate only owns cards it parked."""
    tid = kb.create_task(
        conn, title="x", assignee="a", not_before=1
    )  # elapsed => ready
    assert kb.schedule_task(conn, tid, reason="manual pause")
    assert kb.recompute_ready(conn, now=T0) == 0
    assert kb.get_task(conn, tid).status == "scheduled"


def test_manual_unblock_still_works_on_a_gate_parked_card(conn):
    tid = kb.create_task(conn, title="x", assignee="a", not_before=parse_when("+2h"))
    assert kb.unblock_task(conn, tid)
    assert kb.get_task(conn, tid).status == "ready"
    assert kb.claim_task(conn, tid) is None  # still gated at the claim


def test_dispatch_once_releases_due_cards(conn):
    tid = kb.create_task(conn, title="x", assignee="a", not_before=parse_when("+2h"))
    conn.execute("UPDATE tasks SET not_before = 1 WHERE id = ?", (tid,))
    conn.commit()
    kbd.dispatch_once(conn, dry_run=True)
    assert kb.get_task(conn, tid).status == "ready"


# --- set-dates ----------------------------------------------------------------


def test_set_dates_future_parks_and_clear_releases(conn):
    tid = kb.create_task(conn, title="x", assignee="a")
    assert kbt.set_task_dates(conn, tid, not_before=T0 + 2 * HOUR, now=T0)
    task = kb.get_task(conn, tid)
    assert (task.status, task.not_before) == ("scheduled", T0 + 2 * HOUR)
    assert kbt.set_task_dates(conn, tid, not_before=None, now=T0)
    task = kb.get_task(conn, tid)
    assert (task.status, task.not_before) == ("ready", None)
    assert {"dates_updated", "not_before_wait", "released"} <= set(_events(conn, tid))


def test_set_dates_preserves_review_phase_of_a_todo_card(conn):
    """Set-dates must not demote a ``todo`` card waiting for review into ``ready``."""
    control = kb.create_task(conn, title="control", assignee="a")
    gated = kb.create_task(conn, title="gated", assignee="a")
    for tid in (control, gated):
        # ``descendant_invalidated`` leaves exactly this state behind.
        conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (tid,))
        kb._append_event(
            conn, tid, "status", {"status": "todo", "resume_status": "review"}
        )
    conn.commit()

    assert kbt.set_task_dates(conn, gated, not_before=T0 + 2 * HOUR, now=T0)
    assert kb.get_task(conn, gated).status == "scheduled"
    parked = [e for e in kb.list_events(conn, gated) if e.kind == "not_before_wait"]
    assert parked[-1].payload["resume_status"] == "review"

    assert kb.recompute_ready(conn, now=T0) == 1  # control promotes, gated stays parked
    assert kb.get_task(conn, control).status == "review"
    assert kb.get_task(conn, gated).status == "scheduled"

    assert kb.recompute_ready(conn, now=T0 + 3 * HOUR) == 1
    assert kb.get_task(conn, gated).status == "review"
    released = [e for e in kb.list_events(conn, gated) if e.kind == "released"]
    assert released[-1].payload["resume_status"] == "review"


def test_set_dates_clear_releases_todo_review_card(conn):
    tid = kb.create_task(conn, title="gated", assignee="a")
    conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (tid,))
    kb._append_event(conn, tid, "status", {"status": "todo", "resume_status": "review"})
    conn.commit()
    assert kbt.set_task_dates(conn, tid, not_before=T0 + 2 * HOUR, now=T0)
    assert kb.get_task(conn, tid).status == "scheduled"
    assert kbt.set_task_dates(conn, tid, not_before=None, now=T0)
    assert kb.get_task(conn, tid).status == "review"


def test_set_dates_past_time_releases_gate_parked_card(conn):
    tid = kb.create_task(conn, title="x", assignee="a", not_before=parse_when("+2h"))
    assert kbt.set_task_dates(conn, tid, not_before=T0, now=T0 + 1)
    assert kb.get_task(conn, tid).status == "ready"


def test_set_dates_does_not_release_a_manually_scheduled_card(conn):
    tid = kb.create_task(conn, title="x", assignee="a")
    kb.schedule_task(conn, tid, reason="manual")
    kbt.set_task_dates(conn, tid, not_before=None)
    assert kb.get_task(conn, tid).status == "scheduled"


def test_set_dates_leaves_running_cards_running(conn):
    tid = kb.create_task(conn, title="x", assignee="a")
    kb.claim_task(conn, tid)
    kbt.set_task_dates(conn, tid, not_before=parse_when("+2h"))
    task = kb.get_task(conn, tid)
    assert task.status == "running" and task.not_before is not None


def test_set_dates_only_touches_named_columns(conn):
    tid = kb.create_task(conn, title="x", assignee="a", release_after=T0 + HOUR)
    kbt.set_task_dates(conn, tid, not_before=1)
    task = kb.get_task(conn, tid)
    assert (task.not_before, task.release_after) == (1, T0 + HOUR)
    kbt.set_task_dates(conn, tid, release_after=None)
    assert kb.get_task(conn, tid).release_after is None


def test_set_dates_unknown_task(conn):
    assert kbt.set_task_dates(conn, "t_nope", not_before=1) is False


# --- release_after ------------------------------------------------------------


def test_release_after_is_stored_and_does_not_affect_dispatch(conn):
    tid = kb.create_task(conn, title="x", assignee="a", release_after=parse_when("+5h"))
    task = kb.get_task(conn, tid)
    assert task.status == "ready" and task.release_after is not None
    assert kb.claim_task(conn, tid) is not None


def test_release_hold_active():
    class T:  # any object with the attribute
        release_after = T0 + HOUR

    assert kb.release_hold_active(T, now=T0) is True
    assert kb.release_hold_active(T, now=T0 + HOUR) is False
    assert kb.release_hold_active({"release_after": None}, now=T0) is False
    assert kb.release_hold_active({"release_after": T0 + 1}, now=T0) is True


def test_release_hold_active_accepts_task_and_row(conn):
    tid = kb.create_task(conn, title="x", assignee="a", release_after=parse_when("+5h"))
    assert kb.release_hold_active(kb.get_task(conn, tid)) is True
    row = conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert kb.release_hold_active(row) is True
    assert kb.release_hold_active(row, now=parse_when("+6h")) is False


def test_worker_context_mentions_release_hold(conn):
    tid = kb.create_task(conn, title="x", assignee="a", release_after=parse_when("+5h"))
    ctx = kb.build_worker_context(conn, tid)
    assert "Release hold ACTIVE" in ctx and "do not merge, deploy" in ctx
    plain = kb.create_task(conn, title="y", assignee="a")
    assert "Release hold" not in kb.build_worker_context(conn, plain)
    lapsed = kb.create_task(conn, title="z", assignee="a", release_after=1)
    assert "Release hold passed" in kb.build_worker_context(conn, lapsed)


# --- CLI + JSON output --------------------------------------------------------


def _run(argv, capsys):
    from hermes_cli.kanban_parser import build_parser

    root = argparse.ArgumentParser(prog="hermes")
    build_parser(root.add_subparsers(dest="command"))
    args = root.parse_args(["kanban", *argv])
    rc = kb_cli.kanban_command(args)
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_cli_create_with_dates_json(kanban_home, capsys):
    rc, out, _ = _run(
        [
            "create",
            "gated",
            "--assignee",
            "a",
            "--not-before",
            "+2h",
            "--release-after",
            "2099-01-01",
            "--json",
        ],
        capsys,
    )
    assert rc == 0
    d = json.loads(out)
    assert d["status"] == "scheduled"
    assert isinstance(d["not_before"], int) and d["not_before_iso"] == iso_local(
        d["not_before"]
    )
    assert d["release_after_iso"].startswith("2099-01-01T00:00:00")


def test_cli_create_rejects_bad_time(kanban_home, capsys):
    rc, _, err = _run(["create", "x", "--not-before", "someday"], capsys)
    assert rc == 2 and "cannot parse time" in err


def test_cli_show_and_list_json_fields(kanban_home, capsys):
    _, out, _ = _run(
        ["create", "g", "--assignee", "a", "--not-before", "+2h", "--json"], capsys
    )
    tid = json.loads(out)["id"]
    _, out, _ = _run(["show", tid, "--json"], capsys)
    task = json.loads(out)["task"]
    assert (
        task["not_before"] and task["not_before_iso"] and task["release_after"] is None
    )
    assert task["release_after_iso"] is None
    _, out, _ = _run(["list", "--json"], capsys)
    row = next(t for t in json.loads(out) if t["id"] == tid)
    assert row["not_before"] == task["not_before"] and "release_after_iso" in row


def test_cli_list_and_show_human_markers(kanban_home, capsys):
    _, out, _ = _run(
        [
            "create",
            "g",
            "--assignee",
            "a",
            "--not-before",
            "+2h",
            "--release-after",
            "+5h",
            "--json",
        ],
        capsys,
    )
    tid = json.loads(out)["id"]
    _, out, _ = _run(["list"], capsys)
    assert "⏳" in out
    _, out, _ = _run(["show", tid], capsys)
    assert "not before" in out and "(waiting)" in out and "(hold active)" in out


def test_cli_set_dates_bulk_set_and_clear(kanban_home, capsys):
    ids = []
    for n in range(2):
        _, out, _ = _run(["create", f"c{n}", "--assignee", "a", "--json"], capsys)
        ids.append(json.loads(out)["id"])
    rc, out, _ = _run(
        ["set-dates", *ids, "--not-before", "+1d", "--release-after", "+2d"], capsys
    )
    assert rc == 0 and all(i in out for i in ids)
    with kbc.connect() as c:
        for i in ids:
            t = kb.get_task(c, i)
            assert t.status == "scheduled" and t.not_before and t.release_after
    rc, _, _ = _run(
        ["set-dates", *ids, "--clear-not-before", "--clear-release-after"], capsys
    )
    assert rc == 0
    with kbc.connect() as c:
        for i in ids:
            t = kb.get_task(c, i)
            assert (t.status, t.not_before, t.release_after) == ("ready", None, None)


def test_cli_set_dates_errors(kanban_home, capsys):
    _, out, _ = _run(["create", "c", "--assignee", "a", "--json"], capsys)
    tid = json.loads(out)["id"]
    rc, _, err = _run(["set-dates", tid], capsys)
    assert rc == 2 and "give --not-before" in err
    rc, _, err = _run(
        ["set-dates", tid, "--not-before", "+1h", "--clear-not-before"], capsys
    )
    assert rc == 2 and "mutually exclusive" in err
    rc, _, err = _run(["set-dates", tid, "--not-before", "nope"], capsys)
    assert rc == 2 and "cannot parse time" in err
    rc, _, err = _run(["set-dates", "t_missing", "--not-before", "+1h"], capsys)
    assert rc == 1 and "no such task" in err


# --- agent tools --------------------------------------------------------------


def test_tool_create_and_show_carry_dates(kanban_home):
    from tools import kanban_tools as kt

    created = json.loads(
        kt._handle_create(
            {
                "title": "tool card",
                "assignee": "a",
                "not_before": "+2h",
                "release_after": "+5h",
            }
        )
    )
    tid = created["task_id"]
    assert created["status"] == "scheduled"
    shown = json.loads(kt._handle_show({"task_id": tid}))["task"]
    assert shown["not_before"] and shown["release_after"]
    assert shown["not_before_iso"] == iso_local(shown["not_before"])


def test_tool_create_rejects_bad_time(kanban_home):
    from tools import kanban_tools as kt

    out = json.loads(
        kt._handle_create({"title": "t", "assignee": "a", "not_before": "whenever"})
    )
    assert "not_before" in json.dumps(out) and "cannot parse" in json.dumps(out)
