"""Gateway-restart interruption of a kanban owner admission is infrastructure, not a crash.

Reproduction of the 2026-12-06 08:09/08:13 CST restarts: a dispatcher worker was
admitted by the owner gateway, bound its managed interpreter, then the gateway
restarted. Boot recovery fenced its admission ``unknown`` and settled it
``interrupted`` (never replayed), and the interpreter died with its parent. The
crash sweep then booked the run ``crashed`` with the misleading
``[owner admission settled interrupted]`` note, consumed the breaker budget and
eventually parked healthy cards ``blocked``/``gave_up``.

A genuine worker crash (the owner never settled, or the admission settled with
an outcome the owner itself recorded) is still a crash and still counts.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_owner_recovery as kor
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_admission, seed_session

NOW = int(time.time())
HOST = kb._claimer_id().split(":", 1)[0]


class _Board:
    def __init__(self, root: Path):
        self.path = root / "kanban.db"
        kbc.init_db(self.path)
        self.conn = kbc.connect(self.path)
        self.ledger = root / "state.db"
        self.store = open_persistence(profile_scope(home=root), eager=True)
        seed_session(self.store, "sess-1", "cli")

    def close(self):
        self.conn.close()
        self.store.close()

    def attempt(self, tid, *, admission=("terminal", "interrupted"), bound=True, exit_code=1):
        """A claimed card with a dead worker, a dead bound interpreter and an owner receipt."""
        worker = 3_500_000
        interpreter = 3_600_000
        owner = 3_700_000
        while os.getpid() in (worker, interpreter, owner):
            worker += 100
            interpreter += 100
            owner += 100
        lock = f"{HOST}:{owner}"
        expires = NOW - 7200
        started = NOW - 21600
        run = int(self.conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, claim_lock, claim_expires, "
            "worker_pid, started_at) VALUES (?, 'default', 'running', ?, ?, ?, ?)",
            (tid, lock, expires, worker, started),
        ).lastrowid)
        self.conn.execute(
            "INSERT INTO tasks (id, title, assignee, status, created_at, claim_lock, claim_expires, "
            "worker_pid, worker_started_at, last_heartbeat_at, current_run_id, started_at, priority) "
            "VALUES (?, ?, 'default', 'running', ?, ?, ?, ?, ?, ?, ?, ?, 5)",
            (tid, tid, NOW - 86400, lock, expires, worker, "fp", None, run, started),
        )
        self.event(tid, run, "spawned", {"pid": worker, "started_at": "fp"}, started)
        payload = {"db": str(self.ledger), "session_id": "sess-1", "pid": owner,
                   "request_id": f'kanban:["default","{tid}",1]'}
        self.event(tid, run, "owner_admitted", payload, started + 30)
        if bound:
            self.event(tid, run, "worker_bound",
                       {"pid": interpreter, "claim_lock": lock, "started_at": "fp"}, started + 60)
        if admission:
            seed_admission(self.store, "sess-1", payload["request_id"], *admission)
        self.conn.commit()
        return run

    def event(self, tid, run, kind, payload, ts):
        self.conn.execute(
            "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
            "VALUES (?, ?, ?, ?, ?)", (tid, run, kind, json.dumps(payload), ts))

    def state(self, tid):
        return dict(self.conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone())

    def run(self, tid):
        return dict(self.conn.execute(
            "SELECT * FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1", (tid,)).fetchone())


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    scratch = _Board(tmp_path)
    yield scratch
    scratch.close()


def test_restart_interrupted_owner_admission_is_not_charged_as_a_crash(board):
    """The incident shape: admission settled interrupted on owner reboot, not a worker fault."""
    board.attempt("t_restart")
    assert kor.owner_attempt_note(board.conn, "t_restart") == "owner admission settled interrupted"
    assert kbd.detect_crashed_workers(board.conn) == ["t_restart"]
    assert board.state("t_restart")["status"] == "ready"
    # Not a worker failure: the breaker must stay untouched.
    assert board.state("t_restart")["consecutive_failures"] == 0
    assert board.run("t_restart")["outcome"] == "reclaimed"


def test_real_admitted_canary_native_restart_settlement_and_readback(board):
    """Admit -> claim -> boot recovery (native terminal action) -> dispatcher reclaim -> readback."""
    request_id = 'kanban:["default","t_canary",1]'
    epoch = board.store.runtime.begin_epoch(instance_id="seed:canary:owner")
    claimed_admission, _ = board.store.admissions.admit(
        epoch=epoch, principal_id="seed", session_id="sess-1",
        request_id=request_id, payload={"text": "canary", "kanban_card_v1": {"task_id": "t_canary"}})
    claimed = board.store.admissions.claim(epoch=epoch, session_id="sess-1")
    assert claimed.admission_id == claimed_admission.admission_id
    new_epoch = board.store.runtime.begin_epoch(instance_id="seed:canary:restart")
    board.store.admissions.recover(epoch=new_epoch)  # native gateway-boot fencing
    from gateway.session_unattended_unknown import settle_recovered_unattended
    settle_recovered_unattended(board.store, new_epoch)  # native terminal action
    with sqlite3.connect(f"file:{board.ledger}?mode=ro", uri=True) as ledger:
        before = ledger.execute(
            "select status, outcome, owner_epoch from session_admissions where admission_id = ?",
            (claimed.admission_id,)).fetchone()
    assert before[0:2] == ("terminal", "interrupted")
    with sqlite3.connect(f"file:{board.ledger}?mode=ro", uri=True) as ledger:
        assert ledger.execute(
            "select count(*) from session_admissions where request_id = ?", (request_id,)
        ).fetchone()[0] == 1

    board.attempt("t_canary", admission=None)
    assert kbd.detect_crashed_workers(board.conn) == ["t_canary"]
    with sqlite3.connect(f"file:{board.ledger}?mode=ro", uri=True) as ledger:
        after = ledger.execute(
            "select status, outcome, owner_epoch from session_admissions where admission_id = ?",
            (claimed.admission_id,)).fetchone()
    assert after == before  # no settlement replay, no new execution
    assert board.state("t_canary")["consecutive_failures"] == 0
    assert board.run("t_canary")["outcome"] == "reclaimed"


def test_a_real_worker_crash_still_counts(board):
    """An unsettled admission with a dead worker is still a genuine crash."""
    board.attempt("t_crash", admission=("started", None))
    assert kbd.detect_crashed_workers(board.conn) == ["t_crash"]
    assert board.state("t_crash")["consecutive_failures"] == 1
    assert board.run("t_crash")["outcome"] == "crashed"


def test_unknown_admission_is_fail_closed(board):
    """An unreadable/unknown execution outcome must still count as a crash."""
    board.attempt("t_unknown", admission=("unknown", None))
    assert kbd.detect_crashed_workers(board.conn) == ["t_unknown"]
    assert board.state("t_unknown")["consecutive_failures"] == 1
    assert board.run("t_unknown")["outcome"] == "crashed"


def test_recorded_worker_result_is_not_downgraded(board):
    """A recorded execution result is not an interrupted turn, even if the owner settled it."""
    run = board.attempt("t_result", admission=("terminal", "interrupted"))
    board.event("t_result", run, "worker_result", {"exit_code": 0}, NOW - 60)
    board.conn.commit()
    assert kbd.detect_crashed_workers(board.conn) == ["t_result"]
    assert board.state("t_result")["consecutive_failures"] == 1
    assert board.run("t_result")["outcome"] == "crashed"


def test_worker_lost_evidence_is_not_downgraded(board):
    """A managed worker loss with an interrupted settlement is a real crash."""
    run = board.attempt("t_lost", admission=("terminal", "interrupted"))
    board.event("t_lost", run, "worker_lost", {"reason": "heartbeat timeout"}, NOW - 60)
    board.conn.commit()
    assert kbd.detect_crashed_workers(board.conn) == ["t_lost"]
    assert board.state("t_lost")["consecutive_failures"] == 1
    assert board.run("t_lost")["outcome"] == "crashed"


def test_repeated_restarts_never_give_up(board):
    """Three clean restarts leave the card retryable with an empty failure streak."""
    for i in range(3):
        board.attempt(f"t_repeat_{i}")
    assert kbd.detect_crashed_workers(board.conn) == [f"t_repeat_{i}" for i in range(3)]
    assert board.conn.execute(
        "select count(*) from tasks where status in ('ready','todo') and "
        "coalesce(consecutive_failures, 0) = 0"
    ).fetchone()[0] == 3
    assert board.conn.execute(
        "select count(*) from task_runs where outcome = 'reclaimed'"
    ).fetchone()[0] == 3


def test_reclaim_does_not_replay_execution(board):
    """The owner receipt stays fenced: no new execution event or side effect is recorded."""
    board.attempt("t_no_replay")
    before = board.conn.execute(
        "select kind, count(*) from task_events where task_id='t_no_replay' group by kind"
    ).fetchall()
    kbd.detect_crashed_workers(board.conn)
    after = [tuple(row) for row in board.conn.execute(
        "select kind, count(*) from task_events where task_id='t_no_replay' group by kind"
    ).fetchall()]
    assert dict(after) == dict(before) | {"crashed": 1}
    # No new execution was started by the reclaim; only the crash event was logged.
    assert after.count(("spawned", 1)) == 1
    assert after.count(("worker_bound", 1)) == 1
    # The owner ledger still settles the original attempt as interrupted: the
    # crash sweep never reopens or replays it.
    with sqlite3.connect(f"file:{board.ledger}?mode=ro", uri=True) as ledger:
        rows = ledger.execute(
            "select status, outcome from session_admissions where request_id like '%t_no_replay%'"
        ).fetchall()
    assert rows == [("terminal", "interrupted")]
