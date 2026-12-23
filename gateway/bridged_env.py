"""Ownership markers of the YAML -> env bridge (``gateway.platforms._shared.yaml_env_setter``).

Stdlib only: the subprocess env builders (``terminal_backends.local``) read these on the
post-update restart path, which must import nothing heavy (``hermes_cli.update_cmd_commit``), and
``launch_secret_scope`` follows them from a remote config backend's cold token fetch, where importing
``gateway.platforms`` would read config.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import os
import threading
from typing import Any, Callable, Iterator, Optional, TypeVar

T = TypeVar("T")

BRIDGED_ENV_MARKER_PREFIX = "HERMES_BRIDGED_"
# Held for a whole bridging load (``gateway.platforms._shared.yaml_env_refresh``): its writes publish all-or-nothing.
# Writers take it through ``holding_yaml_env_lock``.
#
# Lock order: a holder of this lock never waits for plugin work (the discovery lock, a discovery
# thread, a deferred platform loader), because plugin code holding those reads and writes the bridge
# (#168172). A load that needs such work is rolled back and replayed (``publish_bridged_env``).
YAML_ENV_LOCK = threading.RLock()
# Per thread: ``depth`` of its holds, the plugin work ``queued`` by this attempt, and what ``failed``.
_HOLD = threading.local()


class PluginWorkPending(Exception):
    """The load needs plugin work that cannot be waited for here: under ``YAML_ENV_LOCK``, or on a
    caller that must not wait (``publish_bridged_env(wait=False)``)."""


@contextlib.contextmanager
def holding_yaml_env_lock() -> Iterator[None]:
    with YAML_ENV_LOCK:
        _HOLD.depth = getattr(_HOLD, "depth", 0) + 1
        try:
            yield
        finally:
            _HOLD.depth -= 1


def run_after_env_lock(key: tuple, work: Callable[[], Any]) -> bool:
    """Call where this thread is about to wait for plugin work. True: it holds ``YAML_ENV_LOCK`` in a
    replayable load, so *work* is queued for after the release and the caller carries on without its
    result (the load is discarded). Re-raises what the same work raised on an earlier attempt."""
    queued = getattr(_HOLD, "queued", None)
    if queued is None or not getattr(_HOLD, "depth", 0):
        return False
    if key in _HOLD.failed:
        raise _HOLD.failed[key]
    queued[key] = work
    return True


def check_no_plugin_work_queued() -> None:
    """Raise inside the transaction of a load that skipped plugin work, so it rolls back."""
    if getattr(_HOLD, "queued", None):
        raise PluginWorkPending("the load needs plugin work first")


def publish_bridged_env(load: Callable[[], T], *, wait: bool = True) -> T:
    """``load()``, a bridging transaction ending in ``check_no_plugin_work_queued``, replayed until it
    needs no plugin work. The work runs here between attempts, with no bridge lock held. No timeout:
    giving up would publish a config without a configured platform. ``wait=False`` (an event loop)
    hands the work to a thread and raises :class:`PluginWorkPending`."""
    if getattr(_HOLD, "depth", 0) or getattr(_HOLD, "queued", None) is not None:
        return load()  # nested: the outermost load replays
    failed: dict = {}
    while True:
        queued: dict = {}
        _HOLD.queued, _HOLD.failed = queued, failed
        try:
            result = load()
        except Exception:
            if not queued:
                raise
        else:
            if not queued:
                return result
        finally:
            _HOLD.queued = _HOLD.failed = None
        if not wait:
            context = contextvars.copy_context()
            threading.Thread(target=context.run, args=(_run_queued, queued, {}), daemon=True,
                             name="bridge-plugin-work").start()
            raise PluginWorkPending("plugin work is still running")
        _run_queued(queued, failed)


def _run_queued(queued: dict, failed: dict) -> None:
    for key, work in queued.items():
        try:
            work()
        except Exception as exc:  # health: allow BLE001 -- the replay re-raises it where the load meets it
            failed[key] = exc


def bridged_env_digest(value: Optional[str]) -> Optional[str]:
    """What a marker stores for *value* (None stays None, so an unset name never matches)."""
    return None if value is None else "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def bridged_text(value: Any) -> str:
    """The text the bridge exports for a YAML *value* (lists comma-joined)."""
    return ",".join(str(v) for v in value) if isinstance(value, list) else str(value)


def check_bridged_env(name: str, value: Any) -> None:
    """Raise what ``yaml_env_setter``'s writes of *value* to *name* and its marker would, exporting
    nothing: the same text and marker digest, encoded as ``os.environ`` encodes them, then ``putenv``'s
    checks (a NUL in a name or value, an empty name or one with ``=``). ``set_env`` runs it before any
    early return, so whether a YAML value fails the load does not depend on this process's environment;
    the read-only watchdog reader runs it in place of ``set_env``, here so that reader imports no
    ``gateway.platforms`` (which reads config in the active home, another account's for a system unit)."""
    if value is None:
        return
    bridged = bridged_text(value)
    for key, text in ((name, bridged), (BRIDGED_ENV_MARKER_PREFIX + name, bridged_env_digest(bridged) or "")):
        # os.environ's own encoding (bytes on POSIX, str on Windows); latin-1 maps each byte 1:1.
        encoded_key, encoded = (raw.decode("latin-1") if isinstance(raw, bytes) else raw
                                for raw in (os.environ.encodekey(key), os.environ.encodevalue(text)))
        if "\0" in encoded_key or "\0" in encoded:
            raise ValueError("embedded null byte")
        if not encoded_key or "=" in encoded_key:
            raise ValueError("illegal environment variable name")


def drop_bridge_markers(env: dict) -> dict:
    """Remove every marker from a child env, and with it each value the bridge owns (the value still
    equals its marker's digest). A marker-less bridged value reads as operator-set to the next
    gateway started from that env, which would then keep it over an edited ``config.yaml``; without
    the value the child re-derives it from its own YAML. An unmatched value stays (the operator's)."""
    markers = [key for key in env if key.upper().startswith(BRIDGED_ENV_MARKER_PREFIX)]
    for key in markers:
        name = key[len(BRIDGED_ENV_MARKER_PREFIX):]
        if name and bridged_env_digest(env.get(name)) == env[key]:
            env.pop(name, None)
    for key in markers:
        del env[key]
    return env


def follow_bridged_env(scope: dict) -> None:
    """Bring a launch-profile secret mapping's YAML-bridged values up to the bridge's current ones.

    The mapping starts from the env frozen at activation, which holds the bridged lists of THAT moment;
    the bridge keeps refreshing ``os.environ`` from the launch profile's config.yaml afterwards. Only a
    value the bridge owns in the mapping (its marker's digest matches) or a name the mapping lacks
    follows: it takes the live bridge-owned value, or is dropped when the bridge retracted it (name
    and marker both gone). Any other live state (a value another writer put there) keeps the frozen
    value, and a frozen operator value (systemd, ``op run``) is never replaced from the live env; the
    caller applies ``.env`` and secret sources over this.
    ``allow_all_users`` is bridged without a marker: a frozen grant the live env no longer holds was
    revoked (only the bridge clears it); a live one reaches the mapping via the secret snapshot's allow-all layer
    (``hermes_cli.secret_snapshot``)."""
    from gateway.config_loader import bridged_allow_all_users

    with YAML_ENV_LOCK:  # a load in progress is published all-or-nothing: never read its partial writes
        live = dict(os.environ)
        grant = bridged_allow_all_users()
    # Revoke the grant BEFORE touching the lists: another thread of this body may read the mapping
    # mid-update, and "no list, grant still on" would admit any sender for that one lookup.
    if grant is None and "GATEWAY_ALLOW_ALL_USERS" not in live:
        scope.pop("GATEWAY_ALLOW_ALL_USERS", None)
    prefix = BRIDGED_ENV_MARKER_PREFIX
    names = {key[len(prefix):] for key in (*scope, *live) if key.startswith(prefix) and key != prefix}
    retracted = []
    for name in sorted(names):  # deterministic, not hash-seed order
        marker = prefix + name
        if name in scope and bridged_env_digest(scope[name]) != scope.get(marker):
            continue
        if live.get(marker) is not None and bridged_env_digest(live.get(name)) == live[marker]:
            scope[name], scope[marker] = live[name], live[marker]
        elif name not in live and marker not in live:  # retracted: only the bridge removes both
            retracted.append((name, marker))
    # Every new list lands before any old one goes: an edit moving users from one list to another
    # never shows a reader "no list at all", which a still-on grant would turn into admit-all.
    for name, marker in retracted:
        scope.pop(name, None)
        scope.pop(marker, None)
