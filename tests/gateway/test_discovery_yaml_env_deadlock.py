"""The YAML env bridge lock (Y) and the plugin discovery lock (D) never deadlock (#168172).

A config load holds Y and calls plugin discovery, which takes D. A sweep, a memory provider's
``register()`` or ``_go_live`` holds D and reads the bridged env (``follow_bridged_env``). While that
read waited for Y, the two froze each other and the dashboard's event loop queued behind them until the
liveness watchdog exited the gateway (code 75). Reading the bridged env now never waits for a load.

Real locks throughout; a regression parks daemon threads, so every wait is bounded.
"""

from __future__ import annotations

import asyncio
import os
import threading
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.session import SessionSource

_JOIN_SECONDS = 10.0


@pytest.fixture
def manager(monkeypatch):
    """The process's plugin manager, with a sweep that loads nothing (the locking is real)."""
    import gateway.platforms._shared as shared
    from hermes_cli import plugins
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text("display:\n  compact: true\n", encoding="utf-8")
    monkeypatch.setattr(shared, "bridge_env_skipped", lambda: False)
    mgr = plugins.PluginManager()
    mgr._discover_and_load_inner = lambda: None
    mgr._evict_stale_persistent_registrations = lambda: None
    mgr._refresh_secret_sources_after_discovery = _read_launch_secrets
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: mgr)
    return mgr


def _read_launch_secrets() -> None:
    """What the post-sweep secret refresh and a plugin host's launcher both reach."""
    from hermes_constants import get_hermes_home
    from tui_gateway.launch_profile_policy import launch_secret_scope

    launch_secret_scope(get_hermes_home())


def _run(target) -> threading.Thread:
    thread = threading.Thread(target=target, daemon=True)  # a regression deadlocks it: never block exit
    thread.start()
    return thread


def _join(*threads: threading.Thread) -> list[bool]:
    for thread in threads:
        thread.join(_JOIN_SECONDS)
    return [not thread.is_alive() for thread in threads]


def _config_load_holding_yaml_lock(monkeypatch, *, before_discovery: threading.Event | None = None):
    """Start a real ``load_gateway_config``; the returned event fires once it holds Y and is about to
    call discovery. *before_discovery* parks it there."""
    from gateway.config import load_gateway_config
    from hermes_cli import plugins

    at_discovery = threading.Event()
    real = plugins.discover_plugins
    loader_ident: list[int] = []

    def announcing(force: bool = False) -> None:
        if loader_ident == [threading.get_ident()]:
            at_discovery.set()
            if before_discovery is not None:
                before_discovery.wait(_JOIN_SECONDS)
        real(force=force)

    monkeypatch.setattr(plugins, "discover_plugins", announcing)

    def load() -> None:
        loader_ident.append(threading.get_ident())
        load_gateway_config()

    return at_discovery, lambda: _run(load)


def _sweep_that_waits_for(manager, event: threading.Event) -> threading.Event:
    in_sweep = threading.Event()

    def sweep_body() -> None:
        in_sweep.set()
        event.wait(_JOIN_SECONDS)

    manager._discover_and_load_inner = sweep_body
    return in_sweep


def test_go_live_forced_sweep_against_a_config_load(manager, monkeypatch):
    """12:19: ``_go_live`` holds D around the forced sweep and its refresh; a dashboard load holds Y."""
    from hermes_cli.plugins_activation import load_and_go_live

    manager.discover_and_load()
    at_discovery, start_load = _config_load_holding_yaml_lock(monkeypatch)
    in_sweep = _sweep_that_waits_for(manager, at_discovery)

    go_live = _run(lambda: load_and_go_live("some-plugin"))
    assert in_sweep.wait(_JOIN_SECONDS)
    load = start_load()

    assert _join(go_live, load) == [True, True]


def test_first_discovery_against_a_config_load(manager, monkeypatch):
    """12:12's visible thread: a first, non-forced discovery (an agent build) and a config load."""
    from hermes_cli.plugins import _ensure_plugins_discovered

    at_discovery, start_load = _config_load_holding_yaml_lock(monkeypatch)
    in_sweep = _sweep_that_waits_for(manager, at_discovery)

    build = _run(_ensure_plugins_discovered)
    assert in_sweep.wait(_JOIN_SECONDS)
    load = start_load()

    assert _join(build, load) == [True, True]


def test_memory_provider_register_against_a_config_load(manager, monkeypatch):
    """The issue's case: ``collect`` holds D across ``register()``, which starts a plugin host."""
    from plugins.memory import _ProviderCollector

    manager.discover_and_load()
    at_discovery, start_load = _config_load_holding_yaml_lock(monkeypatch)
    registering = threading.Event()

    def register(_ctx) -> None:
        registering.set()
        at_discovery.wait(_JOIN_SECONDS)
        _read_launch_secrets()

    collect = _run(lambda: _ProviderCollector("isolated-memory", manager=manager).collect(register))
    assert registering.wait(_JOIN_SECONDS)
    load = start_load()

    assert _join(collect, load) == [True, True]


def test_dashboard_plugin_gate_returns_while_another_thread_holds_discovery(manager, monkeypatch):
    """The event loop's frame in both dumps: the gate reads the bridged env while a config load holds Y
    and waits for another thread's D."""
    from hermes_cli import web_server

    async def allowed(*_args):
        return False

    async def not_hosted(*_args):
        return None

    async def call_next(_request):
        return "passed"

    monkeypatch.setattr(web_server, "_plugin_api_request_refused", allowed)
    monkeypatch.setattr(web_server, "forward_secondary_plugin_request", not_hosted)
    request = SimpleNamespace(
        url=SimpleNamespace(path="/api/plugins/kanban/board"),
        scope={"type": "http", "path": "/api/plugins/kanban/board", "query_string": b"profile=default"},
        state=SimpleNamespace(token_authenticated=True),
        app=SimpleNamespace(state=SimpleNamespace()),
    )
    at_discovery, start_load = _config_load_holding_yaml_lock(monkeypatch)
    holding, release = threading.Event(), threading.Event()

    def holder() -> None:
        with manager._discovery_lock:
            holding.set()
            release.wait(_JOIN_SECONDS * 3)

    held = _run(holder)
    assert holding.wait(_JOIN_SECONDS)
    load = start_load()
    assert at_discovery.wait(_JOIN_SECONDS)
    responses = []
    try:
        gate = _run(lambda: responses.append(asyncio.run(web_server._plugin_api_runtime_gate(request, call_next))))
        assert _join(gate) == [True], "the dashboard gate waited on a config load"
    finally:
        release.set()
    assert _join(held, load) == [True, True]
    assert responses == ["passed"]


def test_settled_discovery_takes_no_lock(manager):
    """A finished sweep is nothing to wait for, whoever holds D now."""
    from hermes_cli.plugins import discover_plugins

    manager.discover_and_load()
    holding, release = threading.Event(), threading.Event()

    def holder() -> None:
        with manager._discovery_lock:
            holding.set()
            release.wait(_JOIN_SECONDS * 3)

    held = _run(holder)
    assert holding.wait(_JOIN_SECONDS)
    try:
        assert _join(_run(discover_plugins)) == [True]
    finally:
        release.set()
        held.join(_JOIN_SECONDS)


@pytest.mark.parametrize("force", [False, True], ids=["first-sweep", "forced-sweep"])
def test_a_caller_waits_out_an_unfinished_sweep_and_its_secret_refresh(manager, force):
    """``_discovered`` flips when a sweep starts: a caller that needs plugin credentials must not
    proceed until that sweep's refresh is done."""
    from hermes_cli.plugins import discover_plugins

    if force:
        manager.discover_and_load()
    in_refresh, finish = threading.Event(), threading.Event()
    order = []

    def refresh() -> None:
        in_refresh.set()
        finish.wait(_JOIN_SECONDS)
        order.append("refreshed")

    manager._refresh_secret_sources_after_discovery = refresh
    sweeper = _run(lambda: manager.discover_and_load(force=force))
    assert in_refresh.wait(_JOIN_SECONDS)
    caller = _run(lambda: (discover_plugins(), order.append("caller returned")))
    caller.join(1.0)  # the window in which an early return would show
    finish.set()

    assert _join(sweeper, caller) == [True, True]
    assert order == ["refreshed", "caller returned"]


@pytest.mark.parametrize("settled", [True, False], ids=["settled-collect-holds", "sweep-in-flight"])
def test_auth_check_returns_while_another_thread_holds_discovery(manager, monkeypatch, settled):
    """The per-message auth check runs on the gateway loop: it answers at once, and grants nothing extra."""
    from gateway.run import GatewayRunner

    for var in ("DISCORD_ALLOWED_USERS", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS",
                "DISCORD_ALLOW_ALL_USERS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "111")
    if settled:
        manager.discover_and_load()
    runner = object.__new__(GatewayRunner)
    runner.pairing_store = None
    holding, release = threading.Event(), threading.Event()

    def holder() -> None:
        with manager._discovery_lock:
            holding.set()
            release.wait(_JOIN_SECONDS * 3)

    held = _run(holder)
    assert holding.wait(_JOIN_SECONDS)
    verdicts = {}

    def auth_check() -> None:
        for user in ("111", "222"):
            source = SessionSource(platform=Platform.DISCORD, chat_id="c1", chat_type="dm", user_id=user,
                                   user_name="sender", is_bot=False)
            verdicts[user] = runner._is_user_authorized(source)

    try:
        assert _join(_run(auth_check)) == [True], "auth check waited on the discovery lock"
    finally:
        release.set()
        held.join(_JOIN_SECONDS)
    assert verdicts == {"111": True, "222": False}


def test_a_reader_sees_the_state_from_before_an_unfinished_load_then_its_result(monkeypatch):
    """All-or-nothing without waiting: another thread never reads a load's partial writes."""
    import gateway.platforms._shared as shared
    from gateway.bridged_env import follow_bridged_env

    monkeypatch.setattr(shared, "bridge_env_skipped", lambda: False)
    names = ("TEST_BRIDGE_A", "TEST_BRIDGE_B")
    for name in names:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"HERMES_BRIDGED_{name}", raising=False)

    def publish(value: str) -> None:
        with shared.yaml_env_transaction():
            for name in names:
                shared.yaml_env_setter()(name, value)

    def read() -> list:
        scope: dict = {}
        assert _join(_run(lambda: follow_bridged_env(scope))) == [True], "reader waited on the load"
        return [scope.get(name) for name in names]

    publish("old")
    with shared.yaml_env_transaction():
        shared.yaml_env_setter()("TEST_BRIDGE_A", "new")
        assert read() == ["old", "old"]
        own: dict = {}
        follow_bridged_env(own)  # the loading thread reads its own writes
        assert own["TEST_BRIDGE_A"] == "new"
        shared.yaml_env_setter()("TEST_BRIDGE_B", "new")
    assert read() == ["new", "new"]

    with pytest.raises(RuntimeError):
        with shared.yaml_env_transaction():
            shared.yaml_env_setter()("TEST_BRIDGE_A", "doomed")
            raise RuntimeError("load failed")
    assert read() == ["new", "new"]
    assert os.environ["TEST_BRIDGE_A"] == "new"
