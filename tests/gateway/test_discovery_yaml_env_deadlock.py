"""The YAML env bridge lock (Y) and the plugin discovery lock (D) never deadlock (#168172).

A config load holds Y and needs plugin discovery and deferred platforms, which take D. A sweep, a memory
provider's ``register()`` or ``_go_live`` holds D and reads or writes the bridged env, which takes Y. So a
load never waits for plugin work while it holds Y: it rolls back, does the work unlocked and replays.
The event loop never waits for another thread's plugin work either.

Real locks throughout; a regression parks daemon threads, so every wait is bounded.
"""

from __future__ import annotations

import asyncio
import os
import threading
from types import SimpleNamespace

import pytest

from gateway import bridged_env
from gateway.config import Platform
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.session import SessionSource
from tests.waiting import async_wait_until

_JOIN_SECONDS = 10.0
_PLATFORM = "deadlockchat"
_ENV = "DEADLOCKCHAT_ROOM"


@pytest.fixture
def manager(monkeypatch):
    """The process's plugin manager, with a sweep that loads nothing (the locking is real)."""
    import gateway.platforms._shared as shared
    from hermes_cli import plugins
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text("display:\n  compact: true\n", encoding="utf-8")
    monkeypatch.setattr(shared, "bridge_env_skipped", lambda: False)
    for name in (_ENV, f"HERMES_BRIDGED_{_ENV}", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"):
        monkeypatch.delenv(name, raising=False)
    mgr = plugins.PluginManager()
    mgr._discover_and_load_inner = lambda: None
    mgr._evict_stale_persistent_registrations = lambda: None
    mgr._refresh_secret_sources_after_discovery = _read_launch_secrets
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: mgr)
    yield mgr
    platform_registry.unregister(_PLATFORM, scope=mgr.scope_key)
    platform_registry.unregister(_PLATFORM)


def _read_launch_secrets() -> None:
    """What the post-sweep secret refresh and a plugin host's launcher both reach."""
    from hermes_constants import get_hermes_home
    from tui_gateway.launch_profile_policy import launch_secret_scope

    launch_secret_scope(get_hermes_home())


def _write_bridge() -> None:
    """A plugin's ``register()`` publishing a setting: needs Y however reads behave."""
    from gateway.platforms._shared import yaml_env_setter

    yaml_env_setter()(_ENV, "from-register")


def _run(target) -> threading.Thread:
    thread = threading.Thread(target=target, daemon=True)  # a regression deadlocks it: never block exit
    thread.start()
    return thread


def _join(*threads: threading.Thread) -> list[bool]:
    for thread in threads:
        thread.join(_JOIN_SECONDS)
    return [not thread.is_alive() for thread in threads]


class _Load:
    """A real ``load_gateway_config`` on its own thread; ``at_discovery`` fires when it holds Y and
    reaches discovery."""

    def __init__(self, monkeypatch):
        from gateway.config import load_gateway_config
        from hermes_cli import plugins

        self.at_discovery, self.results = threading.Event(), []
        self._ident: list[int] = []
        real = plugins.discover_plugins

        def announcing(force: bool = False) -> None:
            if self._ident == [threading.get_ident()]:
                self.at_discovery.set()
            real(force=force)

        monkeypatch.setattr(plugins, "discover_plugins", announcing)
        self._load = load_gateway_config

    def start(self) -> threading.Thread:
        def load() -> None:
            self._ident.append(threading.get_ident())
            self.results.append(self._load())

        return _run(load)


def _sweep_that_waits_for(manager, event: threading.Event, then) -> threading.Event:
    in_sweep = threading.Event()

    def sweep_body() -> None:
        in_sweep.set()
        event.wait(_JOIN_SECONDS)
        then()

    manager._discover_and_load_inner = sweep_body
    return in_sweep


_CALLBACKS = pytest.mark.parametrize("callback", [_read_launch_secrets, _write_bridge], ids=["reads", "writes"])


@_CALLBACKS
def test_go_live_forced_sweep_against_a_config_load(manager, monkeypatch, callback):
    """12:19: ``_go_live`` holds D around the forced sweep and its refresh; a dashboard load holds Y."""
    from hermes_cli.plugins_activation import load_and_go_live

    manager.discover_and_load()
    load = _Load(monkeypatch)
    in_sweep = _sweep_that_waits_for(manager, load.at_discovery, callback)

    go_live = _run(lambda: load_and_go_live("some-plugin"))
    assert in_sweep.wait(_JOIN_SECONDS)

    assert _join(go_live, load.start()) == [True, True]
    assert len(load.results) == 1


@_CALLBACKS
def test_first_discovery_against_a_config_load(manager, monkeypatch, callback):
    """12:12's visible thread: a first, non-forced discovery (an agent build) and a config load."""
    from hermes_cli.plugins import _ensure_plugins_discovered

    load = _Load(monkeypatch)
    in_sweep = _sweep_that_waits_for(manager, load.at_discovery, callback)

    build = _run(_ensure_plugins_discovered)
    assert in_sweep.wait(_JOIN_SECONDS)

    assert _join(build, load.start()) == [True, True]
    assert len(load.results) == 1


@_CALLBACKS
def test_memory_provider_register_against_a_config_load(manager, monkeypatch, callback):
    """The issue's case: ``collect`` holds D across ``register()``, with discovery still to run."""
    from plugins.memory import _ProviderCollector

    load = _Load(monkeypatch)
    registering = threading.Event()

    def register(_ctx) -> None:
        registering.set()
        load.at_discovery.wait(_JOIN_SECONDS)
        callback()

    collect = _run(lambda: _ProviderCollector("isolated-memory", manager=manager).collect(register))
    assert registering.wait(_JOIN_SECONDS)

    assert _join(collect, load.start()) == [True, True]
    assert len(load.results) == 1


def test_a_config_load_retains_a_deferred_platform_that_is_already_loading(manager, monkeypatch):
    """The 2026-12-17 schedule: the loader has published its in-flight event and still needs D, while
    whoever holds D writes the bridge. The load waits with no lock held and keeps the platform."""
    from gateway.config import load_gateway_config
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(
        f"platforms:\n  {_PLATFORM}:\n    enabled: true\n{_PLATFORM}:\n  room: lobby\n", encoding="utf-8")
    manager.discover_and_load()
    loading, holding = threading.Event(), threading.Event()

    def apply_yaml(yaml_cfg, block):
        from gateway.platforms._shared import yaml_env_setter

        yaml_env_setter()(_ENV, yaml_cfg[_PLATFORM]["room"])
        return {"room": yaml_cfg[_PLATFORM]["room"]}

    def loader() -> None:
        loading.set()
        holding.wait(_JOIN_SECONDS)
        with manager._discovery_lock:
            platform_registry.register(PlatformEntry(
                name=_PLATFORM, label="Deadlock chat", adapter_factory=lambda _c: None,
                check_fn=lambda: True, source="plugin", apply_yaml_config_fn=apply_yaml,
            ), scope=manager.scope_key)

    platform_registry.register_deferred(_PLATFORM, loader, scope=manager.scope_key)
    results: list = []
    load_waiting = threading.Event()
    real_run = getattr(bridged_env, "_run_queued", None)

    def run_queued(*args) -> None:  # the load has rolled back and is about to wait, unlocked
        load_waiting.set()
        real_run(*args)

    monkeypatch.setattr(bridged_env, "_run_queued", run_queued, raising=False)

    def holder() -> None:
        with manager._discovery_lock:
            holding.set()
            load_waiting.wait(_JOIN_SECONDS / 4)
            _write_bridge()

    materialize = _run(lambda: platform_registry.get(_PLATFORM))
    assert loading.wait(_JOIN_SECONDS)
    held = _run(holder)
    assert holding.wait(_JOIN_SECONDS)
    load = _run(lambda: results.append(load_gateway_config()))

    assert _join(materialize, held, load) == [True, True, True]
    config = results[0].platforms[Platform(_PLATFORM)]
    assert config.enabled and config.extra["room"] == "lobby"
    assert os.environ[_ENV] == "lobby"


def test_a_failing_discovery_does_not_replay_forever(manager, monkeypatch):
    from gateway.config import load_gateway_config

    def broken() -> None:
        raise RuntimeError("scan failed")

    manager._discover_and_load_inner = broken
    results: list = []
    assert _join(_run(lambda: results.append(load_gateway_config()))) == [True]
    assert len(results) == 1


def test_a_load_from_a_plugin_load_worker_does_not_replay_forever(manager, monkeypatch):
    """A deferred platform's ``register()`` runs on a deadline worker, which may not start a sibling load."""
    from gateway.config import load_gateway_config
    from hermes_cli import plugins_loader
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(f"platforms:\n  {_PLATFORM}:\n    enabled: true\n",
                                                   encoding="utf-8")
    manager.discover_and_load()
    platform_registry.register_deferred(_PLATFORM, lambda: None, scope=manager.scope_key)
    monkeypatch.setattr(plugins_loader, "in_plugin_load_worker", lambda: True)
    results: list = []

    def nested_load() -> None:
        platform_registry._loading.set(frozenset({(manager.scope_key, "the-outer-platform")}))
        results.append(load_gateway_config())

    assert _join(_run(nested_load)) == [True]
    assert len(results) == 1


def _held_discovery_lock(manager):
    holding, release = threading.Event(), threading.Event()

    def holder() -> None:
        with manager._discovery_lock:
            holding.set()
            release.wait(_JOIN_SECONDS * 3)

    thread = _run(holder)
    assert holding.wait(_JOIN_SECONDS)

    def done() -> None:
        release.set()
        thread.join(_JOIN_SECONDS)

    return done


def test_dashboard_plugin_gate_returns_while_another_thread_holds_discovery(manager, monkeypatch):
    """The event loop's frame in both dumps: the gate reads the bridged env while a config load is
    waiting for another thread's D."""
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
    load = _Load(monkeypatch)
    release = _held_discovery_lock(manager)
    responses: list = []
    try:
        loading = load.start()
        assert load.at_discovery.wait(_JOIN_SECONDS)
        gate = _run(lambda: responses.append(asyncio.run(web_server._plugin_api_runtime_gate(request, call_next))))
        assert _join(gate) == [True], "the dashboard gate waited on a config load"
    finally:
        release()
    assert _join(loading) == [True]
    assert responses == ["passed"]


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


def _runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.pairing_store = None
    return runner


def _verdict(runner, platform, user="111") -> bool:
    source = SessionSource(platform=platform, chat_id="c1", chat_type="dm", user_id=user,
                           user_name="sender", is_bot=False)
    verdicts: list = []

    async def check() -> None:
        verdicts.append(runner._is_user_authorized(source))

    assert _join(_run(lambda: asyncio.run(check()))) == [True], "auth check waited on plugin work"
    return verdicts[0]


def _restrictive_entry() -> PlatformEntry:
    return PlatformEntry(name=_PLATFORM, label="Deadlock chat", adapter_factory=lambda _c: None,
                         check_fn=lambda: True, source="plugin", allowed_users_env="DEADLOCKCHAT_ALLOWED_USERS")


@pytest.mark.parametrize("pending", ["held-lock", "loading-elsewhere"])
def test_an_unpublished_plugin_policy_fails_closed_then_recovers(manager, monkeypatch, pending):
    """A non-bundled platform's allowlist name lives only on its entry: until that is published,
    a global allow-all must not stand in for it."""
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    monkeypatch.setenv("DEADLOCKCHAT_ALLOWED_USERS", "111")
    manager.discover_and_load()
    loading, finish = threading.Event(), threading.Event()

    def loader() -> None:
        loading.set()
        finish.wait(_JOIN_SECONDS * 3)
        platform_registry.register(_restrictive_entry(), scope=manager.scope_key)

    platform_registry.register_deferred(_PLATFORM, loader, scope=manager.scope_key)
    platform = Platform(_PLATFORM)
    runner = _runner()
    other = None
    release = _held_discovery_lock(manager) if pending == "held-lock" else None
    if release is None:
        other = _run(lambda: platform_registry.get(_PLATFORM))
        assert loading.wait(_JOIN_SECONDS)
    try:
        assert _verdict(runner, platform, "111") is False
        assert _verdict(runner, platform, "222") is False
    finally:
        finish.set()
        if release is not None:
            release()
    if other is not None:
        assert _join(other) == [True]
    assert _verdict(runner, platform, "111") is True
    assert _verdict(runner, platform, "222") is False


def test_a_bundled_platform_is_still_judged_while_discovery_is_held(manager, monkeypatch):
    monkeypatch.delenv("DISCORD_ALLOW_ALL_USERS", raising=False)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "111")
    release = _held_discovery_lock(manager)
    try:
        assert [_verdict(_runner(), Platform.DISCORD, user) for user in ("111", "222")] == [True, False]
    finally:
        release()


def test_adapter_rewire_on_the_loop_retries_instead_of_waiting(manager, monkeypatch):
    from gateway import run_plugin_rewire
    from gateway.platforms import base

    monkeypatch.setattr(run_plugin_rewire, "_REWIRE_RETRY_SECONDS", 0.01, raising=False)
    wired: list = []

    def factory(native, adapter) -> None:
        wired.append(native)

    manager.get_platform_handler_factories = lambda _platform: [(factory, "some-plugin")]
    adapter = SimpleNamespace(platform=Platform.TELEGRAM, name="telegram", _plugin_handlers_wired=None,
                              _plugin_handler_native=None, _plugin_rewire_retry=None)
    for method in ("_wire_plugin_handlers", "rewire_plugin_handlers"):
        setattr(adapter, method, getattr(base.BasePlatformAdapter, method).__get__(adapter))
    native = SimpleNamespace()
    release = _held_discovery_lock(manager)

    async def main() -> None:
        adapter._wire_plugin_handlers(native)
        assert wired == [] and adapter._plugin_rewire_retry is not None
        release()
        await async_wait_until(lambda: wired)

    assert _join(_run(lambda: asyncio.run(main()))) == [True]
    assert wired == [native]


def test_a_live_reload_on_the_loop_denies_until_the_edit_is_loaded(manager, monkeypatch):
    from gateway.platforms import _shared
    from hermes_constants import get_hermes_home

    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "111")
    adapter = SimpleNamespace(platform=Platform.DISCORD, name="discord", config=SimpleNamespace(extra={}),
                              _live_gate_version=(str(get_hermes_home()), "before-the-edit", None))
    runner = _runner()
    runner._authorization_adapter = lambda _platform, _profile: adapter
    release = _held_discovery_lock(manager)
    reloaded: list = []

    async def refresh() -> None:
        reloaded.append(_shared.refresh_live_gate_extra(adapter, ("allow_from",)))

    try:
        assert _join(_run(lambda: asyncio.run(refresh()))) == [True], "the reload waited on plugin work"
        assert reloaded == [False]
        assert _verdict(runner, Platform.DISCORD) is False
    finally:
        release()
    for thread in threading.enumerate():
        if thread.name == "bridge-plugin-work":
            thread.join(_JOIN_SECONDS)
    assert _join(_run(lambda: asyncio.run(refresh()))) == [True]
    assert reloaded == [False, True]
    assert _verdict(runner, Platform.DISCORD) is True
