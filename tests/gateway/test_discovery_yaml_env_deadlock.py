"""The YAML env bridge lock (Y) and the plugin discovery lock (D) never deadlock (#168172).

One order: D then Y. A thread holding Y never waits for D once a sweep has finished, a config load
discovers before it takes Y, and the post-sweep secret refresh (which takes Y) runs with D released.

Real locks throughout; a regression parks daemon threads, so every wait is bounded.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.platform_registry import PlatformEntry, platform_registry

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


def test_settled_lookups_and_a_config_load_pass_while_an_unknown_thread_holds_discovery(manager):
    """2026-12-27 01:36: twelve threads that only asked "are the plugins loaded?" queued on D, one of
    them a config load holding Y, and the event loop queued on Y."""
    from gateway.bridged_env import follow_bridged_env
    from gateway.config import load_gateway_config
    from hermes_cli.plugins import _ensure_plugins_discovered, discover_plugins

    manager.discover_and_load()
    release = _held_discovery_lock(manager)
    try:
        callers = [_run(call) for call in (discover_plugins, _ensure_plugins_discovered) * 6]
        callers.append(_run(load_gateway_config))
        callers.append(_run(lambda: follow_bridged_env({})))
        deadline = time.monotonic() + _JOIN_SECONDS  # one budget, shorter than the holder's hold
        for caller in callers:
            caller.join(max(0.0, deadline - time.monotonic()))
        assert not [c for c in callers if c.is_alive()], "a settled lookup waited for the discovery lock"
    finally:
        release()


@pytest.mark.parametrize("go_live", [False, True], ids=["plain-sweep", "go-live"])
def test_the_secret_refresh_runs_with_discovery_released(manager, go_live):
    from hermes_cli.plugins_activation import load_and_go_live

    owned: list[bool] = []
    manager._refresh_secret_sources_after_discovery = lambda: owned.append(manager._discovery_lock._is_owned())
    if go_live:
        load_and_go_live("some-plugin")
    else:
        manager.discover_and_load()
    assert owned == [False]


def test_a_bridge_lock_holder_does_not_wait_for_a_forced_sweep(manager):
    from gateway.platforms._shared import yaml_env_transaction
    from hermes_cli.plugins import discover_plugins

    manager.discover_and_load()
    holding, done = threading.Event(), []
    in_sweep = _sweep_that_waits_for(manager, holding, _write_bridge)

    def under_bridge_lock() -> None:
        with yaml_env_transaction():
            holding.set()
            discover_plugins()
            done.append("returned")

    sweeper = _run(lambda: manager.discover_and_load(force=True))
    assert in_sweep.wait(_JOIN_SECONDS)

    assert _join(sweeper, _run(under_bridge_lock)) == [True, True]
    assert done == ["returned"]


def _deferred_platform(manager, inside=lambda: None) -> list[bool]:
    """A configured platform that is only a deferred loader, shaped like the production one (it takes D).
    Returns, per load, whether the loading thread held Y."""
    from gateway.bridged_env import YAML_ENV_LOCK
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(
        f"platforms:\n  {_PLATFORM}:\n    enabled: true\n    extra:\n      room: kept\n", encoding="utf-8")
    under_bridge_lock: list[bool] = []

    def loader() -> None:
        under_bridge_lock.append(YAML_ENV_LOCK._is_owned())
        inside()
        with manager._discovery_lock:
            platform_registry.register(PlatformEntry(
                name=_PLATFORM, label="d", adapter_factory=lambda _c: None, check_fn=lambda: True,
                source="plugin"), scope=manager.scope_key)

    platform_registry.register_deferred(_PLATFORM, loader, scope=manager.scope_key)
    return under_bridge_lock


def _room(results: list) -> str:
    [config] = results
    return config.platforms[Platform(_PLATFORM)].extra["room"]


def _bridge_writer_holding_discovery(manager, when: threading.Event) -> threading.Thread:
    """A thread that takes D and, once *when* fires, needs Y."""
    holding = threading.Event()

    def holder() -> None:
        with manager._discovery_lock:
            holding.set()
            when.wait(_JOIN_SECONDS)
            _write_bridge()

    thread = _run(holder)
    assert holding.wait(_JOIN_SECONDS)
    return thread


def test_a_cold_deferred_platform_loads_outside_the_bridge_lock(manager, monkeypatch):
    manager.discover_and_load()
    reached = threading.Event()
    under_bridge_lock = _deferred_platform(manager, inside=reached.set)
    held = _bridge_writer_holding_discovery(manager, reached)
    load = _Load(monkeypatch)

    assert _join(held, load.start()) == [True, True]
    assert under_bridge_lock == [False]
    assert _room(load.results) == "kept"


def test_a_config_load_waits_for_an_in_flight_platform_outside_the_bridge_lock(manager, monkeypatch):
    manager.discover_and_load()
    loading, finish = threading.Event(), threading.Event()

    def slow() -> None:
        loading.set()
        finish.wait(_JOIN_SECONDS * 3)

    _deferred_platform(manager, inside=slow)
    first = _run(lambda: platform_registry._resolve(_PLATFORM, manager.scope_key))
    assert loading.wait(_JOIN_SECONDS)
    load = _Load(monkeypatch)
    waiting = load.start()
    assert load.at_discovery.wait(_JOIN_SECONDS)
    writer = _run(_write_bridge)  # needs Y while the load waits for the platform

    assert _join(writer) == [True], "the config load waited for a platform under the bridge lock"
    finish.set()
    assert _join(first, waiting) == [True, True]
    assert _room(load.results) == "kept"


def test_the_first_discovery_fallback_does_not_wait_under_the_bridge_lock(manager, monkeypatch):
    """The discovery before the transaction failed and no sweep has ever finished."""
    from hermes_cli import plugins

    real, calls, under_lock = plugins.discover_plugins, [], threading.Event()

    def fail_once(force: bool = False) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("transient")
        under_lock.set()
        real(force=force)

    monkeypatch.setattr(plugins, "discover_plugins", fail_once)
    held = _bridge_writer_holding_discovery(manager, under_lock)
    from gateway.config import load_gateway_config

    assert _join(held, _run(load_gateway_config)) == [True, True]
    assert manager._sweep_finished


def test_a_sweep_that_always_fails_ends_the_config_load(manager):
    from gateway.config import load_gateway_config

    def broken() -> None:
        raise RuntimeError("broken sweep")

    manager._discover_and_load_inner = broken
    results: list = []

    assert _join(_run(lambda: results.append(load_gateway_config()))) == [True]
    assert len(results) == 1


def test_a_load_replayed_inside_the_unlocked_work_leaves_the_outer_replay_armed():
    from gateway.bridged_env import YAML_ENV_LOCK, defer_plugin_work, replay_outside_plugin_work

    passes: list[int] = []

    def nested_load() -> None:
        replay_outside_plugin_work(lambda: None)

    def load() -> None:
        with YAML_ENV_LOCK:
            passes.append(1)
            if len(passes) < 3:
                defer_plugin_work(nested_load)

    replay_outside_plugin_work(load)
    assert len(passes) == 3


def test_a_discovery_that_cannot_finish_ends_the_config_load(manager):
    """``_discovered`` without a finished sweep and nobody sweeping: another run changes nothing."""
    from gateway.config import load_gateway_config

    manager._discovered = True
    results: list = []

    assert _join(_run(lambda: results.append(load_gateway_config()))) == [True]
    assert len(results) == 1


def test_go_live_reports_its_own_sweep(manager, monkeypatch):
    from hermes_cli import plugins_activation as activation
    started, second_scanned = threading.Event(), threading.Event()
    go_thread = threading.get_ident()
    monkeypatch.setattr(activation, '_remount_dashboard_apis', lambda: {'remounted': [], 'failed': []})
    monkeypatch.setattr(manager, 'unload', manager._plugins.clear)
    monkeypatch.setattr(manager, '_re_register_config_hooks_after_force', lambda: None)

    def scan():
        if threading.get_ident() == go_thread:
            manager._plugins['review-plugin'] = SimpleNamespace(
                manifest=None, error='load error', deferred=False, load_failed=True)
        else:
            # The next scan no longer finds the plugin, so this pass has no load failure.
            second_scanned.set()

    def refresh():
        if threading.get_ident() == go_thread:
            started.set()
            # On the baseline the competing scan must await the original activation read.
            second_scanned.wait(3)

    monkeypatch.setattr(manager, '_discover_and_load_inner', scan)
    monkeypatch.setattr(manager, '_refresh_secret_sources_after_discovery', refresh)

    def concurrent_reload():
        if started.wait(5):
            manager.discover_and_load(force=True)

    reload_thread = threading.Thread(target=concurrent_reload, daemon=True)
    reload_thread.start()
    result = activation.go_live_outcome('review-plugin')
    reload_thread.join(5)
    assert not reload_thread.is_alive() and second_scanned.is_set()
    assert result == (None, True), 'go-live reported the competing pass instead of its own load failure'


def test_partial_forced_sweep_does_not_retract_configured_bridge(manager, monkeypatch):
    from gateway import config_loader
    from gateway.config import load_gateway_config
    from gateway.platforms._shared import yaml_env_setter
    from hermes_constants import get_hermes_home

    name = 'deadlockchat'
    key = 'DEADLOCKCHAT_ROOM'
    (get_hermes_home() / 'config.yaml').write_text(
        'platforms:\n  deadlockchat:\n    enabled: true\n    extra:\n      room: keep\n', encoding='utf-8')

    def yaml_hook(_yaml, _effective):
        yaml_env_setter()(key, 'keep')

    def register():
        platform_registry.register(PlatformEntry(
            name=name, label='review', adapter_factory=lambda _c: None,
            check_fn=lambda: True, source='plugin', apply_yaml_config_fn=yaml_hook),
            scope=manager.scope_key)

    manager.discover_and_load()
    register()
    load_gateway_config()
    assert os.environ.get(key) == 'keep', 'ordinary-load control did not seed the bridge'

    in_yaml, entry_removed, resume_reload = (threading.Event() for _ in range(3))
    real_read = config_loader.read_yaml_layers

    def read(*args, **kwargs):
        in_yaml.set()
        assert entry_removed.wait(5)
        return real_read(*args, **kwargs)

    def unload():
        platform_registry.unregister(name, scope=manager.scope_key)
        entry_removed.set()

    def scan():
        resume_reload.wait(5)
        register()

    def reload():
        if in_yaml.wait(5):
            manager.discover_and_load(force=True)

    monkeypatch.setattr(config_loader, 'read_yaml_layers', read)
    monkeypatch.setattr(manager, 'unload', unload)
    monkeypatch.setattr(manager, '_discover_and_load_inner', scan)
    monkeypatch.setattr(manager, '_re_register_config_hooks_after_force', lambda: None)
    reloader = threading.Thread(target=reload, daemon=True)
    reloader.start()
    try:
        config = load_gateway_config()
        result = os.environ.get(key)
    finally:
        resume_reload.set()
        reloader.join(5)
    assert entry_removed.is_set() and not reloader.is_alive()
    assert result == 'keep', 'a transiently absent plugin was published as a deleted YAML bridge'
    assert any(p.value == name and c.enabled for p, c in config.platforms.items())

    # A plugin a finished sweep really removed still has its bridged settings retracted.
    monkeypatch.setattr(manager, '_discover_and_load_inner', lambda: None)
    manager.discover_and_load(force=True)
    load_gateway_config()
    assert key not in os.environ


def test_a_failed_activation_summary_still_refreshes_and_releases_waiters(manager, monkeypatch):
    from gateway.config import load_gateway_config
    from hermes_cli import plugins_activation as activation

    refreshed_under_lock: list[bool] = []
    monkeypatch.setattr(manager, '_refresh_secret_sources_after_discovery',
                        lambda: refreshed_under_lock.append(manager._discovery_lock._is_owned()))
    manager.discover_and_load()
    refreshed_under_lock.clear()

    def fail_summary(_manager):
        raise OSError('activation summary unavailable')

    monkeypatch.setattr(activation, 'activation_summaries', fail_summary)
    assert activation.go_live_outcome('some-plugin') == (None, True)

    assert _join(_run(load_gateway_config)) == [True]
    assert refreshed_under_lock == [False]


def test_a_config_read_by_the_forced_sweep_itself_retracts_nothing(manager, monkeypatch):
    from gateway.config import load_gateway_config
    from gateway.platforms._shared import yaml_env_setter
    from hermes_constants import get_hermes_home

    name, key = 'deadlockchat', 'DEADLOCKCHAT_ROOM'
    (get_hermes_home() / 'config.yaml').write_text(
        'platforms:\n  deadlockchat:\n    enabled: true\n    extra:\n      room: keep\n', encoding='utf-8')

    def register():
        platform_registry.register(PlatformEntry(
            name=name, label='Deadlock Chat', adapter_factory=lambda _cfg: None,
            check_fn=lambda: True, source='plugin',
            apply_yaml_config_fn=lambda _yaml, _effective: yaml_env_setter()(key, 'keep')),
            scope=manager.scope_key)

    manager.discover_and_load()
    register()
    load_gateway_config()
    assert os.environ.get(key) == 'keep'
    seen: list = []

    def scan():
        load_gateway_config()
        seen.append(os.environ.get(key))
        register()

    monkeypatch.setattr(manager, 'unload', lambda: platform_registry.unregister(name, scope=manager.scope_key))
    monkeypatch.setattr(manager, '_discover_and_load_inner', scan)
    monkeypatch.setattr(manager, '_re_register_config_hooks_after_force', lambda: None)
    manager.discover_and_load(force=True)

    assert seen == ['keep']
    assert os.environ.get(key) == 'keep'
