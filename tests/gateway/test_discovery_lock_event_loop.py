"""Plugin discovery never parks a caller on a discovery lock it has nothing to wait for.

Regression for a Windows gateway that froze its event loop and was exited by the liveness
watchdog (code 75). The thread dump held an ABBA wait:

* a turn building its agent loaded the memory provider: ``_ProviderCollector.collect`` held the
  manager's ``_discovery_lock`` across the provider's ``register()``, which started a plugin host,
  whose launcher followed the YAML env bridge (``follow_bridged_env``) and waited on
  ``YAML_ENV_LOCK``;
* a cron job's ``load_gateway_config`` held ``YAML_ENV_LOCK`` (``yaml_env_transaction``) and its
  YAML layer called ``discover_plugins()``, which waited on ``_discovery_lock`` although discovery
  had finished at boot;
* the event loop's per-message auth check (``authz_mixin._registry_entry``) queued behind both.

A settled discovery takes no lock.
"""

from __future__ import annotations

import threading

import pytest

_JOIN_SECONDS = 10.0


@pytest.fixture
def manager(monkeypatch):
    """The process's plugin manager, with a sweep that loads nothing (the locking is real)."""
    from hermes_cli import plugins

    mgr = plugins.PluginManager()
    mgr._discover_and_load_inner = lambda: None
    mgr._evict_stale_persistent_registrations = lambda: None
    mgr._refresh_secret_sources_after_discovery = lambda: None
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: mgr)
    return mgr


def _run(target) -> threading.Thread:
    thread = threading.Thread(target=target, daemon=True)  # a regression deadlocks it: never block exit
    thread.start()
    return thread


def test_settled_discovery_under_the_yaml_env_lock_does_not_wait_on_a_provider_collect(manager, monkeypatch):
    """The incident's two threads, through the real lock holders. Before the fix neither finished."""
    import gateway.platforms._shared as shared
    from gateway.bridged_env import follow_bridged_env
    from hermes_cli.plugins import discover_plugins
    from plugins.memory import _ProviderCollector

    monkeypatch.setattr(shared, "bridge_env_skipped", lambda: False)
    manager.discover_and_load()  # boot discovery
    yaml_held, collect_holds = threading.Event(), threading.Event()
    finished = []

    def cron_gateway_config_load():  # load_gateway_config -> load_yaml_layer -> discover_plugins
        with shared.yaml_env_transaction():
            yaml_held.set()
            collect_holds.wait(_JOIN_SECONDS)
            discover_plugins()
        finished.append("config load")

    def provider_register(_ctx):  # register() -> plugin host start -> launch_secret_scope
        collect_holds.set()
        follow_bridged_env({})

    def memory_provider_load():
        yaml_held.wait(_JOIN_SECONDS)
        _ProviderCollector("isolated-memory", manager=manager).collect(provider_register)
        finished.append("provider collect")

    threads = [_run(cron_gateway_config_load), _run(memory_provider_load)]
    for thread in threads:
        thread.join(_JOIN_SECONDS)

    assert sorted(finished) == ["config load", "provider collect"]


def test_an_unsettled_sweep_still_holds_ordinary_callers_until_it_finishes(manager):
    """``_discovered`` flips when a sweep starts; a caller arriving mid-sweep must not read that as done."""
    from hermes_cli.plugins import discover_plugins

    in_sweep, caller_started, never = threading.Event(), threading.Event(), threading.Event()
    order = []

    def sweep_body():
        in_sweep.set()
        caller_started.wait(_JOIN_SECONDS)
        never.wait(2.0)  # the window in which an early return would show
        order.append("sweep finished")

    manager._discover_and_load_inner = sweep_body
    sweeper = _run(manager.discover_and_load)
    assert in_sweep.wait(_JOIN_SECONDS)

    def ordinary_caller():
        caller_started.set()
        discover_plugins()
        order.append("caller returned")

    caller = _run(ordinary_caller)
    for thread in (sweeper, caller):
        thread.join(_JOIN_SECONDS)

    assert order == ["sweep finished", "caller returned"]
