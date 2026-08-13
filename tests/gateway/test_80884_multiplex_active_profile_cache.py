"""Regression tests for #80884: multiplex secondary-profile A2A authz.

Root cause: ``GatewayRunner._active_profile_name()`` performed a DYNAMIC
lookup of ``get_active_profile_name()``, which infers the profile from the
current HERMES_HOME. Inbound message handlers for secondary profiles run
inside ``_profile_runtime_scope(secondary_home)``, which overrides
``get_hermes_home()`` — so inside that scope the dynamic lookup returned the
SECONDARY profile's name. ``_authorization_adapter()`` then took its
active-profile branch, looked the platform up in the (empty) primary adapter
map ``self.adapters``, got None, and ``_adapter_authorization_is_upstream``
reported False — default-denying authenticated A2A peers with
"Unauthorized user: <peer> on a2a".

Fix: resolve the gateway's own profile once at ``__init__`` (before any scope
can override HERMES_HOME) and cache it.

These tests monkeypatch HERMES_HOME to a tmp root so that
``get_active_profile_name()`` genuinely infers "beta" inside the overridden
scope — without the fix, the active-profile misrouting reproduces and the
assertions fail.
"""
from __future__ import annotations

import weakref

import pytest

from gateway.authz_mixin import GatewayAuthorizationMixin
from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


class _FakeA2AAdapter:
    """Stands in for the secondary profile's A2A adapter."""

    platform = Platform("a2a")
    authorization_is_upstream = True


def _bare_runner() -> GatewayRunner:
    """A runner the way ``__init__`` leaves it after the #80884 fix.

    Bare construction (pitfall #17) — only the attributes the authz chain
    touches are stamped. ``_active_profile_name_cache`` mirrors what
    ``__init__`` now resolves once at startup.
    """
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.adapters = {}  # primary profile has no a2a adapter
    runner._profile_adapters = {}
    runner._active_profile_name_cache = "default"
    return runner


@pytest.fixture
def secondary_scope(tmp_path, monkeypatch):
    """Yield inside a HERMES_HOME override that makes the dynamic profile
    lookup resolve to "beta" — exactly what ``_profile_runtime_scope`` does
    to an inbound secondary-profile message handler."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    beta_home = tmp_path / "profiles" / "beta"
    beta_home.mkdir(parents=True)
    token = set_hermes_home_override(str(beta_home))
    try:
        yield beta_home
    finally:
        reset_hermes_home_override(token)


class TestActiveProfileCache:
    def test_dynamic_lookup_would_resolve_beta_inside_scope(self, secondary_scope):
        """Sanity: the fixture genuinely reproduces the polluting condition —
        without the startup cache, _active_profile_name() WOULD return 'beta'
        here (this is the misread that caused #80884)."""
        from hermes_cli.profiles import get_active_profile_name

        assert get_active_profile_name() == "beta"

    def test_active_profile_name_uses_startup_cache_inside_scope(self, secondary_scope):
        runner = _bare_runner()
        assert runner._active_profile_name() == "default"

    def test_authorization_adapter_resolves_secondary_adapter_inside_scope(
        self, secondary_scope
    ):
        """The core regression: inside the secondary profile's scope, the
        active-profile branch must NOT be taken for a secondary profile's
        platform — the adapter lives in _profile_adapters['beta']."""
        runner = _bare_runner()
        fake = _FakeA2AAdapter()
        runner._profile_adapters = {"beta": {Platform("a2a"): fake}}

        assert runner._authorization_adapter(Platform("a2a"), "beta") is fake
        assert (
            runner._adapter_authorization_is_upstream(Platform("a2a"), profile="beta")
            is True
        )

    def test_is_user_authorized_secondary_a2a_inside_scope(self, secondary_scope):
        """End-to-end chain: an authenticated A2A peer message routed to a
        secondary profile is authorized via the adapter's upstream-authz flag,
        even while the handler's scope has HERMES_HOME overridden."""
        runner = _bare_runner()
        fake = _FakeA2AAdapter()
        runner._profile_adapters = {"beta": {Platform("a2a"): fake}}

        source = SessionSource(
            platform=Platform("a2a"),
            chat_id="ctx-1",
            chat_name="a2a:alpha",
            chat_type="dm",
            user_id="alpha",
            user_name="alpha",
            profile="beta",
        )
        source._transport_adapter_ref = weakref.ref(fake)

        assert runner._is_user_authorized(source) is True


class TestBareRunnerFallback:
    def test_uncached_bare_runner_falls_back_to_dynamic_lookup(self, monkeypatch):
        """object.__new__ runners (pitfall #17) have no startup cache; the
        dynamic lookup must still work for them (pre-fix code path)."""
        monkeypatch.delenv("HERMES_HOME", raising=False)
        runner = GatewayRunner.__new__(GatewayRunner)
        # No _active_profile_name_cache stamped.
        assert isinstance(runner._active_profile_name(), str)
        assert runner._active_profile_name()  # non-empty


class TestNamedActiveProfileTopology:
    """#80884 review finding: the fix must not hardcode the literal "default".

    A gateway started under a NAMED profile (`hermes -p beta gateway`) that
    multiplexes the default profile as a secondary holds beta's adapters in
    self.adapters and default's in _profile_adapters["default"]. A source
    stamped profile="default" must resolve to the secondary registry, not
    the primary map.
    """

    def _named_active_runner(self) -> GatewayRunner:
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.adapters = {}  # beta's adapters (none for a2a in this scenario)
        runner._profile_adapters = {}
        runner._active_profile_name_cache = "beta"  # named active profile
        return runner

    def test_default_stamped_source_resolves_to_secondary_registry(self):
        runner = self._named_active_runner()
        fake = _FakeA2AAdapter()
        runner._profile_adapters = {"default": {Platform("a2a"): fake}}

        assert runner._authorization_adapter(Platform("a2a"), "default") is fake
        assert (
            runner._adapter_authorization_is_upstream(Platform("a2a"), profile="default")
            is True
        )

    def test_default_stamped_source_does_not_hit_primary_map(self):
        runner = self._named_active_runner()
        primary_a2a = _FakeA2AAdapter()
        runner.adapters = {Platform("a2a"): primary_a2a}  # beta HAS a2a
        runner._profile_adapters = {"default": {}}
        # default's registry entry exists but has no a2a adapter: fail closed,
        # never borrow the named primary's adapter for another profile.
        assert runner._authorization_adapter(Platform("a2a"), "default") is None

    def test_named_active_stamped_source_uses_primary_map(self):
        runner = self._named_active_runner()
        primary_a2a = _FakeA2AAdapter()
        runner.adapters = {Platform("a2a"): primary_a2a}
        assert runner._authorization_adapter(Platform("a2a"), "beta") is primary_a2a

    def test_unstamped_source_uses_primary_map(self):
        runner = self._named_active_runner()
        primary_a2a = _FakeA2AAdapter()
        runner.adapters = {Platform("a2a"): primary_a2a}
        assert runner._authorization_adapter(Platform("a2a"), None) is primary_a2a

    def test_default_active_default_stamped_uses_primary_map(self):
        """The canonical single-home multiplex case: active == 'default',
        source stamped 'default' → primary map (legacy behavior preserved)."""
        runner = GatewayRunner.__new__(GatewayRunner)
        primary_a2a = _FakeA2AAdapter()
        runner.adapters = {Platform("a2a"): primary_a2a}
        runner._profile_adapters = {}
        runner._active_profile_name_cache = "default"
        assert runner._authorization_adapter(Platform("a2a"), "default") is primary_a2a
