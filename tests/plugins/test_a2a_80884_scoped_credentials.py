"""Regression tests for #80884 (part 2): A2A inbound credentials must come
from the adapter's construction-time profile scope, not the process env.

A multiplexed secondary adapter is constructed inside
``_profile_runtime_scope`` (its profile's .env is the installed secret
scope), but its HTTP handler thread (do_POST) runs with NO scope — module
level ``os.getenv("A2A_PEER_TOKENS")`` there reads the *default* profile's
env. Pre-fix, secondary listeners therefore started localhost-only (their
configured tokens invisible) or, worse, accepted the default profile's
tokens. The adapter now snapshots scoped credentials at construction and
authenticates against the snapshot.
"""
from __future__ import annotations

import pytest

from agent import secret_scope
from agent.secret_scope import reset_secret_scope, set_secret_scope
from gateway.config import PlatformConfig
from plugins.platforms.a2a import security
from plugins.platforms.a2a.adapter import A2AAdapter


def _free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _make_adapter() -> A2AAdapter:
    return A2AAdapter(PlatformConfig(enabled=True, extra={"port": _free_port()}))


@pytest.fixture
def multiplex_on(monkeypatch):
    """Simulate the multiplexer's fail-closed secret discipline."""
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    yield


class TestScopedCredentialSnapshot:
    def test_snapshot_reads_profile_scope(self, monkeypatch, multiplex_on):
        """Construction inside a secondary profile's scope captures THAT
        profile's tokens; the process env (default profile) stays unread."""
        monkeypatch.delenv("A2A_PEER_TOKENS", raising=False)
        monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)

        token = set_secret_scope({"A2A_PEER_TOKENS": "alpha:scoped-tok-1"})
        try:
            adapter = _make_adapter()
        finally:
            reset_secret_scope(token)

        assert adapter._inbound_peer_tokens == {"scoped-tok-1": "alpha"}
        assert adapter._localhost_only is False

    def test_scope_miss_does_not_leak_process_env(self, monkeypatch, multiplex_on):
        """A secondary profile whose .env lacks A2A_PEER_TOKENS must NOT
        inherit the process env's tokens (those belong to the default
        profile). Pre-fix this leaked and cross-authenticated peers."""
        monkeypatch.setenv("A2A_PEER_TOKENS", "root:proc-env-tok")

        token = set_secret_scope({"SOME_OTHER_KEY": "x"})
        try:
            adapter = _make_adapter()
        finally:
            reset_secret_scope(token)

        assert adapter._inbound_peer_tokens == {}
        assert adapter._localhost_only is True

    def test_unscoped_construction_falls_back_to_process_env(
        self, monkeypatch, multiplex_on
    ):
        """The multiplex PRIMARY adapter is constructed unscoped: get_secret
        fail-closes there, and the process env IS the primary profile's env,
        so the env fallback keeps it working."""
        monkeypatch.setenv("A2A_PEER_TOKENS", "root:primary-tok")

        adapter = _make_adapter()  # no scope installed

        assert adapter._inbound_peer_tokens == {"primary-tok": "root"}
        assert adapter._localhost_only is False

    def test_snapshot_governs_scopeless_http_thread(self, monkeypatch, multiplex_on):
        """do_POST runs on the HTTP server thread with no secret scope. The
        snapshot must authenticate there — where the module-level env read
        (pre-fix path) would see the wrong/empty token set."""
        monkeypatch.delenv("A2A_PEER_TOKENS", raising=False)
        monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)

        token = set_secret_scope({"A2A_PEER_TOKENS": "alpha:scoped-tok-1"})
        try:
            adapter = _make_adapter()
        finally:
            reset_secret_scope(token)

        # Scope-less context, exactly like the HTTP handler thread:
        assert adapter._authenticate_inbound("Bearer scoped-tok-1", "10.0.0.1") == "alpha"
        assert adapter._authenticate_inbound("Bearer wrong", "10.0.0.1") is None
        assert adapter._authenticate_inbound(None, "10.0.0.1") is None
        # Contrast: the legacy module-level env read is localhost-only here
        # (env empty) and would have admitted the request anonymously.
        assert security.authenticate("Bearer scoped-tok-1", "10.0.0.1") == "ip:10.0.0.1"

    def test_trusted_peers_snapshot(self, monkeypatch, multiplex_on):
        monkeypatch.delenv("A2A_TRUSTED_PEERS", raising=False)
        token = set_secret_scope(
            {
                "A2A_PEER_TOKENS": "alpha:tok-a,beta:tok-b",
                "A2A_TRUSTED_PEERS": "alpha",
            }
        )
        try:
            adapter = _make_adapter()
        finally:
            reset_secret_scope(token)

        assert adapter._is_trusted_inbound("alpha") is True
        assert adapter._is_trusted_inbound("beta") is False

    def test_allow_all_snapshot(self, monkeypatch, multiplex_on):
        token = set_secret_scope(
            {
                "A2A_PEER_TOKENS": "alpha:tok-a",
                "A2A_TRUSTED_PEERS": "somebody-else",
                "A2A_ALLOW_ALL_USERS": "true",
            }
        )
        try:
            adapter = _make_adapter()
        finally:
            reset_secret_scope(token)

        assert adapter._is_trusted_inbound("alpha") is True


class TestModuleLevelBackwardCompat:
    """The module-level security functions keep their legacy env behavior —
    the client tools (outbound path) still call them that way."""

    def test_parse_peer_tokens(self):
        assert security.parse_peer_tokens("alice:t1, bob:t2") == {"t1": "alice", "t2": "bob"}
        assert security.parse_peer_tokens("") == {}
        assert security.parse_peer_tokens("garbage") == {}

    def test_authenticate_explicit_args(self, monkeypatch):
        monkeypatch.delenv("A2A_PEER_TOKENS", raising=False)
        monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)
        assert (
            security.authenticate("Bearer x", "1.1.1.1", peer_tokens={"x": "p"}) == "p"
        )
        assert security.authenticate("Bearer x", "1.1.1.1", peer_tokens={"y": "p"}) is None
        assert (
            security.authenticate("Bearer s", "1.1.1.1", peer_tokens={}, shared_token="s")
            == "ip:1.1.1.1"
        )
