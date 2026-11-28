"""WebSocket-hardening tests for /ws/chat/{ticker}.

Verifies:
- Oversized auth frames close with policy_violation (1008).
- Auth frames missing within the timeout close cleanly.
- Malformed JSON auth payloads close with 1008.
- `_safe_send` closes the socket when send_json hangs past the send timeout.

The route's full happy path is covered elsewhere (those tests require a live
LLM and Tavily). The hardening tests here only need to reach the rejection
paths, which run before any agent setup.
"""

import asyncio
import json
import logging
import re
import sqlite3
import time
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from starlette.websockets import WebSocketDisconnect

from agents.model_registry import get_all_models, get_default_model, get_free_tier_model, get_model
from api import dependencies
from api.dependencies import _PROVIDER_KEY_FIELDS, PROVIDER_ENV_VARS
from api.main import app
from api.routes import chat
from tests.conftest import (
    byok_auth_field,
    clear_operator_keys,
    llm_usage,
    model_where,
    other_model,
    set_operator_key,
)
from tests.test_dependencies import (  # noqa: F401  (clerk_env / rsa_keypair are fixtures)
    TEST_SUB,
    _make_token,
    clerk_env,
    rsa_keypair,
)


@pytest.fixture
def client():
    return TestClient(app)


class TestUserHash:
    """Trace `user_hash` tags are keyed: a known Clerk id can't be confirmed
    against exported spans by hashing it."""

    @pytest.fixture(autouse=True)
    def _fresh_key(self, monkeypatch):
        monkeypatch.setattr(chat, "_trace_hash_key", None, raising=False)
        monkeypatch.delenv("TRACE_HASH_SECRET", raising=False)

    def test_keyed_by_trace_hash_secret(self, monkeypatch):
        import hashlib
        import hmac

        monkeypatch.setenv("TRACE_HASH_SECRET", "s3cret")
        expected = hmac.new(b"s3cret", b"user_abc", hashlib.sha256).hexdigest()[:16]
        assert chat._user_hash("user_abc") == expected
        assert chat._user_hash("user_abc") != hashlib.sha256(b"user_abc").hexdigest()[:16]

    def test_without_secret_uses_a_stable_random_key_and_says_so_once(self, caplog):
        import hashlib

        with caplog.at_level(logging.INFO, logger="api.routes.chat"):
            first = chat._user_hash("user_abc")
            assert chat._user_hash("user_abc") == first
        assert first != hashlib.sha256(b"user_abc").hexdigest()[:16]
        notes = [r for r in caplog.records if "TRACE_HASH_SECRET" in r.getMessage()]
        assert len(notes) == 1

    def test_anonymous_has_no_hash(self):
        assert chat._user_hash(None) is None


class TestAuthFrameSizeCap:
    def test_oversized_auth_closed_with_1008(self, client, monkeypatch):
        # Cap at 1 KB so the test payload doesn't have to be huge.
        monkeypatch.setattr(chat, "WS_AUTH_MAX_BYTES", 1024)

        oversized = '{"type":"auth","junk":"' + "x" * 4096 + '"}'

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(oversized)
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008

    def test_normal_sized_auth_passes_size_check(self, client, monkeypatch):
        # With a generous cap and an invalid (but small) auth payload, the
        # connection should fail past the size check on a different reason
        # (missing type) — proving the size gate didn't fire.
        monkeypatch.setattr(chat, "WS_AUTH_MAX_BYTES", 16384)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text('{"type":"not_auth"}')
            err = ws.receive_json()
            assert err["type"] == "error"
            # Server closes; the next receive raises.
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()


class TestAuthFrameTimeout:
    def test_no_auth_frame_within_timeout_closes(self, client, monkeypatch):
        monkeypatch.setattr(chat, "WS_AUTH_TIMEOUT_SECONDS", 0.3)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            # Send nothing. Server should close after ~0.3s.
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008


class TestInvalidAuthJson:
    def test_invalid_json_closes_with_1008(self, client, monkeypatch):
        monkeypatch.setattr(chat, "WS_AUTH_MAX_BYTES", 16384)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text('{"type":"auth", invalid json')
            err = ws.receive_json()
            assert err["type"] == "error"
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008

    def test_non_object_auth_closes_with_1008(self, client, monkeypatch):
        monkeypatch.setattr(chat, "WS_AUTH_MAX_BYTES", 16384)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text('["not", "an", "object"]')
            err = ws.receive_json()
            assert err["type"] == "error"
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008


class TestSafeSendTimeout:
    @pytest.mark.asyncio
    async def test_safe_send_closes_on_send_timeout(self, monkeypatch):
        """_safe_send must close the socket if send_json hangs past the timeout."""
        monkeypatch.setattr(chat, "WS_SEND_TIMEOUT_SECONDS", 0.1)

        sends_seen: list[dict] = []
        close_calls: list[int] = []

        class HangingWebSocket:
            async def send_json(self, data):
                sends_seen.append(data)
                # Hang past the send timeout
                await asyncio.sleep(1.0)

            async def close(self, code: int = 1000):
                close_calls.append(code)

        ws = HangingWebSocket()
        ok = await chat._safe_send(ws, {"type": "system", "message": "hello"})

        assert ok is False
        assert sends_seen == [{"type": "system", "message": "hello"}]
        assert close_calls == [1008]

    @pytest.mark.asyncio
    async def test_safe_send_returns_true_on_fast_send(self, monkeypatch):
        monkeypatch.setattr(chat, "WS_SEND_TIMEOUT_SECONDS", 1.0)

        class FastWebSocket:
            def __init__(self):
                self.sent: list[dict] = []

            async def send_json(self, data):
                self.sent.append(data)

            async def close(self, code: int = 1000):
                pass

        ws = FastWebSocket()
        ok = await chat._safe_send(ws, {"type": "ok"})
        assert ok is True
        assert ws.sent == [{"type": "ok"}]


# ── Anonymous chat persists nothing ────────────────────────────────────────


class _FakeAgent:
    """Stand-in for the LangGraph agent: streams a single response event."""

    def stream(self, *args, **kwargs):
        async def _gen():
            yield {"type": "response", "message": "Analysis complete."}
        return _gen()


def _patch_agent(monkeypatch):
    """Replace LLM + agent construction so no real model is created."""
    monkeypatch.setattr(chat, "create_llm_pair", lambda *a, **k: (MagicMock(), MagicMock()))
    monkeypatch.setattr(
        "agents.graph.analyst_graph.create_sec_qa_agent",
        lambda *a, **k: _FakeAgent(),
    )


def _drain_until(ws, target_type):
    while True:
        ev = ws.receive_json()
        if ev["type"] == target_type:
            return ev


def _row_count(db_path, table):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


# BYOK keys for every provider so the default model's provider key always
# resolves; no user_id → anonymous.
_BYOK_AUTH = {
    "type": "auth",
    **{field: "byok-key" for field in _PROVIDER_KEY_FIELDS.values()},
}


class TestAnonChatNoPersistence:
    """Anonymous (no user_id) chat with a BYOK key streams a response but writes
    zero rows — persistence is sign-in-only."""

    def test_anon_chat_streams_but_persists_nothing(self, client, temp_db, monkeypatch):
        _patch_agent(monkeypatch)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(_BYOK_AUTH))  # no user_id → anonymous
            ok = _drain_until(ws, "auth_success")
            assert ok["session_id"] is None
            assert ok["resumed"] is False

            ws.send_text(json.dumps({"type": "query", "message": "hi"}))
            resp = _drain_until(ws, "response")
            assert resp["message"] == "Analysis complete."

        assert _row_count(temp_db, "sessions") == 0
        assert _row_count(temp_db, "messages") == 0

    def test_signed_in_chat_persists_session(self, client, temp_db, monkeypatch):
        # Contrast: a Clerk-format id (Clerk disabled in tests → trusted) writes a
        # session row, proving the test would catch an anon-persistence regression.
        # Assert on the session row (awaited), not messages (fire-and-forget task).
        _patch_agent(monkeypatch)
        auth = {**_BYOK_AUTH, "user_id": "user_contrasttest"}

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            ok = _drain_until(ws, "auth_success")
            assert ok["session_id"]  # a real session id

            ws.send_text(json.dumps({"type": "query", "message": "hi"}))
            _drain_until(ws, "response")

        assert _row_count(temp_db, "sessions") == 1


class TestToolCountMessage:
    """The "Planning agent initialized" message counts the tools the agent
    really gets, not a hardcoded number."""

    @staticmethod
    def _announced(client, auth):
        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            msg = _drain_until(ws, "system")["message"]
        return int(re.search(r"with (\d+) tools", msg).group(1))

    def test_count_is_the_real_number_of_tools(self, client, temp_db, monkeypatch):
        from agents.tools.briefing_tools import create_briefing_tools
        from agents.tools.market_tools import create_market_tools
        from agents.tools.research_tools import create_research_tools
        from agents.tools.sec_tools import create_sec_tools
        from agents.tools.stock_tools import create_stock_tools

        # Only the LLMs are faked: the real agent is built, so the count is
        # the one the agent itself reports.
        monkeypatch.setattr(chat, "create_llm_pair", lambda *a, **k: (MagicMock(), MagicMock()))
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        llm = MagicMock()
        base = (
            len(create_sec_tools("AAPL", llm))
            + len(create_stock_tools("AAPL"))
            + len(create_market_tools())
            + len(create_briefing_tools("AAPL"))
        )
        research = len(create_research_tools("AAPL", "their-tavily"))

        assert self._announced(client, _BYOK_AUTH) == base
        assert self._announced(client, {**_BYOK_AUTH, "tavily_api_key": "their-tavily"}) == (
            base + research
        )


    def test_an_agent_that_reports_no_count_gets_no_number(self, client, temp_db, monkeypatch):
        _patch_agent(monkeypatch)
        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(_BYOK_AUTH))
            msg = _drain_until(ws, "system")["message"]
        assert msg.startswith("Planning agent initialized for AAPL.")

# ── Token-derived identity ───────────────────────────────────────────────────


class TestTokenDerivedIdentity:
    """With Clerk enabled the verified `clerk_session_token` alone identifies
    the user: no `user_id` field is required for persistence."""

    def _persisted(self, db_path, expected_messages):
        # Messages are written by fire-and-forget tasks; poll briefly.
        deadline = time.monotonic() + 3
        while True:
            conn = sqlite3.connect(db_path)
            try:
                sessions = conn.execute("SELECT id, user_id FROM sessions").fetchall()
                messages = conn.execute(
                    "SELECT session_id, role, content FROM messages ORDER BY rowid"
                ).fetchall()
            finally:
                conn.close()
            if len(messages) >= expected_messages or time.monotonic() > deadline:
                return sessions, messages
            time.sleep(0.05)

    def test_token_without_user_id_persists_session_and_messages(
        self, client, temp_db, clerk_env, rsa_keypair, monkeypatch
    ):
        _patch_agent(monkeypatch)
        priv, _ = rsa_keypair
        auth = {**_BYOK_AUTH, "clerk_session_token": _make_token(priv)}  # no user_id

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            ok = _drain_until(ws, "auth_success")
            assert ok["session_id"]

            ws.send_text(json.dumps({"type": "query", "message": "hi"}))
            _drain_until(ws, "response")

            # Polled before leaving the block: TestClient stops the server
            # loop on exit, and the assistant row is written after the
            # response frame is sent.
            sessions, messages = self._persisted(temp_db, expected_messages=2)

        assert sessions == [(ok["session_id"], TEST_SUB)]
        assert [(m[0], m[1]) for m in messages] == [
            (ok["session_id"], "user"),
            (ok["session_id"], "assistant"),
        ]

    def test_failed_message_write_is_logged_not_dropped(
        self, client, temp_db, clerk_env, rsa_keypair, monkeypatch, caplog
    ):
        _patch_agent(monkeypatch)
        priv, _ = rsa_keypair
        auth = {**_BYOK_AUTH, "clerk_session_token": _make_token(priv)}
        caplog.set_level(logging.ERROR)

        def write_errors():
            return [
                r for r in caplog.records
                if r.name == "api.db" and r.levelno == logging.ERROR
            ]

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            ok = _drain_until(ws, "auth_success")
            conn = sqlite3.connect(temp_db)
            conn.execute("DROP TABLE messages")
            conn.commit()
            conn.close()

            ws.send_text(json.dumps({"type": "query", "message": "private question"}))
            assert _drain_until(ws, "response")["message"] == "Analysis complete."

            deadline = time.monotonic() + 3
            while len(write_errors()) < 2 and time.monotonic() < deadline:
                time.sleep(0.05)

        messages = sorted(r.getMessage() for r in write_errors())
        assert len(messages) == 2
        assert "save_message:assistant" in messages[0]
        assert "save_message:user" in messages[1]
        for m in messages:
            assert ok["session_id"] in m
            assert "private question" not in m
            assert "Analysis complete." not in m
        assert not any("never retrieved" in r.getMessage() for r in caplog.records)

    def _stored_model(self, db_path, session_id):
        conn = sqlite3.connect(db_path)
        try:
            return conn.execute(
                "SELECT model FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()[0]
        finally:
            conn.close()

    def _connect(self, client, auth):
        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            return _drain_until(ws, "auth_success")

    def test_resume_by_ticker_records_the_new_model(
        self, client, temp_db, clerk_env, rsa_keypair, monkeypatch
    ):
        _patch_agent(monkeypatch)
        priv, _ = rsa_keypair
        auth = {**_BYOK_AUTH, "clerk_session_token": _make_token(priv)}

        old = get_default_model()
        new = other_model(than=old)

        first = self._connect(client, {**auth, "model_id": old.id})
        second = self._connect(client, {**auth, "model_id": new.id})

        assert first["session_id"] == second["session_id"]
        assert self._stored_model(temp_db, second["session_id"]) == new.id

    def test_resume_by_session_id_records_the_new_model(
        self, client, temp_db, clerk_env, rsa_keypair, monkeypatch
    ):
        _patch_agent(monkeypatch)
        priv, _ = rsa_keypair
        auth = {**_BYOK_AUTH, "clerk_session_token": _make_token(priv)}

        old = get_default_model()
        new = other_model(than=old)

        first = self._connect(client, {**auth, "model_id": old.id})
        second = self._connect(client, {
            **auth, "model_id": new.id, "session_id": first["session_id"],
        })

        assert second["session_id"] == first["session_id"]
        assert self._stored_model(temp_db, first["session_id"]) == new.id

    def test_foreign_session_id_does_not_change_its_model(
        self, client, temp_db, clerk_env, rsa_keypair, monkeypatch
    ):
        import api.db as db_module

        _patch_agent(monkeypatch)
        priv, _ = rsa_keypair
        old = get_default_model()
        foreign = asyncio.run(
            db_module.create_session("AAPL", "user_someoneElse", model=old.id)
        )
        auth = {
            **_BYOK_AUTH, "clerk_session_token": _make_token(priv),
            "model_id": other_model(than=old).id, "session_id": foreign,
        }

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            assert ws.receive_json() == {"type": "error", "message": "Invalid session."}

        assert self._stored_model(temp_db, foreign) == old.id

    def test_user_id_disagreeing_with_token_is_rejected(
        self, client, temp_db, clerk_env, rsa_keypair
    ):
        priv, _ = rsa_keypair
        auth = {
            **_BYOK_AUTH,
            "user_id": "user_someoneElse",
            "clerk_session_token": _make_token(priv),
        }
        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            err = ws.receive_json()
            assert err["type"] == "error"
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008
        assert _row_count(temp_db, "sessions") == 0

    def test_invalid_token_alone_connects_anonymously(
        self, client, temp_db, clerk_env, monkeypatch
    ):
        # An expired/invalid token with no user_id must not break chat: the
        # visitor connects as anonymous (BYOK key, nothing persisted).
        _patch_agent(monkeypatch)
        auth = {**_BYOK_AUTH, "clerk_session_token": "expired-or-garbage"}

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            ok = _drain_until(ws, "auth_success")
            assert ok["session_id"] is None
            ws.send_text(json.dumps({"type": "query", "message": "hi"}))
            _drain_until(ws, "response")

        assert _row_count(temp_db, "sessions") == 0

    def test_invalid_token_with_user_id_is_rejected(
        self, client, temp_db, clerk_env
    ):
        auth = {**_BYOK_AUTH, "user_id": TEST_SUB, "clerk_session_token": "expired-or-garbage"}
        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            err = ws.receive_json()
            assert err["type"] == "error"
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
            assert exc.value.code == 1008
        assert _row_count(temp_db, "sessions") == 0

    def test_token_only_verified_user_borrows_env_key(
        self, client, temp_db, clerk_env, rsa_keypair, monkeypatch
    ):
        # No BYOK key: the operator's env key resolves off the verified id.
        _patch_agent(monkeypatch)
        _set_operator_keys(monkeypatch)
        priv, _ = rsa_keypair

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "clerk_session_token": _make_token(priv)}))
            ok = _drain_until(ws, "auth_success")
            assert ok["session_id"]
            assert ok["free_trial"] is False


# ── Anonymous free trial ─────────────────────────────────────────────────────


def _trial_query(ws):
    """Send one query; return its terminal event (served → response, refused → error)."""
    ws.send_text(json.dumps({"type": "query", "message": "hi"}))
    while True:
        ev = ws.receive_json()
        if ev["type"] in ("response", "error"):
            return ev


def _enable_trial(monkeypatch):
    """Give the operator a key for the free-trial model's provider."""
    set_operator_key(monkeypatch, _free_tier_model())


class TestAnonFreeTrial:
    """Anonymous visitors with no BYOK key may still chat using the
    designated free-trial model, capped per-IP at ANON_FREE_QUERIES per UTC
    day and globally at ANON_FREE_DAILY_CAP."""

    @pytest.fixture(autouse=True)
    def _isolate_quota(self, monkeypatch):
        from api.rate_limit import clear_rate_limits
        # Clerk enabled (no token) → ordinary anon env-key resolution is
        # blocked, so success here can only come from the free-trial carve-out.
        monkeypatch.setenv("CLERK_SECRET_KEY", "sk_test_xxx")
        clear_rate_limits()
        yield
        clear_rate_limits()

    def test_anon_no_key_uses_free_trial_model(self, client, temp_db, monkeypatch):
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))  # no keys, no user_id
            ok = _drain_until(ws, "auth_success")
            assert ok["free_trial"] is True
            assert ok["free_trial_queries"] == chat.ANON_FREE_QUERIES

            ws.send_text(json.dumps({"type": "query", "message": "hi"}))
            resp = _drain_until(ws, "response")
            assert resp["message"] == "Analysis complete."

    def test_anon_with_byok_key_and_no_model_choice_uses_registry_default(
        self, client, temp_db, monkeypatch
    ):
        # A BYOK anon caller who hasn't picked a model shouldn't be silently
        # steered onto the free-trial model — they get the normal default,
        # paid for by their own key.
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({
                "type": "auth", **byok_auth_field(get_default_model().provider),
            }))
            ok = _drain_until(ws, "auth_success")
            assert ok["free_trial"] is False
            assert ok["model_id"] == get_default_model().id

    def test_anon_free_trial_quota_exhausted(self, client, temp_db, monkeypatch):
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_QUERIES", 1)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")

            ws.send_text(json.dumps({"type": "query", "message": "hi"}))
            _drain_until(ws, "response")

            ws.send_text(json.dumps({"type": "query", "message": "hi again"}))
            err = _drain_until(ws, "error")
            assert "Free trial limit reached" in err["message"]

    def test_free_trial_served_query_is_logged(self, client, temp_db, monkeypatch, caplog):
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)

        with caplog.at_level(logging.INFO, logger="api.routes.chat"):
            with client.websocket_connect("/ws/chat/AAPL") as ws:
                ws.send_text(json.dumps({"type": "auth"}))
                _drain_until(ws, "auth_success")

                ws.send_text(json.dumps({"type": "query", "message": "hi"}))
                _drain_until(ws, "response")

        served = [r for r in caplog.records if "Free trial query served" in r.message]
        assert len(served) == 1
        assert "ticker=AAPL" in served[0].message

    def test_free_trial_query_log_names_model_and_billing(
        self, client, temp_db, monkeypatch, caplog
    ):
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)

        with caplog.at_level(logging.INFO, logger="api.routes.chat"):
            with client.websocket_connect("/ws/chat/AAPL") as ws:
                ws.send_text(json.dumps({"type": "auth"}))
                ok = _drain_until(ws, "auth_success")
                ws.send_text(json.dumps({"type": "query", "message": "hi"}))
                _drain_until(ws, "response")

        [record] = _query_logs(caplog)
        assert f"model={ok['model_id']}" in record.getMessage()
        assert "billing=free_trial" in record.getMessage()

    def test_free_trial_exhaustion_is_logged(self, client, temp_db, monkeypatch, caplog):
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_QUERIES", 1)

        with caplog.at_level(logging.INFO, logger="api.routes.chat"):
            with client.websocket_connect("/ws/chat/AAPL") as ws:
                ws.send_text(json.dumps({"type": "auth"}))
                _drain_until(ws, "auth_success")

                ws.send_text(json.dumps({"type": "query", "message": "hi"}))
                _drain_until(ws, "response")

                ws.send_text(json.dumps({"type": "query", "message": "hi again"}))
                _drain_until(ws, "error")

        exhausted = [r for r in caplog.records if "Free trial quota exhausted" in r.message]
        assert len(exhausted) == 1
        assert "ticker=AAPL" in exhausted[0].message

    def test_forged_forwarded_for_cannot_reset_the_quota(
        self, client, temp_db, monkeypatch
    ):
        # The leftmost X-Forwarded-For entry is whatever the caller sent. If the
        # quota keyed on it, rotating the header would mint unlimited free
        # queries on the operator's key.
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_QUERIES", 1)

        with client.websocket_connect(
            "/ws/chat/AAPL", headers={"x-forwarded-for": "1.1.1.1, 9.9.9.9"}
        ) as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")
            ws.send_text(json.dumps({"type": "query", "message": "hi"}))
            _drain_until(ws, "response")

        with client.websocket_connect(
            "/ws/chat/AAPL", headers={"x-forwarded-for": "2.2.2.2, 9.9.9.9"}
        ) as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")
            ws.send_text(json.dumps({"type": "query", "message": "hi again"}))
            err = _drain_until(ws, "error")
            assert "Free trial limit reached" in err["message"]

    def test_anon_without_operator_key_still_requires_byok(self, client, temp_db, monkeypatch):
        # No operator key configured → no free trial to fall back to.
        _patch_agent(monkeypatch)
        clear_operator_keys(monkeypatch)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            err = ws.receive_json()
            assert err["type"] == "error"
            assert "API key required" in err["message"]

    def test_default_model_id_env_does_not_disable_the_trial(
        self, client, temp_db, monkeypatch
    ):
        # DEFAULT_MODEL_ID is an operator knob, not a caller's model choice —
        # setting it must not make the free-trial branch unreachable.
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setenv("DEFAULT_MODEL_ID", model_where(operator_lendable=False).id)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            ok = _drain_until(ws, "auth_success")
            assert ok["free_trial"] is True
            assert ok["model_id"] == chat.free_trial_model_id()

    def test_anon_with_non_default_provider_key_gets_a_model_for_that_provider(
        self, client, temp_db, monkeypatch
    ):
        # They brought a key for another provider and picked no model: use it,
        # rather than steering them onto the default and refusing for a missing key.
        _patch_agent(monkeypatch)
        clear_operator_keys(monkeypatch)
        other_provider = next(
            m.provider for m in get_all_models() if m.provider != get_default_model().provider
        )

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", **byok_auth_field(other_provider)}))
            ok = _drain_until(ws, "auth_success")
            assert ok["free_trial"] is False
            assert get_model(ok["model_id"]).provider == other_provider

    def test_oversized_query_does_not_burn_a_trial_credit(
        self, client, temp_db, monkeypatch
    ):
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_QUERIES", 1)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")

            too_long = "x" * (chat.MAX_QUERY_LENGTH + 1)
            ws.send_text(json.dumps({"type": "query", "message": too_long}))
            err = _drain_until(ws, "error")
            assert "too long" in err["message"]

            # The rejected message cost nothing — the one credit is still there.
            ws.send_text(json.dumps({"type": "query", "message": "hi"}))
            resp = _drain_until(ws, "response")
            assert resp["message"] == "Analysis complete."

    @pytest.mark.parametrize("bad", [["x" * 10_000] * 4, "", "   ", 42, None])
    def test_non_text_or_empty_query_does_not_burn_a_trial_credit(
        self, client, temp_db, monkeypatch, bad
    ):
        # len() of a list counts elements, so a list of huge strings would slip
        # past the length check and reach the operator's key.
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_QUERIES", 1)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")

            ws.send_text(json.dumps({"type": "query", "message": bad}))
            err = _drain_until(ws, "error")
            assert "non-empty text" in err["message"]

            ws.send_text(json.dumps({"type": "query", "message": "hi"}))
            resp = _drain_until(ws, "response")
            assert resp["message"] == "Analysis complete."

    def test_stale_saved_model_id_does_not_block_the_trial(self, client, temp_db, monkeypatch):
        # An id saved before a model rename isn't an explicit choice.
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        stale_id = "model-retired-from-the-registry"
        assert get_model(stale_id) is None

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "model_id": stale_id}))
            ok = _drain_until(ws, "auth_success")
            assert ok["free_trial"] is True
            assert ok["model_id"] == chat.free_trial_model_id()

    def test_trial_logs_never_contain_the_raw_ip(self, client, temp_db, monkeypatch, caplog):
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_QUERIES", 1)

        with caplog.at_level(logging.INFO, logger="api.routes.chat"):
            with client.websocket_connect(
                "/ws/chat/AAPL", headers={"x-forwarded-for": "203.0.113.7"}
            ) as ws:
                ws.send_text(json.dumps({"type": "auth"}))
                _drain_until(ws, "auth_success")
                ws.send_text(json.dumps({"type": "query", "message": "hi"}))
                _drain_until(ws, "response")
                ws.send_text(json.dumps({"type": "query", "message": "hi again"}))
                _drain_until(ws, "error")

        assert not any("203.0.113.7" in r.getMessage() for r in caplog.records)

    def test_anon_requesting_non_trial_model_still_requires_byok(self, client, temp_db, monkeypatch):
        # The free trial only covers the one designated light model — picking
        # a different model without a key is still refused.
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        other = model_where(operator_lendable=False)
        set_operator_key(monkeypatch, other)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "model_id": other.id}))
            err = ws.receive_json()
            assert err["type"] == "error"
            assert "API key required" in err["message"]

    # ── Durable per-IP quota + global daily cap ──────────────────────────────

    def test_per_ip_quota_survives_a_restart(self, client, temp_db, monkeypatch):
        # The quota lives in SQLite, not process memory — a deploy/restart
        # (in-memory limiters wiped, DB connection reopened) must not hand the
        # same IP a fresh allowance.
        import api.db as db_module
        from api.rate_limit import clear_rate_limits
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_QUERIES", 1)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")
            assert _trial_query(ws)["type"] == "response"

        clear_rate_limits()
        asyncio.run(db_module.close_db())

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")
            err = _trial_query(ws)
            assert err["type"] == "error"
            assert "Free trial limit reached" in err["message"]

    def test_per_ip_quota_resets_at_utc_midnight(self, client, temp_db, monkeypatch):
        import api.db as db_module
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_QUERIES", 1)
        monkeypatch.setattr(db_module, "_today_utc", lambda: "2026-09-24")

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")
            assert _trial_query(ws)["type"] == "response"
            assert _trial_query(ws)["type"] == "error"

            monkeypatch.setattr(db_module, "_today_utc", lambda: "2026-09-25")
            assert _trial_query(ws)["type"] == "response"

    def test_global_cap_refuses_other_ips(self, client, temp_db, monkeypatch):
        # Both visitors connect while the trial is open; once the first spends
        # the last global credit, the second is refused mid-session even though
        # their own per-IP quota is untouched.
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_DAILY_CAP", 1)
        monkeypatch.setattr(dependencies, "ANON_FREE_DAILY_CAP", 1)

        with client.websocket_connect(
            "/ws/chat/AAPL", headers={"x-forwarded-for": "1.1.1.1"}
        ) as ws_a, client.websocket_connect(
            "/ws/chat/AAPL", headers={"x-forwarded-for": "2.2.2.2"}
        ) as ws_b:
            ws_a.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws_a, "auth_success")
            ws_b.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws_b, "auth_success")

            assert _trial_query(ws_a)["type"] == "response"
            err = _trial_query(ws_b)
            assert err["type"] == "error"
            assert err["message"] == chat.FREE_TRIAL_AT_CAPACITY

    def test_exhausted_ip_does_not_drain_the_global_cap(self, client, temp_db, monkeypatch):
        # Refused per-IP queries must not count toward the global cap, or one
        # visitor hammering "send" could lock everyone else out.
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_QUERIES", 1)
        monkeypatch.setattr(chat, "ANON_FREE_DAILY_CAP", 2)
        monkeypatch.setattr(dependencies, "ANON_FREE_DAILY_CAP", 2)

        with client.websocket_connect(
            "/ws/chat/AAPL", headers={"x-forwarded-for": "1.1.1.1"}
        ) as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")
            assert _trial_query(ws)["type"] == "response"
            for _ in range(3):
                assert "Free trial limit reached" in _trial_query(ws)["message"]

        with client.websocket_connect(
            "/ws/chat/AAPL", headers={"x-forwarded-for": "2.2.2.2"}
        ) as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")
            assert _trial_query(ws)["type"] == "response"

    def test_connect_refused_once_global_cap_is_spent(self, client, temp_db, monkeypatch):
        import api.db as db_module
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_DAILY_CAP", 1)
        monkeypatch.setattr(dependencies, "ANON_FREE_DAILY_CAP", 1)
        asyncio.run(db_module.increment_llm_usage(chat.FREE_TRIAL_GLOBAL_USAGE_KEY))

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["message"] == chat.FREE_TRIAL_AT_CAPACITY

    def test_global_cap_does_not_affect_byok(self, client, temp_db, monkeypatch):
        import api.db as db_module
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setattr(chat, "ANON_FREE_DAILY_CAP", 1)
        monkeypatch.setattr(dependencies, "ANON_FREE_DAILY_CAP", 1)
        asyncio.run(db_module.increment_llm_usage(chat.FREE_TRIAL_GLOBAL_USAGE_KEY))

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({
                "type": "auth", **byok_auth_field(_free_tier_model().provider),
            }))
            ok = _drain_until(ws, "auth_success")
            assert ok["free_trial"] is False
            assert _trial_query(ws)["type"] == "response"

    def test_quota_rows_do_not_store_raw_ips(self, client, temp_db, monkeypatch):
        _patch_agent(monkeypatch)
        _enable_trial(monkeypatch)

        with client.websocket_connect(
            "/ws/chat/AAPL", headers={"x-forwarded-for": "203.0.113.7"}
        ) as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "auth_success")
            _trial_query(ws)

        conn = sqlite3.connect(temp_db)
        try:
            ids = [r[0] for r in conn.execute("SELECT user_id FROM user_llm_usage")]
        finally:
            conn.close()
        assert chat.FREE_TRIAL_GLOBAL_USAGE_KEY in ids
        assert len(ids) == 2
        assert not any("203.0.113.7" in i for i in ids)

    # ── Metered web search for trial sessions ────────────────────────────────

    @staticmethod
    def _capture_agent_kwargs(monkeypatch):
        captured = {}
        monkeypatch.setattr(chat, "create_llm_pair", lambda *a, **k: (MagicMock(), MagicMock()))

        def fake_agent(*a, **k):
            captured.update(k)
            return _FakeAgent()

        monkeypatch.setattr("agents.graph.analyst_graph.create_sec_qa_agent", fake_agent)
        return captured

    def test_trial_borrows_operator_tavily_key_with_a_meter(self, client, temp_db, monkeypatch):
        captured = self._capture_agent_kwargs(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setenv("TAVILY_API_KEY", "operator-tavily")

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            ok = _drain_until(ws, "auth_success")
            assert "Web research enabled" in ok["message"]
            _drain_until(ws, "system")

        assert captured["tavily_api_key"] == "operator-tavily"
        assert captured["search_budget"] is not None

    def test_trial_search_meter_enforces_the_daily_cap(self, client, temp_db, monkeypatch):
        captured = self._capture_agent_kwargs(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setenv("TAVILY_API_KEY", "operator-tavily")
        monkeypatch.setattr(chat, "ANON_FREE_SEARCH_DAILY_CAP", 2)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            _drain_until(ws, "system")

        budget = captured["search_budget"]
        assert [asyncio.run(budget()) for _ in range(3)] == [True, True, False]

    def test_trial_gets_no_search_once_daily_allowance_is_spent(
        self, client, temp_db, monkeypatch
    ):
        # Don't lend the key at all — the planner should be told research is
        # unavailable rather than plan steps that can only fail.
        import api.db as db_module
        captured = self._capture_agent_kwargs(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setenv("TAVILY_API_KEY", "operator-tavily")
        monkeypatch.setattr(chat, "ANON_FREE_SEARCH_DAILY_CAP", 1)
        asyncio.run(db_module.increment_llm_usage(chat.FREE_TRIAL_SEARCH_USAGE_KEY))

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth"}))
            ok = _drain_until(ws, "auth_success")
            assert "Web research disabled" in ok["message"]
            _drain_until(ws, "system")

        assert captured["tavily_api_key"] is None
        assert captured["search_budget"] is None

    def test_anon_byok_does_not_borrow_operator_tavily(self, client, temp_db, monkeypatch):
        # The Tavily lend is part of the free trial only — an anonymous BYOK
        # user (not on the trial) still needs their own Tavily key.
        captured = self._capture_agent_kwargs(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setenv("TAVILY_API_KEY", "operator-tavily")

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({
                "type": "auth", **byok_auth_field(_free_tier_model().provider),
            }))
            ok = _drain_until(ws, "auth_success")
            assert ok["free_trial"] is False
            assert "Web research disabled" in ok["message"]
            _drain_until(ws, "system")

        assert captured["tavily_api_key"] is None

    def test_trial_user_with_own_tavily_key_is_not_metered(self, client, temp_db, monkeypatch):
        captured = self._capture_agent_kwargs(monkeypatch)
        _enable_trial(monkeypatch)
        monkeypatch.setenv("TAVILY_API_KEY", "operator-tavily")

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "tavily_api_key": "their-tavily"}))
            ok = _drain_until(ws, "auth_success")
            assert ok["free_trial"] is True
            _drain_until(ws, "system")

        assert captured["tavily_api_key"] == "their-tavily"
        assert captured["search_budget"] is None


# ── Signed-in web search on the operator's Tavily key is metered ────────────


class TestSignedInSearchMeter:
    """A signed-in user whose Tavily key resolves from the operator's env is
    charged per search: TAVILY_SIGNED_IN_USER_DAILY_CAP each, and
    TAVILY_SIGNED_IN_DAILY_CAP across everyone."""

    @pytest.fixture(autouse=True)
    def _operator_keys(self, monkeypatch):
        _set_operator_keys(monkeypatch)
        monkeypatch.setenv("TAVILY_API_KEY", "operator-tavily")

    @staticmethod
    def _connect(client, auth):
        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            ok = _drain_until(ws, "auth_success")
            _drain_until(ws, "system")
        return ok

    _SIGNED_IN_AUTH = {"type": "auth", "clerk_session_token": "good-token"}

    def test_signed_in_on_operator_tavily_gets_a_meter(self, client, temp_db, clerk_on, monkeypatch):
        captured = TestAnonFreeTrial._capture_agent_kwargs(monkeypatch)
        ok = self._connect(client, self._SIGNED_IN_AUTH)

        assert "Web research enabled" in ok["message"]
        assert captured["tavily_api_key"] == "operator-tavily"
        assert captured["search_budget"] is not None

    def test_meter_enforces_the_per_user_cap(self, client, temp_db, clerk_on, monkeypatch):
        captured = TestAnonFreeTrial._capture_agent_kwargs(monkeypatch)
        monkeypatch.setattr(dependencies, "TAVILY_SIGNED_IN_USER_DAILY_CAP", 2)
        self._connect(client, self._SIGNED_IN_AUTH)

        budget = captured["search_budget"]
        assert [asyncio.run(budget()) for _ in range(3)] == [True, True, False]
        # A search refused by the user's own cap doesn't draw on everyone's.
        assert llm_usage(dependencies.SIGNED_IN_SEARCH_USAGE_KEY) == 2

    def test_meter_enforces_the_overall_cap(self, client, temp_db, clerk_on, monkeypatch):
        import api.db as db_module

        captured = TestAnonFreeTrial._capture_agent_kwargs(monkeypatch)
        monkeypatch.setattr(dependencies, "TAVILY_SIGNED_IN_DAILY_CAP", 2)
        # Another signed-in user already spent half of today's searches.
        asyncio.run(db_module.increment_llm_usage(dependencies.SIGNED_IN_SEARCH_USAGE_KEY))
        self._connect(client, self._SIGNED_IN_AUTH)

        budget = captured["search_budget"]
        assert [asyncio.run(budget()) for _ in range(2)] == [True, False]

    def test_no_search_lent_once_the_users_allowance_is_spent(
        self, client, temp_db, clerk_on, monkeypatch
    ):
        import api.db as db_module

        captured = TestAnonFreeTrial._capture_agent_kwargs(monkeypatch)
        monkeypatch.setattr(dependencies, "TAVILY_SIGNED_IN_USER_DAILY_CAP", 1)
        asyncio.run(db_module.increment_llm_usage(dependencies.signed_in_search_key(clerk_on)))
        ok = self._connect(client, self._SIGNED_IN_AUTH)

        assert "Web research disabled" in ok["message"]
        assert captured["tavily_api_key"] is None
        assert captured["search_budget"] is None

    def test_no_search_lent_once_everyones_allowance_is_spent(
        self, client, temp_db, clerk_on, monkeypatch
    ):
        import api.db as db_module

        captured = TestAnonFreeTrial._capture_agent_kwargs(monkeypatch)
        monkeypatch.setattr(dependencies, "TAVILY_SIGNED_IN_DAILY_CAP", 1)
        asyncio.run(db_module.increment_llm_usage(dependencies.SIGNED_IN_SEARCH_USAGE_KEY))
        ok = self._connect(client, self._SIGNED_IN_AUTH)

        assert "Web research disabled" in ok["message"]
        assert captured["tavily_api_key"] is None

    def test_own_tavily_key_is_not_metered(self, client, temp_db, clerk_on, monkeypatch):
        captured = TestAnonFreeTrial._capture_agent_kwargs(monkeypatch)
        self._connect(client, {**self._SIGNED_IN_AUTH, "tavily_api_key": "their-tavily"})

        assert captured["tavily_api_key"] == "their-tavily"
        assert captured["search_budget"] is None

    def test_self_host_operator_is_not_metered(self, client, temp_db, monkeypatch):
        # Clerk unconfigured: the env Tavily key is the self-hoster's own, so
        # it is neither metered nor withheld, even with the caps at zero.
        captured = TestAnonFreeTrial._capture_agent_kwargs(monkeypatch)
        monkeypatch.setattr(dependencies, "TAVILY_SIGNED_IN_USER_DAILY_CAP", 0)
        monkeypatch.setattr(dependencies, "TAVILY_SIGNED_IN_DAILY_CAP", 0)
        ok = self._connect(client, {"type": "auth", "user_id": _SIGNED_IN})

        assert "Web research enabled" in ok["message"]
        assert captured["tavily_api_key"] == "operator-tavily"
        assert captured["search_budget"] is None

    def test_auth_disabled_is_not_metered(self, client, temp_db, clerk_on, monkeypatch):
        # Clerk configured but DISABLE_AUTH=true is still the self-host operator.
        captured = TestAnonFreeTrial._capture_agent_kwargs(monkeypatch)
        monkeypatch.setenv("DISABLE_AUTH", "true")
        monkeypatch.setattr(dependencies, "TAVILY_SIGNED_IN_USER_DAILY_CAP", 0)
        self._connect(client, {"type": "auth", "user_id": _SIGNED_IN})

        assert captured["tavily_api_key"] == "operator-tavily"
        assert captured["search_budget"] is None


# ── Operator key only pays for operator_lendable models ─────────────────────

# The free-trial model is operator_lendable by registry validation; the
# non-lendable one comes from the `non_lendable` fixture (tests/conftest.py).
# Resolved per test, so a registry with no free-tier model skips instead of
# failing collection.
def _free_tier_model():
    model = get_free_tier_model()
    if model is None:
        pytest.skip("no free-tier model in the registry")
    return model


def _set_operator_keys(monkeypatch):
    for var in PROVIDER_ENV_VARS.values():
        monkeypatch.setenv(var, "operator-key")


def _first_frame(client, auth):
    with client.websocket_connect("/ws/chat/AAPL") as ws:
        ws.send_text(json.dumps(auth))
        return ws.receive_json()


class TestOperatorKeyAllowlist:
    def test_signed_in_non_lendable_model_without_own_key_is_refused(
        self, client, temp_db, clerk_env, rsa_keypair, monkeypatch, non_lendable
    ):
        _patch_agent(monkeypatch)
        _set_operator_keys(monkeypatch)
        priv, _ = rsa_keypair
        auth = {"type": "auth", "clerk_session_token": _make_token(priv), "model_id": non_lendable.id}

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps(auth))
            err = ws.receive_json()
            provider = non_lendable.provider.replace("_", " ").title()
            assert err == {
                "type": "error",
                "message": (
                    f"{provider} API key required for {non_lendable.display_name}. "
                    "Add your key in Settings."
                ),
            }
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()
        assert _row_count(temp_db, "sessions") == 0

    def test_signed_in_lendable_model_runs_on_operator_key(
        self, client, temp_db, clerk_env, rsa_keypair, monkeypatch
    ):
        _patch_agent(monkeypatch)
        _set_operator_keys(monkeypatch)
        priv, _ = rsa_keypair
        auth = {"type": "auth", "clerk_session_token": _make_token(priv), "model_id": _free_tier_model().id}
        ok = _first_frame(client, auth)
        assert ok["type"] == "auth_success"
        assert ok["model_id"] == _free_tier_model().id

    def test_signed_in_byok_key_runs_non_lendable_model(
        self, client, temp_db, clerk_env, rsa_keypair, monkeypatch, non_lendable
    ):
        _patch_agent(monkeypatch)
        _set_operator_keys(monkeypatch)
        priv, _ = rsa_keypair
        auth = {
            "type": "auth", "clerk_session_token": _make_token(priv),
            "model_id": non_lendable.id,
            **byok_auth_field(non_lendable.provider, "their-key"),
        }
        ok = _first_frame(client, auth)
        assert ok["type"] == "auth_success"
        assert ok["model_id"] == non_lendable.id

    def test_anon_byok_key_runs_non_lendable_model(self, client, temp_db, clerk_env, monkeypatch, non_lendable):
        _patch_agent(monkeypatch)
        auth = {
            "type": "auth", "model_id": non_lendable.id,
            **byok_auth_field(non_lendable.provider, "their-key"),
        }
        ok = _first_frame(client, auth)
        assert ok["type"] == "auth_success"
        assert ok["model_id"] == non_lendable.id

    def test_signed_in_without_model_choice_lands_on_a_lendable_model(
        self, client, temp_db, clerk_env, rsa_keypair, monkeypatch, non_lendable
    ):
        # The operator's default points at a model it won't lend; the caller
        # picked nothing, so they get a lendable model instead of a refusal.
        _patch_agent(monkeypatch)
        _set_operator_keys(monkeypatch)
        monkeypatch.setenv("DEFAULT_MODEL_ID", non_lendable.id)
        priv, _ = rsa_keypair
        ok = _first_frame(client, {"type": "auth", "clerk_session_token": _make_token(priv)})
        assert ok["type"] == "auth_success"
        assert get_model(ok["model_id"]).operator_lendable is True

    def test_self_host_may_use_any_model_on_env_keys(self, client, temp_db, monkeypatch, non_lendable):
        # Clerk unconfigured (conftest default): the env keys are the
        # self-hoster's own, so the allowlist doesn't apply.
        _patch_agent(monkeypatch)
        _set_operator_keys(monkeypatch)
        ok = _first_frame(client, {"type": "auth", "model_id": non_lendable.id})
        assert ok["type"] == "auth_success"
        assert ok["model_id"] == non_lendable.id


# ── Daily budget counts LLM calls ───────────────────────────────────────────


def _wait_for_usage(user_id: str, expected: int) -> int:
    """Charges settle after the response frame is sent; poll briefly."""
    deadline = time.monotonic() + 3
    while True:
        used = llm_usage(user_id)
        if used >= expected or time.monotonic() > deadline:
            return used
        time.sleep(0.05)


def _wire_real_graph(monkeypatch):
    """Real PlanningAgent + ReAct node over a scripted fake chat model: one
    tool-call turn then an answer, i.e. exactly 2 LLM calls per query. Only
    the model is fake (at the invoke boundary); callbacks flow through the
    real graph."""
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.tools import tool
    from langgraph.graph import END, StateGraph
    from langgraph.prebuilt import create_react_agent

    from agents.graph.analyst_graph import AnalysisState, PlanningAgent, create_react_node

    class _ScriptedChatModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    @tool
    def add_numbers(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    def make_pair(*_a, **_k):
        llm = _ScriptedChatModel(responses=[
            AIMessage(content="", tool_calls=[
                {"name": "add_numbers", "args": {"a": 2, "b": 3}, "id": "call_1"},
            ]),
            AIMessage(content="The total is 5."),
        ])
        return llm, llm

    def build_agent(ticker, llm, **_k):
        workflow = StateGraph(AnalysisState)
        workflow.add_node("react_agent", create_react_node(create_react_agent(llm, [add_numbers])))
        workflow.set_entry_point("react_agent")
        workflow.add_edge("react_agent", END)
        return PlanningAgent(workflow.compile(), ticker)

    monkeypatch.setattr(chat, "create_llm_pair", make_pair)
    monkeypatch.setattr("agents.graph.analyst_graph.create_sec_qa_agent", build_agent)


_SIGNED_IN = "user_percallbudget"


class TestPerCallBudget:
    def test_operator_paid_query_charges_each_llm_call(self, client, temp_db, monkeypatch):
        _wire_real_graph(monkeypatch)
        set_operator_key(monkeypatch, _free_tier_model())

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "user_id": _SIGNED_IN, "model_id": _free_tier_model().id}))
            _drain_until(ws, "auth_success")
            ws.send_text(json.dumps({"type": "query", "message": "what is 2 + 3?"}))
            assert _drain_until(ws, "response")["message"] == "The total is 5."

            # Inside the block: TestClient stops the server loop on exit.
            assert _wait_for_usage(_SIGNED_IN, 2) == 2

    def test_history_compression_call_is_charged(self, client, temp_db, monkeypatch):
        _wire_real_graph(monkeypatch)
        set_operator_key(monkeypatch, _free_tier_model())
        monkeypatch.setattr(chat, "get_token_threshold", lambda _model_id: 0)

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "user_id": _SIGNED_IN, "model_id": _free_tier_model().id}))
            _drain_until(ws, "auth_success")
            ws.send_text(json.dumps({"type": "query", "message": "what is 2 + 3?"}))
            _drain_until(ws, "response")

            # 2 calls answering + 1 summarising the history. Checked before
            # leaving the block: TestClient cancels the handler on exit, and
            # the summary call is charged after the response frame is sent.
            assert _wait_for_usage(_SIGNED_IN, 3) == 3

    def test_query_refused_when_budget_already_spent(self, client, temp_db, monkeypatch):
        import api.db as db_module
        from api import llm_concurrency

        _wire_real_graph(monkeypatch)
        set_operator_key(monkeypatch, _free_tier_model())
        monkeypatch.setattr(llm_concurrency, "LLM_DAILY_BUDGET", 3)
        for _ in range(3):
            asyncio.run(db_module.increment_llm_usage(_SIGNED_IN))

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "user_id": _SIGNED_IN, "model_id": _free_tier_model().id}))
            _drain_until(ws, "auth_success")
            err = _trial_query(ws)  # first response-or-error frame
            assert err["type"] == "error"
            assert err["message"].startswith("Daily LLM budget reached.")

        assert llm_usage(_SIGNED_IN) == 3

    def test_run_stops_once_the_budget_is_spent_mid_query(self, client, temp_db, monkeypatch):
        import api.db as db_module
        from api import llm_concurrency

        _wire_real_graph(monkeypatch)
        set_operator_key(monkeypatch, _free_tier_model())
        monkeypatch.setattr(llm_concurrency, "LLM_DAILY_BUDGET", 3)
        for _ in range(2):
            asyncio.run(db_module.increment_llm_usage(_SIGNED_IN))

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "user_id": _SIGNED_IN, "model_id": _free_tier_model().id}))
            _drain_until(ws, "auth_success")
            # Admitted at 2 of 3: the first LLM call (the tool call) spends the
            # last unit, the second is refused and the query ends with the
            # budget message, not a generic error.
            err = _trial_query(ws)
            assert err["type"] == "error"
            assert err["message"].startswith("Daily LLM budget reached.")

            # The socket stays usable: the next query is refused up front.
            err = _trial_query(ws)
            assert err["message"].startswith("Daily LLM budget reached.")

            assert _wait_for_usage(_SIGNED_IN, 3) == 3

    def test_history_summary_refused_by_budget_keeps_the_session(self, client, temp_db, monkeypatch):
        import api.db as db_module
        from api import llm_concurrency

        _wire_real_graph(monkeypatch)
        set_operator_key(monkeypatch, _free_tier_model())
        monkeypatch.setattr(chat, "get_token_threshold", lambda _model_id: 0)
        monkeypatch.setattr(llm_concurrency, "LLM_DAILY_BUDGET", 3)
        asyncio.run(db_module.increment_llm_usage(_SIGNED_IN))

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "user_id": _SIGNED_IN, "model_id": _free_tier_model().id}))
            _drain_until(ws, "auth_success")
            # 1 + 2 answering calls = 3: the summary call is refused, the
            # answer still stands and the connection isn't torn down.
            ws.send_text(json.dumps({"type": "query", "message": "what is 2 + 3?"}))
            assert _drain_until(ws, "response")["message"] == "The total is 5."
            err = _trial_query(ws)
            assert err["message"].startswith("Daily LLM budget reached.")

            assert _wait_for_usage(_SIGNED_IN, 3) == 3

    def test_query_refused_when_everyones_budget_is_spent(self, client, temp_db, monkeypatch):
        import api.db as db_module
        from api import llm_concurrency

        _wire_real_graph(monkeypatch)
        set_operator_key(monkeypatch, _free_tier_model())
        monkeypatch.setattr(llm_concurrency, "LLM_GLOBAL_DAILY_BUDGET", 3)
        asyncio.run(db_module.increment_llm_usage(llm_concurrency.OPERATOR_GLOBAL_USAGE_KEY, 3))

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "user_id": _SIGNED_IN, "model_id": _free_tier_model().id}))
            _drain_until(ws, "auth_success")
            err = _trial_query(ws)
            assert err["type"] == "error"
            assert err["message"] == llm_concurrency.GLOBAL_BUDGET_REACHED

        assert llm_usage(_SIGNED_IN) == 0

    def test_run_stops_once_everyones_budget_is_spent_mid_query(self, client, temp_db, monkeypatch):
        import api.db as db_module
        from api import llm_concurrency

        _wire_real_graph(monkeypatch)
        set_operator_key(monkeypatch, _free_tier_model())
        units = llm_concurrency.call_units(_free_tier_model().id)
        monkeypatch.setattr(llm_concurrency, "LLM_GLOBAL_DAILY_BUDGET", 3 * units)
        # The whole (tiny) pool is this user's to spend, so it's the global cap that stops them.
        monkeypatch.setattr(llm_concurrency, "LLM_USER_GLOBAL_SHARE", 1.0)
        asyncio.run(db_module.increment_llm_usage(llm_concurrency.OPERATOR_GLOBAL_USAGE_KEY, 2 * units))

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({"type": "auth", "user_id": _SIGNED_IN, "model_id": _free_tier_model().id}))
            _drain_until(ws, "auth_success")
            # The first call spends the last global units; the second is
            # refused with the global message though this user made one call.
            err = _trial_query(ws)
            assert err["type"] == "error"
            assert err["message"] == llm_concurrency.GLOBAL_BUDGET_REACHED

            assert _wait_for_usage(_SIGNED_IN, units) == units

    def test_byok_query_charges_nothing(self, client, temp_db, monkeypatch):
        _wire_real_graph(monkeypatch)
        set_operator_key(monkeypatch, _free_tier_model())

        with client.websocket_connect("/ws/chat/AAPL") as ws:
            ws.send_text(json.dumps({
                "type": "auth", "user_id": _SIGNED_IN, "model_id": _free_tier_model().id,
                **byok_auth_field(_free_tier_model().provider, "their-key"),
            }))
            _drain_until(ws, "auth_success")
            ws.send_text(json.dumps({"type": "query", "message": "what is 2 + 3?"}))
            _drain_until(ws, "response")

        time.sleep(0.2)
        assert llm_usage(_SIGNED_IN) == 0


# ── One INFO line per query: which model answered, and who paid ─────────────


def _query_logs(caplog):
    return [
        r for r in caplog.records
        if r.name == "api.routes.chat" and r.levelno == logging.INFO
        and r.getMessage().startswith("Chat query")
    ]


class TestQueryLog:
    def test_byok_query_logs_model_and_billing(self, client, temp_db, monkeypatch, caplog):
        _patch_agent(monkeypatch)
        asked = other_model(than=get_default_model())
        auth = {**_BYOK_AUTH, "model_id": asked.id}

        with caplog.at_level(logging.INFO, logger="api.routes.chat"):
            with client.websocket_connect("/ws/chat/AAPL") as ws:
                ws.send_text(json.dumps(auth))
                _drain_until(ws, "auth_success")
                ws.send_text(json.dumps({"type": "query", "message": "private question"}))
                _drain_until(ws, "response")

        [record] = _query_logs(caplog)
        message = record.getMessage()
        assert f"model={asked.id}" in message
        assert "ticker=AAPL" in message
        assert "billing=byok" in message
        assert "session=None" in message
        assert "private question" not in message
        assert "byok-key" not in message

    def test_operator_paid_query_logs_session_not_user(
        self, client, temp_db, monkeypatch, caplog
    ):
        _patch_agent(monkeypatch)
        set_operator_key(monkeypatch, _free_tier_model())

        with caplog.at_level(logging.INFO, logger="api.routes.chat"):
            with client.websocket_connect("/ws/chat/AAPL") as ws:
                ws.send_text(json.dumps(
                    {"type": "auth", "user_id": _SIGNED_IN, "model_id": _free_tier_model().id}
                ))
                ok = _drain_until(ws, "auth_success")
                ws.send_text(json.dumps({"type": "query", "message": "hi"}))
                _drain_until(ws, "response")

        [record] = _query_logs(caplog)
        message = record.getMessage()
        assert f"model={_free_tier_model().id}" in message
        assert "billing=operator" in message
        assert f"session={ok['session_id']}" in message
        assert _SIGNED_IN not in message
        assert "operator-key" not in message
