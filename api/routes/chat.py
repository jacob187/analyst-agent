"""WebSocket chat endpoint — real-time agent interaction."""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from langchain_core.messages import HumanMessage, AIMessage
from opentelemetry.trace import Span, Status, StatusCode

from api.db import (
    get_or_create_session, get_session,
    save_message, get_session_messages,
    get_llm_usage, increment_llm_usage,
    spawn_write, update_session_model,
)
from api.memory import (
    estimate_tokens_incremental, compress_history, build_context_from_session,
)
from api.dependencies import (
    ANON_FREE_DAILY_CAP,
    ANON_FREE_QUERIES,
    ANON_FREE_SEARCH_DAILY_CAP,
    FREE_TRIAL_GLOBAL_USAGE_KEY,
    FREE_TRIAL_SEARCH_USAGE_KEY,
    TAVILY_SOURCE,
    charge_signed_in_search,
    free_trial_ip_key,
    free_trial_key,
    free_trial_model_id,
    free_trial_open,
    is_self_host_operator,
    resolve_model,
    resolve_ws_identity,
    resolve_ws_keys,
    signed_in_search_open,
)
from api.llm_concurrency import (
    BudgetUsage,
    LLMBudgetExceeded,
    LLMCallCharger,
    LLMConcurrencyExceeded,
    ensure_budget_available,
    refusal_message,
)
from api.rate_limit import check_rate_limit, client_ip
from api.tracing import get_tracer
from api.validators import TICKER_RE
from agents.graph.analyst_graph import LLMTimeoutError
from agents.model_registry import get_token_threshold
from agents.llm_factory import create_llm_pair

logger = logging.getLogger(__name__)

router = APIRouter()

# WS hardening knobs — env-overridable so prod can tune and tests can run fast.
# These are read at call time via module attribute lookup so monkeypatch works.
WS_AUTH_TIMEOUT_SECONDS = float(os.getenv("WS_AUTH_TIMEOUT_SECONDS", "30"))
WS_AUTH_MAX_BYTES = int(os.getenv("WS_AUTH_MAX_BYTES", "16384"))
WS_IDLE_TIMEOUT_SECONDS = float(os.getenv("WS_IDLE_TIMEOUT_SECONDS", "300"))
WS_SEND_TIMEOUT_SECONDS = float(os.getenv("WS_SEND_TIMEOUT_SECONDS", "10"))

MAX_QUERY_LENGTH = 4000

FREE_TRIAL_AT_CAPACITY = (
    "The free trial is at capacity for today. "
    "Sign in or add your own API key in Settings to continue."
)

_trace_hash_key: bytes | None = None


def _user_hash_key() -> bytes:
    """`TRACE_HASH_SECRET`, read once; else a random per-process key."""
    global _trace_hash_key
    if _trace_hash_key is None:
        configured = os.getenv("TRACE_HASH_SECRET")
        if configured:
            _trace_hash_key = configured.encode()
        else:
            _trace_hash_key = secrets.token_bytes(32)
            logger.info(
                "TRACE_HASH_SECRET not set: trace user_hash tags use a per-process "
                "key and won't correlate a user's runs across restarts"
            )
    return _trace_hash_key


def _user_hash(user_id: str | None) -> str | None:
    """Stable non-reversible tag for correlating a user's runs without exposing
    the id. Keyed (HMAC), so a Clerk id can't be confirmed by hashing it."""
    if not user_id:
        return None
    return hmac.new(_user_hash_key(), user_id.encode(), hashlib.sha256).hexdigest()[:16]


def _record_span_error(span: Span, exc: Exception) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, type(exc).__name__))


async def _safe_send(websocket: WebSocket, data: dict) -> bool:
    """Send JSON with a send timeout; return False if the peer is gone or slow.

    A hanging `send_json` would otherwise pin the agent task on a slow consumer
    (full TCP buffer, dead connection that hasn't been reaped yet).
    """
    try:
        await asyncio.wait_for(
            websocket.send_json(data),
            timeout=WS_SEND_TIMEOUT_SECONDS,
        )
        return True
    except asyncio.TimeoutError:
        logger.warning("WS send timed out after %ss — closing slow consumer", WS_SEND_TIMEOUT_SECONDS)
        try:
            await websocket.close(code=1008)
        except Exception:
            pass
        return False
    except (WebSocketDisconnect, RuntimeError):
        return False


@router.websocket("/ws/chat/{ticker}")
async def chat(websocket: WebSocket, ticker: str):
    await websocket.accept()

    if not TICKER_RE.match(ticker.upper()):
        await websocket.send_json({"type": "error", "message": "Invalid ticker symbol."})
        await websocket.close()
        return

    try:
        # Size + time-bounded auth frame read. Plain `receive_json()` has no
        # ceiling — a client can stall indefinitely or push megabytes of JSON.
        try:
            raw_auth = await asyncio.wait_for(
                websocket.receive_text(),
                timeout=WS_AUTH_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            await websocket.close(code=1008)
            return

        if len(raw_auth) > WS_AUTH_MAX_BYTES:
            await websocket.close(code=1008)
            return

        try:
            auth_message = json.loads(raw_auth)
        except (json.JSONDecodeError, ValueError):
            await websocket.send_json({"type": "error", "message": "Invalid auth payload"})
            await websocket.close(code=1008)
            return

        if not isinstance(auth_message, dict):
            await websocket.send_json({"type": "error", "message": "Auth payload must be an object"})
            await websocket.close(code=1008)
            return

        if auth_message.get("type") != "auth":
            await websocket.send_json({
                "type": "error",
                "message": "First message must be authentication with API keys"
            })
            await websocket.close()
            return

        # Identity comes from the verified Clerk token (user_id is optional and
        # must match it); resolve it first so env-key lending keys off the
        # verified id.
        # Off the event loop: verification can block on a JWKS fetch. The id
        # is then passed to resolve_ws_keys, which doesn't verify again.
        if auth_message.get("clerk_session_token"):
            verified_user_id, reason = await asyncio.to_thread(resolve_ws_identity, auth_message)
        else:
            verified_user_id, reason = resolve_ws_identity(auth_message)
        if reason:
            await websocket.send_json({"type": "error", "message": reason})
            await websocket.close(code=1008)
            return
        keys = resolve_ws_keys(auth_message, user_id=verified_user_id)

        # Anonymous (no user_id) is allowed: signed-out visitors may chat with
        # their own BYOK key, ephemerally. Persistence is sign-in-only (below).
        user_id = keys.user_id
        ip = client_ip(websocket)

        # Resolve the model for this session (see `resolve_model`). The
        # explicit choice comes from the auth frame, not `keys.model_id`, which
        # is env-defaulted (DEFAULT_MODEL_ID) — otherwise setting it would make
        # the trial unreachable.
        model, api_key = resolve_model(keys, auth_message.get("model_id"))
        model_id = model.id
        trial_model_id = free_trial_model_id()

        # Anonymous free trial: no BYOK key, but the requested model is the
        # one designated light model the operator lends to anon visitors,
        # capped per-IP and globally below. Any other model still requires a key.
        free_trial = False
        if not api_key and user_id is None and model_id == trial_model_id:
            trial_key = free_trial_key()
            if trial_key:
                if not await free_trial_open():
                    await websocket.send_json({"type": "error", "message": FREE_TRIAL_AT_CAPACITY})
                    await websocket.close()
                    return
                api_key = trial_key
                free_trial = True

        if not api_key:
            provider_display = model.provider.replace("_", " ").title()
            # Signing in doesn't help a signed-in user on a model the operator
            # won't lend — only their own key does.
            remedy = "Add your key in Settings." if user_id else "Sign in or add your key in Settings."
            await websocket.send_json({
                "type": "error",
                "message": f"{provider_display} API key required for {model.display_name}. {remedy}"
            })
            await websocket.close()
            return

        # If the operator's env key resolves the LLM (not BYOK), each LLM call
        # made answering a message draws against the per-user daily budget.
        # The model is fixed for the session, so resolve once and reuse.
        operator_paid = keys.is_operator_paid(model.provider)

        # Free-trial sessions also borrow the operator's Tavily key, metered
        # globally per search (see create_research_tools). If today's search
        # allowance is already spent, don't lend it — the planner is then told
        # research is unavailable instead of planning steps that would fail.
        tavily_api_key = keys.tavily_api_key
        trial_search = bool(
            free_trial
            and not tavily_api_key
            and os.getenv("TAVILY_API_KEY")
            and await get_llm_usage(FREE_TRIAL_SEARCH_USAGE_KEY) < ANON_FREE_SEARCH_DAILY_CAP
        )
        if trial_search:
            tavily_api_key = os.getenv("TAVILY_API_KEY")

        async def charge_trial_search() -> bool:
            return await increment_llm_usage(FREE_TRIAL_SEARCH_USAGE_KEY) <= ANON_FREE_SEARCH_DAILY_CAP

        # Signed-in users on the operator's Tavily key are metered per search
        # too, per user and overall. As for the trial, a spent allowance means
        # the key isn't lent at all. A self-hoster's own key is never metered.
        operator_search = bool(
            user_id and tavily_api_key and keys.is_operator_paid(TAVILY_SOURCE)
            and not is_self_host_operator()
        )
        if operator_search and not await signed_in_search_open(user_id):
            tavily_api_key = None
            operator_search = False

        async def charge_operator_search() -> bool:
            return await charge_signed_in_search(user_id)

        search_budget = (
            charge_trial_search if trial_search
            else charge_operator_search if operator_search
            else None
        )

        # Persistence is sign-in-only. Anonymous users (BYOK) get an ephemeral,
        # in-memory conversation — no session row, no saved messages.
        if user_id:
            explicit_session_id = auth_message.get("session_id")
            if explicit_session_id:
                session_id = explicit_session_id
            else:
                session_id = await get_or_create_session(ticker, user_id, model=model_id)

            session = await get_session(session_id)

            # Validate session belongs to this ticker AND this user (IDOR guard).
            if (
                session is None
                or session["ticker"].upper() != ticker.upper()
                or session.get("user_id") != user_id
            ):
                await websocket.send_json({"type": "error", "message": "Invalid session."})
                await websocket.close()
                return

            # History lists the session's model: record the one answering now.
            if session.get("model") != model_id:
                await update_session_model(session_id, user_id, model_id)

            all_messages = await get_session_messages(session_id)
            conversation_history = build_context_from_session(session, all_messages)
        else:
            session_id = None
            all_messages = []
            conversation_history = []

        research_status = "Web research enabled" if tavily_api_key else "Web research disabled (no Tavily API key)"
        await websocket.send_json({
            "type": "auth_success",
            "message": f"Connected to {ticker} using {model.display_name}. {research_status}. Ready to analyze.",
            "session_id": session_id,
            "resumed": len(all_messages) > 0,
            "model_id": model_id,
            "free_trial": free_trial,
            "free_trial_queries": ANON_FREE_QUERIES if free_trial else None,
        })

        # Initialise agent
        try:
            from agents.graph.analyst_graph import create_sec_qa_agent

            llm, synthesizer_llm = create_llm_pair(model_id, api_key)

            agent = create_sec_qa_agent(
                ticker, llm,
                tavily_api_key=tavily_api_key,
                synthesizer_llm=synthesizer_llm,
                user_id=user_id,
                search_budget=search_budget,
            )

            tools_count = getattr(agent, "tool_count", None)
            with_tools = f" with {tools_count} tools" if tools_count is not None else ""
            await websocket.send_json({
                "type": "system",
                "message": f"Planning agent initialized for {ticker}{with_tools}. Complex queries will be auto-decomposed."
            })

        except Exception as e:
            logger.error("Failed to initialize agent for %s: %s", ticker, e, exc_info=True)
            await websocket.send_json({
                "type": "error",
                "message": "Failed to initialize agent. Check your API keys and try again."
            })
            await websocket.close()
            return

        # Chat loop
        token_threshold = get_token_threshold(model_id)
        # Incremental token tally — avoids re-walking the full history each turn.
        # estimate_tokens_incremental walks only new messages instead of all,
        # turning the cumulative session cost O(N²) → O(N). `chars_so_far` is
        # the running character total threaded between turns; tokens are
        # derived inside the helper.
        chars_so_far, messages_counted = 0, 0
        while True:
            try:
                # Reap idle sessions — clients that disappear without sending FIN
                # would otherwise keep an agent + LLM client + history in memory
                # for the lifetime of the process.
                try:
                    message = await asyncio.wait_for(
                        websocket.receive_json(),
                        timeout=WS_IDLE_TIMEOUT_SECONDS,
                    )
                except asyncio.TimeoutError:
                    logger.info("Idle WS session closed after %ss (%s)", WS_IDLE_TIMEOUT_SECONDS, ticker)
                    try:
                        await websocket.close(code=1001)  # going away
                    except Exception:
                        pass
                    break

                if message.get("type") == "query":
                    if not check_rate_limit(ip):
                        await websocket.send_json({
                            "type": "error",
                            "message": "Rate limited — please wait before sending more messages"
                        })
                        continue

                    # Validate before charging anything — a rejected message
                    # must not burn a free-trial credit or budget unit.
                    user_query = message.get("message", "")

                    if not isinstance(user_query, str) or not user_query.strip():
                        await _safe_send(websocket, {
                            "type": "error",
                            "message": "Message must be non-empty text.",
                        })
                        continue

                    if len(user_query) > MAX_QUERY_LENGTH:
                        await _safe_send(websocket, {
                            "type": "error",
                            "message": f"Message too long (max {MAX_QUERY_LENGTH} characters).",
                        })
                        continue

                    # Operator-paid: refuse up front once today's budget is
                    # spent; otherwise each LLM call is charged as it starts
                    # and the run is stopped once the budget runs out
                    # (LLMCallCharger on the run config, below).
                    charger: LLMCallCharger | None = None
                    budget_used = BudgetUsage(user=0, overall=0)
                    if operator_paid:
                        try:
                            budget_used = await ensure_budget_available(user_id)
                        except LLMBudgetExceeded as e:
                            await _safe_send(websocket, {
                                "type": "error", "message": refusal_message(e),
                            })
                            continue
                    elif free_trial:
                        # Per-IP first so an exhausted IP can't keep draining
                        # the global cap. Both reset at the same UTC midnight,
                        # so an IP credit charged here when the global check
                        # then refuses was unusable today anyway.
                        ip_key = free_trial_ip_key(ip)
                        if await increment_llm_usage(ip_key) > ANON_FREE_QUERIES:
                            logger.info("Free trial quota exhausted: %s ticker=%s", ip_key, ticker)
                            await _safe_send(websocket, {
                                "type": "error",
                                "message": (
                                    f"Free trial limit reached ({ANON_FREE_QUERIES} queries "
                                    "per day). Sign in or add your own API key in Settings "
                                    "to continue."
                                ),
                            })
                            continue
                        if await increment_llm_usage(FREE_TRIAL_GLOBAL_USAGE_KEY) > ANON_FREE_DAILY_CAP:
                            logger.warning("Free trial global daily cap reached: ticker=%s", ticker)
                            await _safe_send(websocket, {
                                "type": "error", "message": FREE_TRIAL_AT_CAPACITY,
                            })
                            continue
                        logger.info(
                            "Free trial query served: %s ticker=%s model=%s", ip_key, ticker, model_id
                        )

                    logger.info(
                        "Chat query: ticker=%s model=%s billing=%s session=%s",
                        ticker, model_id,
                        "free_trial" if free_trial else "operator" if operator_paid else "byok",
                        session_id,
                    )

                    run_callbacks: list = []
                    if operator_paid and user_id:
                        charger = LLMCallCharger(user_id, used=budget_used)
                        run_callbacks.append(charger)
                    try:
                        if session_id:
                            spawn_write(
                                save_message(session_id, "user", user_query),
                                op="save_message:user", session_id=session_id,
                            )
                        conversation_history.append(HumanMessage(content=user_query))

                        full_response = ""
                        span_attributes = {
                            "ticker": ticker,
                            "model_id": model_id,
                            "free_trial": free_trial,
                        }
                        if session_id:
                            span_attributes["session_id"] = session_id
                        with get_tracer().start_as_current_span(
                            "chat.query", attributes=span_attributes
                        ) as span:
                            try:
                                async for event in agent.stream(
                                    {"messages": conversation_history},
                                    config={
                                        "metadata": {
                                            "session_id": session_id,
                                            "ticker": ticker,
                                            # Hashed: run metadata is exported verbatim as a
                                            # trace attribute, and raw user ids must not leave.
                                            "user_hash": _user_hash(user_id),
                                        },
                                        "run_name": f"chat:{ticker}",
                                        "callbacks": run_callbacks,
                                    },
                                ):
                                    if not await _safe_send(websocket, event):
                                        # Client gone mid-stream: not a server error.
                                        span.set_attribute("client.disconnected", True)
                                        return
                                    if event["type"] == "response":
                                        full_response = event["message"]
                            except WebSocketDisconnect:
                                span.set_attribute("client.disconnected", True)
                                return
                            except LLMTimeoutError as e:
                                _record_span_error(span, e)
                                logger.warning("LLM timeout for %s: %s", ticker, e)
                                await _safe_send(websocket, {
                                    "type": "error",
                                    "message": "The model took too long to respond. Please try a simpler query or try again.",
                                })
                            except LLMBudgetExceeded as e:
                                # The budget ran out mid-run (LLMCallCharger).
                                _record_span_error(span, e)
                                logger.info("Daily LLM budget spent mid-query for %s: %s", ticker, e)
                                await _safe_send(websocket, {
                                    "type": "error", "message": refusal_message(e),
                                })
                            except LLMConcurrencyExceeded as e:
                                _record_span_error(span, e)
                                logger.warning("LLM dispatch pool saturated for %s", ticker)
                                await _safe_send(websocket, {
                                    "type": "error",
                                    "message": "Server busy — please retry shortly.",
                                })
                            except Exception as e:
                                _record_span_error(span, e)
                                logger.error("Error processing query for %s: %s", ticker, e, exc_info=True)
                                await _safe_send(websocket, {
                                    "type": "error",
                                    "message": "Error processing your query. Please try again."
                                })

                        if full_response:
                            conversation_history.append(AIMessage(content=full_response))
                            if session_id:
                                spawn_write(
                                    save_message(session_id, "assistant", full_response),
                                    op="save_message:assistant", session_id=session_id,
                                )

                            tokens_so_far, chars_so_far, messages_counted = (
                                estimate_tokens_incremental(
                                    conversation_history, chars_so_far, messages_counted
                                )
                            )

                            if tokens_so_far > token_threshold:
                                # The summarization call is part of answering
                                # this message, so it's charged too.
                                compress_llm = (
                                    llm.with_config(callbacks=run_callbacks)
                                    if run_callbacks else llm
                                )
                                try:
                                    conversation_history = await compress_history(
                                        session_id, conversation_history, compress_llm
                                    )
                                except LLMBudgetExceeded:
                                    # Keep the full history; the next query is
                                    # refused by the pre-flight anyway.
                                    logger.info("History summary skipped: daily LLM budget spent")
                                else:
                                    # Compression replaces history with a shorter list.
                                    # Reset the running tally so the next turn re-baselines.
                                    chars_so_far, messages_counted = 0, 0
                    finally:
                        # Also on a mid-stream disconnect: every call that
                        # started is charged before the handler returns.
                        if charger is not None:
                            await charger.settle()

            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error("Unexpected error in chat loop for %s: %s", ticker, e, exc_info=True)
                await _safe_send(websocket, {
                    "type": "error",
                    "message": "An unexpected error occurred."
                })
                break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error("Connection error for %s: %s", ticker, e, exc_info=True)
        try:
            await websocket.send_json({
                "type": "error",
                "message": "Connection error."
            })
        except Exception:
            pass
