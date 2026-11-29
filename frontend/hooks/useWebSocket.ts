"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { WS_BASE, DEV_USER_ID } from "@/lib/constants";
import { api, getClerkIdentity } from "@/lib/api";
import { useAuthReady } from "@/hooks/useAuthReady";
import type { ApiKeys, FigureCheck, StreamingMessage, WsMessage } from "@/types";

export type WsStatus =
  | "connecting"
  | "connected"
  | "reconnecting"
  | "disconnected"
  | "error";

// Reconnect policy: exponential backoff 1s, 2s, 4s ... capped at 30s, with
// jitter so tabs don't retry in lockstep after a server restart. Bounded at
// MAX_RECONNECT_ATTEMPTS (~2.5 min total) so a dead backend isn't polled
// forever; the tab becoming visible or the browser coming back online restarts
// the cycle, and retries are held while the tab is hidden.
const RECONNECT_BASE_MS = 1_000;
const RECONNECT_MAX_MS = 30_000;
const MAX_RECONNECT_ATTEMPTS = 10;

// Close codes the backend (api/routes/chat.py) uses on purpose: 1000 = it sent
// an error frame and closed (bad ticker, auth, missing key, trial capacity,
// invalid session, agent init), 1001 = idle-session reaper, 1008 = policy
// (auth timeout/oversize/invalid frame, identity rejected, slow consumer).
// Retrying any of these would just repeat the refusal or defeat the reaper.
// Everything else (1006 network drop, 1011/1012/1013 server restart/overload)
// is treated as transient.
const NO_RECONNECT_CODES = new Set([1000, 1001, 1008]);

// The server's figure_checks frame crosses a trust boundary: keep only entries
// with the exact contract shape and a known status, drop the rest.
const isStr = (v: unknown): v is string => typeof v === "string";
const isOffset = (v: unknown): v is number =>
  typeof v === "number" && Number.isInteger(v) && v >= 0;

function parseFigureChecks(raw: unknown): FigureCheck[] {
  if (!Array.isArray(raw)) return [];
  const checks: FigureCheck[] = [];
  for (const c of raw) {
    if (typeof c !== "object" || c === null) continue;
    const r = c as Record<string, unknown>;
    if (
      !isStr(r.text) ||
      r.text === "" ||
      !isOffset(r.start) ||
      !isOffset(r.end) ||
      r.end <= r.start ||
      (r.status !== "verified" && r.status !== "mismatch") ||
      !isStr(r.concept) ||
      !isStr(r.label) ||
      !isStr(r.fiscal_period) ||
      typeof r.filing_value !== "number" ||
      !Number.isFinite(r.filing_value) ||
      !isStr(r.form) ||
      !isStr(r.accession)
    ) {
      continue;
    }
    checks.push({
      text: r.text,
      start: r.start,
      end: r.end,
      status: r.status,
      concept: r.concept,
      label: r.label,
      fiscal_period: r.fiscal_period,
      filing_value: r.filing_value,
      form: r.form,
      accession: r.accession,
    });
  }
  return checks;
}

interface UseWebSocketOptions {
  ticker: string;
  keys: ApiKeys;
  sessionId?: string;
}

export function useWebSocket({ ticker, keys, sessionId }: UseWebSocketOptions) {
  const [messages, setMessages] = useState<StreamingMessage[]>([]);
  const [status, setStatus] = useState<WsStatus>("disconnected");
  const [activeSessionId, setActiveSessionId] = useState<string | null>(
    sessionId ?? null
  );
  const [freeTrial, setFreeTrial] = useState<{ queries: number } | null>(null);
  // Bumped when a reply finishes (or fails), so usage displays can refresh.
  const [completedAnswers, setCompletedAnswers] = useState(0);

  // Identity gate: the socket must not open until Clerk has resolved, or it
  // would authenticate anonymously for its whole life (chat never saved). The
  // wait is bounded: if Clerk never loads, the socket opens anonymously so BYOK
  // and free-trial chat still work. `userId` is in connect's deps so a
  // sign-in/out (or a late Clerk load) reconnects with the new identity.
  const { userId, ready, authFailed } = useAuthReady();

  const wsRef = useRef<WebSocket | null>(null);
  // Identity the transcript on screen belongs to. When it changes, the new
  // server session knows nothing of that transcript, so connect() drops it.
  const identityRef = useRef<string | null | undefined>(undefined);
  // The session id prop was resolved for the previous identity once this is set.
  const dropSessionIdRef = useRef(false);
  // Id of the assistant bubble currently being filled. Set and cleared
  // synchronously in the WS handler (never inside a setMessages updater): React
  // runs updaters lazily, so a ref mutated or read there can be stale by the
  // time it runs — which split one reply across two bubbles.
  const streamingIdRef = useRef<string | null>(null);
  // Id of the bubble the latest `response` finalized: the target of the
  // `figure_checks` frame that may follow it. Cleared by the next query.
  const lastAnswerIdRef = useRef<string | null>(null);
  // Reconnect bookkeeping. `resumeSessionRef` is the server session id from the
  // last auth_success on this effect's lifetime, so a reconnect resumes it even
  // when the session id wasn't passed in as a prop (a brand-new session).
  const reconnectAttemptRef = useRef(0);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const resumeSessionRef = useRef<string | null>(null);
  // Set when the server refused this chat on purpose; tab focus / `online`
  // must not keep re-opening a socket it will refuse again.
  const terminalCloseRef = useRef(false);
  const connectRef = useRef<() => void>(() => {});

  // ── Refs for unstable values ────────────────────────────────────────────────
  // Reading from refs inside connect() means we never need them as deps,
  // so the effect only fires once per ticker change (not on every render).
  // Synced in a layout effect (not during render), which runs before the
  // passive effects below, so connect() still sees the current values.
  const keysRef = useRef(keys);
  const sessionIdRef = useRef(sessionId);
  useLayoutEffect(() => {
    keysRef.current = keys;
    sessionIdRef.current = sessionId;
  });

  // ── connect ─────────────────────────────────────────────────────────────────
  // Depends on `ticker` and the resolved identity; keys/sessionId come from refs.
  const connect = useCallback(() => {
    if (!ready) {
      setStatus("connecting");
      return;
    }
    const existing = wsRef.current?.readyState;
    if (existing === WebSocket.OPEN || existing === WebSocket.CONNECTING) return;
    if (reconnectTimerRef.current !== null) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }

    const identity = userId ?? null;
    if (identityRef.current !== undefined && identityRef.current !== identity) {
      // Signed in/out mid-chat: the superseded socket's in-flight bubble will
      // never complete and its transcript isn't the new session's history.
      streamingIdRef.current = null;
      dropSessionIdRef.current = true;
      setMessages([]);
      setActiveSessionId(null);
    }
    identityRef.current = identity;

    setStatus(reconnectAttemptRef.current > 0 ? "reconnecting" : "connecting");
    const ws = new WebSocket(`${WS_BASE}/ws/chat/${ticker}`);
    wsRef.current = ws;
    // Per-socket: an error frame before auth_success means the server refused
    // us on purpose, whatever close code the proxy ends up reporting.
    let authed = false;
    let rejected = false;

    ws.onopen = async () => {
      const k = keysRef.current;
      const clerk = await getClerkIdentity();
      // Superseded while awaiting the token (ticker/identity change).
      if (wsRef.current !== ws || ws.readyState !== WebSocket.OPEN) return;
      ws.send(
        JSON.stringify({
          type: "auth",
          // Clerk token plus the user id it was issued to (the backend rejects
          // an id that differs from the token's subject; older backends read
          // only the id). DEV_USER_ID stands in when auth is disabled.
          user_id: DEV_USER_ID ?? clerk.userId,
          clerk_session_token: clerk.token,
          google_api_key: k.google_api_key || undefined,
          openai_api_key: k.openai_api_key || undefined,
          anthropic_api_key: k.anthropic_api_key || undefined,
          tavily_api_key: k.tavily_api_key || undefined,
          model_id: k.model_id || undefined,
          // A reconnect resumes the session this socket's predecessor was
          // given, even after the prop's id was dropped for an identity change.
          session_id:
            resumeSessionRef.current ||
            (dropSessionIdRef.current ? undefined : sessionIdRef.current) ||
            undefined,
        })
      );
    };

    ws.onmessage = (event: MessageEvent) => {
      let data: WsMessage;
      try {
        data = JSON.parse(event.data as string) as WsMessage;
      } catch {
        return; // malformed frame: drop it rather than crash the handler
      }
      if (typeof data !== "object" || data === null) return;

      switch (data.type) {
        case "auth_success":
          authed = true;
          reconnectAttemptRef.current = 0;
          setStatus("connected");
          setFreeTrial(
            data.free_trial ? { queries: data.free_trial_queries ?? 0 } : null
          );
          if (data.session_id) {
            resumeSessionRef.current = data.session_id;
            setActiveSessionId(data.session_id);
            // If resuming, fetch and display prior messages
            if (data.resumed) {
              api
                .messages(data.session_id, ticker)
                .then((body) => {
                  // The socket was superseded (identity change) while fetching.
                  if (wsRef.current !== ws) return;
                  setMessages(
                    body.messages.map((m) => ({
                      id: crypto.randomUUID(),
                      role: m.role,
                      content: m.content,
                    }))
                  );
                })
                .catch(() => {
                  // Non-2xx (or malformed body): say so rather than show a blank chat.
                  setMessages((prev) => [
                    ...prev,
                    {
                      id: crypto.randomUUID(),
                      role: "assistant",
                      content: "Couldn't load previous messages.",
                      isStreaming: false,
                    },
                  ]);
                });
            }
          }
          break;

        case "thinking": {
          const id = streamingIdRef.current;
          if (id === null) {
            const newId = crypto.randomUUID();
            streamingIdRef.current = newId;
            setMessages((prev) => [
              ...prev,
              {
                id: newId,
                role: "assistant",
                content: "",
                thinking: data.message ?? "",
                isStreaming: true,
                status: "Thinking…",
              },
            ]);
          } else {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === id
                  ? { ...m, thinking: (m.thinking ?? "") + (data.message ?? "") }
                  : m
              )
            );
          }
          break;
        }

        case "token":
        case "response": {
          const id = streamingIdRef.current;
          const isToken = data.type === "token";
          if (!isToken) lastAnswerIdRef.current = id;
          if (id === null) {
            const newId = crypto.randomUUID();
            if (!isToken) lastAnswerIdRef.current = newId;
            // A final response closes the cycle; a token opens one.
            streamingIdRef.current = isToken ? newId : null;
            setMessages((prev) => [
              ...prev,
              {
                id: newId,
                role: "assistant",
                content: data.message ?? "",
                isStreaming: isToken,
                status: isToken ? "Responding…" : undefined,
              },
            ]);
          } else {
            if (!isToken) streamingIdRef.current = null;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === id
                  ? {
                      ...m,
                      content: isToken
                        ? m.content + (data.message ?? "")
                        : (data.message ?? ""),
                      isStreaming: isToken,
                      status: isToken ? "Responding…" : undefined,
                    }
                  : m
              )
            );
          }
          if (!isToken) {
            setCompletedAnswers((n) => n + 1);
            // Clean up any leftover status-only messages (e.g. "Processing query…")
            // that were created by earlier node/tool events for this response cycle.
            setMessages((prev) =>
              prev.filter((m) => !(m.isStreaming && !m.content))
            );
          }
          break;
        }

        case "figure_checks": {
          const id = lastAnswerIdRef.current;
          lastAnswerIdRef.current = null; // at most one frame per answer
          const checks = parseFigureChecks(data.checks);
          if (id === null || checks.length === 0) break;
          setMessages((prev) =>
            prev.map((m) =>
              m.id === id && !m.figureChecks ? { ...m, figureChecks: checks } : m
            )
          );
          break;
        }

        case "node": {
          const id = streamingIdRef.current;
          if (id === null) {
            const newId = crypto.randomUUID();
            streamingIdRef.current = newId;
            setMessages((prev) => [
              ...prev,
              {
                id: newId,
                role: "assistant",
                content: "",
                isStreaming: true,
                status: data.message ?? "Processing…",
              },
            ]);
          } else {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === id ? { ...m, status: data.message ?? m.status } : m
              )
            );
          }
          break;
        }

        case "tool": {
          const id = streamingIdRef.current;
          if (id === null) break;
          setMessages((prev) =>
            prev.map((m) =>
              m.id === id
                ? {
                    ...m,
                    status: data.message ?? `Running ${data.tool ?? "tool"}…`,
                  }
                : m
            )
          );
          break;
        }

        case "error": {
          if (!authed) rejected = true;
          else setCompletedAnswers((n) => n + 1);
          const id = streamingIdRef.current;
          streamingIdRef.current = null;
          lastAnswerIdRef.current = null;
          const errorText = `Error: ${data.message ?? "Unknown error"}`;
          if (id === null) {
            setMessages((prev) => [
              ...prev,
              {
                id: crypto.randomUUID(),
                role: "assistant",
                content: errorText,
                isStreaming: false,
              },
            ]);
          } else {
            // Close the in-flight bubble in place: keep any partial answer and
            // append the error, instead of leaving it spinning beside a new one.
            setMessages((prev) =>
              prev.map((m) =>
                m.id === id
                  ? {
                      ...m,
                      content: m.content ? `${m.content}\n\n${errorText}` : errorText,
                      isStreaming: false,
                      status: undefined,
                    }
                  : m
              )
            );
          }
          break;
        }

        default:
          break;
      }
    };

    ws.onclose = (event: CloseEvent) => {
      // A superseded socket (ticker/identity change) closes after its
      // replacement is already open; don't clobber the new socket's state.
      if (wsRef.current !== ws) return;
      streamingIdRef.current = null;

      if (rejected || NO_RECONNECT_CODES.has(event.code)) {
        terminalCloseRef.current = true;
        setStatus("disconnected");
        return;
      }

      // Transient drop: close out any half-streamed bubble (the rest of that
      // answer is lost) and retry with backoff.
      setMessages((prev) =>
        prev
          .filter((m) => !(m.isStreaming && !m.content))
          .map((m) =>
            m.isStreaming
              ? {
                  ...m,
                  content: `${m.content}\n\n_Connection lost: this answer was cut off._`,
                  isStreaming: false,
                  status: undefined,
                }
              : m
          )
      );
      const attempt = reconnectAttemptRef.current;
      if (attempt >= MAX_RECONNECT_ATTEMPTS) {
        reconnectAttemptRef.current = 0;
        setStatus("disconnected");
        return;
      }
      reconnectAttemptRef.current = attempt + 1;
      setStatus("reconnecting");
      const ceiling = Math.min(RECONNECT_MAX_MS, RECONNECT_BASE_MS * 2 ** attempt);
      const delay = ceiling / 2 + Math.random() * (ceiling / 2);
      reconnectTimerRef.current = setTimeout(() => {
        reconnectTimerRef.current = null;
        // Hidden tab: hold the retry; the visibility handler resumes it.
        if (!document.hidden) connectRef.current();
      }, delay);
    };

    ws.onerror = () => {
      // Mid-backoff failures stay "reconnecting"; onclose decides what's next.
      if (wsRef.current === ws && reconnectAttemptRef.current === 0) setStatus("error");
    };

  }, [ticker, ready, userId]); // keys/sessionId read from refs at call time

  useLayoutEffect(() => {
    connectRef.current = connect;
  }, [connect]);

  useEffect(() => {
    // Opens the external WebSocket and mirrors its status into state.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    connect();

    // Tab back in view or network back: restart the backoff cycle at once.
    const resume = () => {
      if (document.hidden || terminalCloseRef.current) return;
      if (wsRef.current?.readyState === WebSocket.OPEN) return;
      reconnectAttemptRef.current = 0;
      connect();
    };

    document.addEventListener("visibilitychange", resume);
    window.addEventListener("online", resume);
    return () => {
      document.removeEventListener("visibilitychange", resume);
      window.removeEventListener("online", resume);
      // Intentional close (unmount, ticker/identity change): cancel any pending
      // retry and detach the socket so its onclose is treated as superseded.
      if (reconnectTimerRef.current !== null) {
        clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      reconnectAttemptRef.current = 0;
      resumeSessionRef.current = null;
      terminalCloseRef.current = false;
      const ws = wsRef.current;
      wsRef.current = null;
      ws?.close();
    };
  }, [connect]);

  const sendMessage = useCallback((text: string) => {
    if (wsRef.current?.readyState !== WebSocket.OPEN) return;
    streamingIdRef.current = null;
    lastAnswerIdRef.current = null;
    setMessages((prev) => [
      ...prev,
      { id: crypto.randomUUID(), role: "user", content: text },
    ]);
    wsRef.current.send(JSON.stringify({ type: "query", message: text }));
  }, []);

  return {
    messages,
    status,
    activeSessionId,
    sendMessage,
    freeTrial,
    authFailed,
    completedAnswers,
  };
}
