"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { WS_BASE, DEV_USER_ID } from "@/lib/constants";
import { api, getClerkIdentity } from "@/lib/api";
import { useAuthReady } from "@/hooks/useAuthReady";
import type { ApiKeys, StreamingMessage, WsMessage } from "@/types";

export type WsStatus = "connecting" | "connected" | "disconnected" | "error";

const RECONNECT_BASE_MS = 1000;
const RECONNECT_MAX_MS = 30_000;
const CONNECTION_LOST_NOTE = "Connection lost — reconnecting…";

/** Exponential backoff (1s, 2s, 4s … capped at 30s) with equal jitter. */
export function reconnectDelay(attempt: number, random = Math.random): number {
  const ceiling = Math.min(RECONNECT_MAX_MS, RECONNECT_BASE_MS * 2 ** attempt);
  return ceiling / 2 + random() * (ceiling / 2);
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
  // Reconnect bookkeeping: pending retry timer and consecutive failed attempts.
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const attemptRef = useRef(0);
  // Server session the transcript on screen belongs to, so a reconnect resumes
  // it instead of starting an empty one.
  const activeSessionRef = useRef<{ ticker: string; id: string } | null>(null);

  // ── Refs for unstable values ────────────────────────────────────────────────
  // Reading from refs inside connect() means we never need them as deps,
  // so the effect only fires once per ticker change (not on every render).
  // Synced in a layout effect (not during render), which runs before the
  // passive effects below, so connect() still sees the current values.
  const keysRef = useRef(keys);
  const sessionIdRef = useRef(sessionId);
  // connect() schedules its own retries through this ref.
  const connectRef = useRef<() => void>(() => {});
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
    // Any connect supersedes a pending retry.
    if (reconnectTimerRef.current !== null) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const identity = userId ?? null;
    if (identityRef.current !== undefined && identityRef.current !== identity) {
      // Signed in/out mid-chat: the superseded socket's in-flight bubble will
      // never complete and its transcript isn't the new session's history.
      streamingIdRef.current = null;
      dropSessionIdRef.current = true;
      activeSessionRef.current = null;
      setMessages([]);
      setActiveSessionId(null);
    }
    identityRef.current = identity;

    setStatus("connecting");
    const ws = new WebSocket(`${WS_BASE}/ws/chat/${ticker}`);
    wsRef.current = ws;
    // Per-socket: the server accepted the auth frame, and it rejected this
    // connection with an error frame before that (retrying can't help).
    let authenticated = false;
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
          // The session this identity already holds wins; the prop was
          // resolved for the previous identity once it changes.
          session_id:
            (activeSessionRef.current?.ticker === ticker
              ? activeSessionRef.current.id
              : undefined) ||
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
          authenticated = true;
          attemptRef.current = 0; // a connection the server accepted: reset backoff
          setStatus("connected");
          setFreeTrial(
            data.free_trial ? { queries: data.free_trial_queries ?? 0 } : null
          );
          if (data.session_id) {
            activeSessionRef.current = { ticker, id: data.session_id };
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
          if (id === null) {
            const newId = crypto.randomUUID();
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
          const id = streamingIdRef.current;
          streamingIdRef.current = null;
          if (!authenticated) rejected = true;
          else setCompletedAnswers((n) => n + 1);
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
      setStatus("disconnected");

      // The drop cut off a reply mid-stream: end that bubble with a note
      // instead of leaving it spinning.
      const id = streamingIdRef.current;
      streamingIdRef.current = null;
      if (id !== null) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === id
              ? {
                  ...m,
                  content: m.content
                    ? `${m.content}\n\n${CONNECTION_LOST_NOTE}`
                    : CONNECTION_LOST_NOTE,
                  isStreaming: false,
                  status: undefined,
                }
              : m
          )
        );
      }

      // The server turned this connection away (error frame before auth, or a
      // policy close): retrying would just repeat the refusal.
      if (rejected || (!authenticated && event.code === 1008)) return;
      // Hidden tabs resume from the visibilitychange handler instead.
      if (document.hidden) return;

      const delay = reconnectDelay(attemptRef.current);
      attemptRef.current += 1;
      reconnectTimerRef.current = setTimeout(() => {
        reconnectTimerRef.current = null;
        connectRef.current();
      }, delay);
    };

    ws.onerror = () => {
      if (wsRef.current === ws) setStatus("error");
    };

  }, [ticker, ready, userId]); // keys/sessionId read from refs at call time

  useLayoutEffect(() => {
    connectRef.current = connect;
  }, [connect]);

  useEffect(() => {
    // Opens the external WebSocket and mirrors its status into state.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    connect();

    // Resume at once when the tab is shown again or the network returns,
    // skipping any backoff wait.
    const resume = () => {
      if (document.hidden) return;
      const state = wsRef.current?.readyState;
      if (state === WebSocket.OPEN || state === WebSocket.CONNECTING) return;
      connect();
    };

    document.addEventListener("visibilitychange", resume);
    window.addEventListener("online", resume);
    return () => {
      document.removeEventListener("visibilitychange", resume);
      window.removeEventListener("online", resume);
      // Intentional close (unmount, ticker or identity change): no retry.
      if (reconnectTimerRef.current !== null) {
        clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
      const ws = wsRef.current;
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
    };
  }, [connect]);

  const sendMessage = useCallback((text: string) => {
    if (wsRef.current?.readyState !== WebSocket.OPEN) return;
    streamingIdRef.current = null;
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
