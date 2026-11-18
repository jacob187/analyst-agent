"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useAuthReady } from "@/hooks/useAuthReady";
import type { UsageResponse } from "@/types";

export type UsageNotice =
  | { kind: "exhausted" }
  | { kind: "remaining"; text: string };

/** What to tell the user about their allowance, or null when there is nothing to say. */
export function describeUsage(usage: UsageResponse): UsageNotice | null {
  const trial =
    usage.trial_queries_remaining !== null && usage.trial_queries_limit !== null;

  if (usage.signed_in) {
    if (
      usage.global_exhausted ||
      usage.approx_questions_remaining === 0 ||
      usage.units_remaining === 0
    ) {
      return { kind: "exhausted" };
    }
    const n = usage.approx_questions_remaining;
    if (n === null) return null;
    return {
      kind: "remaining",
      text: `About ${n} ${n === 1 ? "question" : "questions"} left today`,
    };
  }

  if (usage.global_exhausted || (trial && usage.trial_queries_remaining === 0)) {
    return { kind: "exhausted" };
  }
  if (!trial) return null;
  return {
    kind: "remaining",
    text: `${usage.trial_queries_remaining} of ${usage.trial_queries_limit} free questions left today`,
  };
}

/**
 * The caller's remaining operator-paid allowance from `GET /usage`. Refetches
 * once Clerk settles, on identity change, and whenever `refreshKey` changes
 * (bump it after each answer). Returns null while loading, for another
 * identity's stale answer, when `enabled` is false, and when the endpoint is
 * missing (404) or fails, so callers just hide the indicator.
 */
export function useUsage(refreshKey: number, enabled = true): UsageResponse | null {
  const { userId, ready } = useAuthReady();
  const [state, setState] = useState<{
    identity: string | null;
    data: UsageResponse | null;
  } | null>(null);

  useEffect(() => {
    if (!ready || !enabled) return;
    let cancelled = false;
    api
      .usage()
      .then((data) => { if (!cancelled) setState({ identity: userId, data }); })
      .catch(() => { if (!cancelled) setState({ identity: userId, data: null }); });
    return () => { cancelled = true; };
  }, [ready, enabled, userId, refreshKey]);

  return enabled && state !== null && state.identity === userId ? state.data : null;
}
