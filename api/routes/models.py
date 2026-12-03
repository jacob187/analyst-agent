"""Model registry endpoint — serves available LLM models to the frontend."""

import logging
import os
import sqlite3

from fastapi import APIRouter, Depends, Request

from agents.model_registry import get_all_models
from api import dependencies, llm_concurrency
from api.db import get_llm_usage
from api.dependencies import (
    ANON_FREE_QUERIES,
    ApiKeys,
    free_trial_ip_key,
    free_trial_key,
    free_trial_model_id,
    free_trial_open,
    get_api_keys,
    operator_may_lend,
)
from api.rate_limit import client_ip

logger = logging.getLogger(__name__)

router = APIRouter(tags=["models"])

# Budget units one chat question costs, for `approx_questions_remaining`: a
# question averaged ~3.5 default-model calls in the benchmark (router + answer
# + history summary; more with tools or planning), rounded up.
UNITS_PER_QUESTION = 4


@router.get("/models")
async def list_models():
    """Return all available LLM models with their metadata.

    No auth required — the model list is public configuration data
    used by the frontend to populate the model selector dropdown.
    """
    return {"models": [m.model_dump() for m in get_all_models()]}


@router.get("/env-keys")
async def env_keys(keys: ApiKeys = Depends(get_api_keys)):
    """Return which API keys are available to this caller from server env vars.

    Never the key values. Operator-key coverage is reported only to callers
    allowed to spend the operator's env keys (signed-in or self-host),
    mirroring the resolver's `_env_keys_allowed` gate: an anonymous caller sees
    nothing covered even when the operator has keys configured, so the UI never
    advertises a key the chat/filings path would then refuse. `is_operator_paid`
    reflects that gated resolution (no provider headers are sent to this
    endpoint, so an env key only resolves when the caller is allowed).

    Coverage is per model: `operator_models` lists the ids the operator's key
    pays for this caller (key resolved AND `operator_may_lend` — self-host
    lends every model). The per-provider booleans (`google`/`openai`/
    `anthropic`) mean "at least one of that provider's models is in
    `operator_models`", so a provider whose models are all non-lendable reads
    false. SEC_HEADER is a global server identity, reported to everyone.

    `free_trial_model_id` is reported to everyone, including anonymous
    callers, when the operator has configured a key for it and today's global
    trial cap isn't spent — it's the one deliberate exception to the gate
    above (see `api.dependencies.free_trial_key`).
    """
    trial_open = await free_trial_open()
    covered = [
        m for m in get_all_models()
        if keys.is_operator_paid(m.provider) and operator_may_lend(m)
    ]
    covered_providers = {m.provider for m in covered}
    return {
        "google": "google_genai" in covered_providers,
        "openai": "openai" in covered_providers,
        "anthropic": "anthropic" in covered_providers,
        "operator_models": [m.id for m in covered],
        "sec_header": bool(os.getenv("SEC_HEADER")),
        "tavily": bool(keys.tavily_api_key),
        "free_trial_model_id": free_trial_model_id() if trial_open else None,
        "free_trial_queries": ANON_FREE_QUERIES,
    }


@router.get("/usage")
async def usage(request: Request, keys: ApiKeys = Depends(get_api_keys)):
    """Today's operator-paid allowance left for this caller (UTC day).

    Signed in (a verified Clerk user, or the self-host operator id): budget
    units from `user_llm_usage`, the limit `user_daily_budget()`, and
    `global_exhausted` once every signed-in user's pool is spent.
    `approx_questions_remaining` is `units_remaining // UNITS_PER_QUESTION`.

    Anonymous: this IP's free-trial queries left, and `global_exhausted` once
    the trial's global daily cap is spent. Trial fields are null when no
    trial is offered (no free-tier model or no operator key for it).

    Unknown or unreadable counts are null, never a 500: the UI hides them.
    """
    body = {
        "signed_in": keys.user_id is not None,
        "units_used": None,
        "units_limit": None,
        "units_remaining": None,
        "global_exhausted": False,
        "approx_questions_remaining": None,
        "trial_queries_remaining": None,
        "trial_queries_limit": None,
    }
    try:
        if keys.user_id is not None:
            used = await llm_concurrency.read_budget_usage(keys.user_id)
            limit = llm_concurrency.user_daily_budget()
            remaining = max(0, limit - used.user)
            body.update(
                units_used=used.user,
                units_limit=limit,
                units_remaining=remaining,
                global_exhausted=used.overall >= llm_concurrency.LLM_GLOBAL_DAILY_BUDGET,
                approx_questions_remaining=remaining // UNITS_PER_QUESTION,
            )
        elif free_trial_model_id() and free_trial_key():
            ip_used = await get_llm_usage(free_trial_ip_key(client_ip(request)))
            trial_used = await get_llm_usage(dependencies.FREE_TRIAL_GLOBAL_USAGE_KEY)
            limit = dependencies.ANON_FREE_QUERIES
            body.update(
                global_exhausted=trial_used >= dependencies.ANON_FREE_DAILY_CAP,
                trial_queries_remaining=max(0, limit - ip_used),
                trial_queries_limit=limit,
            )
    except (sqlite3.Error, OSError):
        logger.exception("Could not read today's usage for /usage")
    return body
