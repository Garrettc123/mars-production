import os
import hmac
import time
from datetime import datetime, timezone
from typing import Any, Dict, Literal, Optional

import anthropic
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import mars_router

# ---------------------------------------------------------------------------
# App initialization
# ---------------------------------------------------------------------------

VERSION = "1.1.0"

app = FastAPI(
    title="MARS API",
    description=(
        "Metacognitive AI Reasoning System — self-reflective reasoning engine "
        "with uncertainty-aware routing"
    ),
    version=VERSION,
)

_start_time: float = time.time()


def _get_client() -> anthropic.Anthropic:
    """Return a configured Anthropic client (lazy so tests can patch env vars)."""
    return anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def _require_api_key(x_api_key: Optional[str]) -> None:
    """Fail closed when config or an exact bearer-equivalent token is missing."""
    expected = os.getenv("MARS_API_KEY", "")
    if len(expected.encode("utf-8")) < 32:
        raise HTTPException(status_code=503, detail="MARS authentication not configured")
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _require_inference_enabled() -> None:
    """Disable paid provider inference by default; a configured key is not approval."""
    if os.getenv("MARS_INFERENCE_ENABLED", "").lower() != "true":
        raise HTTPException(status_code=503, detail="Model inference is disabled")
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(status_code=503, detail="Model provider is not configured")
    if not os.getenv("MARS_STANDARD_MODEL") or not os.getenv("MARS_DEEP_MODEL"):
        raise HTTPException(status_code=503, detail="Explicit supported model IDs required")



def _upstream_error(exc: Exception) -> HTTPException:
    """Map an Anthropic API failure to a 502 without leaking request details."""
    return HTTPException(
        status_code=502, detail=f"Upstream model error: {exc.__class__.__name__}"
    )


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class ReasonRequest(BaseModel):
    query: str = Field(min_length=1, max_length=12000)
    # Caps the deep path only; the standard path uses MARS_STANDARD_MAX_TOKENS.
    max_tokens: Optional[int] = Field(default=None, ge=1, le=4096)
    # auto: cheap pass first, escalate to deep only when uncertain (default).
    # standard: cheap pass + score, never escalate. deep: always deep.
    route: Optional[Literal["auto", "standard", "deep"]] = None


class MetacognizeRequest(BaseModel):
    reasoning: str = Field(min_length=1, max_length=12000)
    context: Optional[str] = Field(default=None, max_length=4000)
    max_tokens: int = Field(default=4096, ge=1, le=4096)


class OptimizeRequest(BaseModel):
    task: str = Field(min_length=1, max_length=12000)
    iterations: int = 3
    max_tokens: int = Field(default=4096, ge=1, le=4096)


class NWUPayload(BaseModel):
    nwu_version: str
    event_type: str
    source: str
    target: str
    auth_token: str
    payload: Dict[str, Any]
    timestamp: str


def _utility_call(client: Any, *, system: str, prompt: str, max_tokens: int):
    """Single call on the deep model for the metacognize / optimize endpoints."""
    cfg = mars_router.load_config()
    result = mars_router.call(
        client,
        model=cfg.deep_model,
        effort=cfg.utility_effort,
        max_tokens=max_tokens,
        system=system,
        query=prompt,
    )
    return result.text, cfg.deep_model


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["system"])
async def health():
    """Simple liveness probe."""
    return {"status": "healthy", "service": "MARS"}


@app.get("/api/status", tags=["system"])
async def status():
    """Return runtime status, uptime, and routing configuration."""
    cfg = mars_router.load_config()
    uptime_seconds = round(time.time() - _start_time, 2)
    return {
        "service": "MARS",
        "version": VERSION,
        "uptime_seconds": uptime_seconds,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": cfg.standard_model,
        "models": {"standard": cfg.standard_model, "deep": cfg.deep_model},
        "routing": {
            "default_route": cfg.default_route,
            "threshold": cfg.threshold,
            "score_version": mars_router.SCORE_VERSION,
        },
    }


@app.post("/api/reason", tags=["reasoning"])
def reason(request: ReasonRequest, x_api_key: Optional[str] = Header(None)):
    """Primary reasoning endpoint with uncertainty-aware routing.

    Runs a cheap standard pass that reports its own confidence and escalates to the
    deep path only when uncertainty >= the threshold (or the pass is truncated or
    unscored). The `route` object in the response says which path answered and why.
    """
    _require_api_key(x_api_key)
    _require_inference_enabled()
    client = _get_client()
    try:
        result = mars_router.run(
            client, request.query, route=request.route, max_tokens=request.max_tokens
        )
    except anthropic.APIError as exc:
        raise _upstream_error(exc) from exc
    return {
        "reasoning": result.answer,
        "model": result.model,
        "success": True,
        "route": result.public(),
    }


@app.get("/api/routing/stats", tags=["reasoning"])
def routing_stats(x_api_key: Optional[str] = Header(None)):
    """In-memory routing counters since process start: how often the deep path runs."""
    _require_api_key(x_api_key)
    return {**mars_router.STATS.snapshot(), "durable": False, "scope": "process_local"}


@app.post("/api/metacognize", tags=["reasoning"])
def metacognize(
    request: MetacognizeRequest,
    x_api_key: Optional[str] = Header(None),
):
    """Metacognitive self-reflection endpoint."""
    _require_api_key(x_api_key)
    _require_inference_enabled()
    client = _get_client()
    context_block = f"\n\nAdditional context: {request.context}" if request.context else ""
    prompt = (
        f"Reflect on the following reasoning and identify any flaws, "
        f"blind spots, or improvements:{context_block}\n\n{request.reasoning}"
    )
    try:
        text, model = _utility_call(
            client,
            system=(
                "You are MARS (Metacognitive AI Reasoning System). "
                "Your role is to critically examine reasoning, identify weaknesses, "
                "and produce an improved, self-corrected analysis."
            ),
            prompt=prompt,
            max_tokens=request.max_tokens,
        )
    except anthropic.APIError as exc:
        raise _upstream_error(exc) from exc
    return {"reflection": text, "model": model, "success": True}


@app.post("/api/optimize", tags=["reasoning"])
def optimize(
    request: OptimizeRequest,
    x_api_key: Optional[str] = Header(None),
):
    """Iterative self-optimization endpoint (1–5 iterations)."""
    _require_api_key(x_api_key)
    _require_inference_enabled()
    iterations = max(1, min(request.iterations, 5))
    client = _get_client()

    current_output: str = ""
    history: list[dict] = []
    model = mars_router.load_config().deep_model

    for i in range(iterations):
        if i == 0:
            prompt = request.task
        else:
            prompt = (
                f"Previous attempt:\n{current_output}\n\n"
                f"Reflect on the above and produce a significantly improved version "
                f"for the original task: {request.task}"
            )
        try:
            current_output, model = _utility_call(
                client,
                system=(
                    "You are MARS (Metacognitive AI Reasoning System). "
                    "Each iteration you must improve upon the previous attempt."
                ),
                prompt=prompt,
                max_tokens=request.max_tokens,
            )
        except anthropic.APIError as exc:
            raise _upstream_error(exc) from exc
        history.append({"iteration": i + 1, "output": current_output})

    return {
        "final_output": current_output,
        "iterations_completed": iterations,
        "history": history,
        "model": model,
        "success": True,
    }


@app.post("/nwu-listener", tags=["nwu"])
async def nwu_listener(data: NWUPayload):
    """NWU Protocol ingress — preserve agent opportunity handshake from main."""
    expected_token = os.getenv("INTERNAL_AGENT_TOKEN")
    if not expected_token or data.auth_token != expected_token:
        raise HTTPException(status_code=401, detail="Unauthorized NWU payload")

    if data.event_type == "opportunity_detected":
        opportunity = data.payload
        return {
            "status": "acknowledged",
            "nwu_receipt": datetime.now(timezone.utc).isoformat(),
            "action": "acknowledged_no_execution",
            "opportunity_id": opportunity.get("id") if isinstance(opportunity, dict) else None,
        }

    return {"status": "ignored", "reason": "unsupported_event_type"}
