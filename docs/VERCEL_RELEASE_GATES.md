# MARS protected Vercel preview

Canonical ASGI: `main:app` imports the authenticated `mars_api:app`.
Vercel's Python/FastAPI detection should use this entrypoint. Never select
`mars_router.py` as a web function; it is a module, not an ASGI app.

**Default lock:** `MARS_INFERENCE_ENABLED=false` and the existing Vercel
ignored-build configuration stay unchanged. The credential `MARS_API_KEY`
must be 32 UTF-8 bytes or more, with `ANTHROPIC_API_KEY` and reviewed
`MARS_STANDARD_MODEL` / `MARS_DEEP_MODEL` IDs provisioned separately.
Providing a provider key does not authorize inference.

Check `GET /health` for liveness only. A successful `GET /api/status`
does not verify model availability, storage, cost budgets or inference.
CI uses mocked provider tests; zero paid calls required.

Do not activate until: protected preview, exact commit provenance,
negative unauthorized-call tests, per-request token caps, provider budget
approval and external durable counters/receipts if operational telemetry
is required. Do not run `/api/reason`, `/api/metacognize` or
`/api/optimize` with a real provider during pre-approval checks.
