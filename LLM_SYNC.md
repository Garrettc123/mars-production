# MARS / Garcar LLM sync pointer

**Canonical coordination packet:** https://github.com/Garrettc123/garcar-enterprise-sync-core/blob/main/LLM_SYNC.md

This file intentionally points to the canonical packet instead of maintaining a second, drifting copy. Read the canonical packet before any Garcar/MARS task.

## MARS implementation references
- Repository: https://github.com/Garrettc123/mars-production
- Router implementation: `mars_router.py` on `main`
- API status endpoint documented in README: `GET /api/status`
- Liveness endpoint documented in README: `GET /health`
- Historical PR reference: https://github.com/Garrettc123/mars-production/pull/7

## Verification state — 2026-10-25
- Source files and endpoint documentation were read from GitHub.
- **Live host health and deployed API version have not been verified in this task.**
- A prior note said the host still needed redeployment so Docker would include `mars_router.py`; treat that as unresolved until a live read-only status check confirms the version.
- Do not claim model-to-model synchronization from the presence of this file. It is a documentation pointer, not a running sync service.
- Revenue accounting: count only a real Stripe payment confirmed as paid/settled; pipeline values, invoices, and test charges are not collected cash.

## Required handoff
Use the canonical packet's sync protocol, evidence labels, approval gates, and no-new-spend constraint. If an AI provider has no authenticated connector/API path, mark it blocked and do not claim it was contacted.
