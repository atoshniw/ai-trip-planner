# Personalized News Agent — One‑Page PRD (Repo‑Aligned)

## Vision & objectives
- Deliver a trustworthy, personalized daily brief that saves time and builds a reading habit.
- Objectives: high relevance, transparent sourcing, and fast consumption with clear drill‑downs.

## Target users & JTBD
- Busy professionals and enthusiasts tracking multiple domains.
- JTBD: “Give me a concise, reliable brief tailored to my topics, with links to the originals.”

## MVP scope (mapped to this repo)
- Reuse FastAPI app and LangGraph pattern from `backend/main.py`.
- Replace trip agents with news agents: `ingest` → `summarize` → `rank` → `assemble_brief`.
- Expose a main endpoint analogous to `/plan-trip` that returns a Markdown brief and tool call trace.
- Minimal frontend: adapt `frontend/index.html` to collect topics and render the brief.

## User stories & acceptance criteria
- Select topics and get a daily brief with 5–10 items.
  - AC: ≥80% of items match selected topics; each item shows source and time.
- Provide feedback (More/Less like this) that influences future briefs.
  - AC: Preference impact visible within 3 days.
- Mute sources/keywords.
  - AC: Muted items do not appear from the next brief onward.

## Functional requirements
- Ingestion tool: fetch RSS/APIs hourly, de‑duplicate, normalize fields (title, url, source, published_at).
- Summarization tool: 2–3 sentence unbiased summary with citation back to original link.
- Ranking tool: score by topic match, freshness, source quality, and prior feedback; enforce diversity caps.
- Brief assembly: 5–10 items; include “Why shown” (matched topics) and source metadata.
- Feedback endpoint to record like/dislike per item.

## Non‑functional requirements
- Latency: P95 brief generation < 3s warm (summaries cached); < 6s cold.
- Reliability: hourly ingestion retries; error rate < 2%.
- Privacy: store minimal prefs and feedback; support deletion on request.
- Observability: optional Arize/OpenInference instrumentation via env (as in current repo).

## API contract (initial)
- POST `/plan-brief`
```
{
  "topics": ["AI", "US politics"],
  "max_items": 8,
  "blocked_sources": ["example.com"],
  "tone": "brief" | "standard" | "in_depth"
}
```
Response:
```
{
  "result": "<markdown brief>",
  "tool_calls": [ { "agent": "summarize", "tool": "summarize_article", "args": {"url": "..."} } ]
}
```
- POST `/feedback`
```
{ "item_id": "...", "signal": "like" | "dislike" }
```
- GET `/health` (unchanged)

## Architecture mapping (LangGraph)
- State: `messages`, `user_prefs`, `candidates`, `summaries`, `ranked`, `final`, `tool_calls`.
- Nodes:
  - `ingest_agent`: tools `fetch_rss`, `dedupe`, optional `enrich_entities`.
  - `summarize_agent`: tool `summarize_article(url, tone)`; cache results.
  - `rank_agent`: tool `rank_candidates(candidates, prefs)` with diversity constraints.
  - `assemble_brief_agent`: formats Markdown with “Why shown” and citations.

## Data model (lightweight MVP)
- `items(id, url, source, published_at, title, entities)`
- `summaries(item_id, tone, text, created_at)`
- `signals(user_id, item_id, signal, ts)`
- Storage: SQLite or Airtable (reuse `optional/airtable` integration if desired).

## Success metrics (90 days)
- Activation: ≥60% complete onboarding and receive first brief in 24h.
- Relevance: ≥4.3/5 perceived relevance; <3% off‑topic items.
- Engagement: ≥35% 7‑day retention; ≥4 items opened/week per retained user.
- Performance: P95 `/plan-brief` ≤ 3s warm; ingestion coverage ≥90% of configured sources.

## Risks & mitigations
- Hallucinated summaries → enforce citation alignment; fallback to extractive summaries on low confidence.
- Filter bubbles → topic/source diversity caps; 1 “Adjacent topic” slot per brief.
- Source/licensing issues → curated list; respect robots/paywalls; clear attribution.

## Rollout plan
- Week 1–2: Ingestion + dedupe tools; `plan-brief` with extractive summaries and basic ranking.
- Week 3: Abstractive summaries with citations; diversity constraints; cache.
- Week 4: Frontend polish, `/feedback` endpoint, metrics; beta release.
