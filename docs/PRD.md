# AI Trip Planner Agent — Product Requirements Document (PRD)

## 1. Product summary
- **Goal**: Help travelers generate credible, customizable itineraries in seconds.
- **Primary users**: Casual travelers planning short trips (2–10 days).
- **Job-to-be-done**: “When I’m planning a trip, I want a fast, trustworthy starting itinerary I can tweak, so I can feel confident and save time.”

## 2. Scope
### 2.1 MVP (this repo)
- Web app served by FastAPI backend.
- Endpoint `POST /plan-trip` accepts `destination`, `duration`, optional `budget`, `interests`, `travel_style`.
- LangGraph pipeline executes four agents: research → budget → local → itinerary.
- Returns single itinerary string and a minimal `tool_calls` trace.
- Static frontend (`frontend/index.html`) submits requests and renders Markdown.

### 2.2 vNext (high-value additions)
- Editable itinerary with scoped re-generation (per day/per section).
- Real data integrations replacing placeholders (weather, POIs, hours/prices, transit).
- Save/share/export itineraries (shareable links, PDF print polish).

### 2.3 Out of scope (for now)
- Full booking flows (flights/hotels/tickets).
- User accounts, payments, or multi-user collaboration.

## 3. Users & use cases
1) Quick inspiration for a weekend trip.
2) Structured plan for a 5–7 day vacation with interests (food, culture).
3) Budget framing: understand rough spend categories.

## 4. Requirements
### 4.1 Functional
- F1: Generate an itinerary from user inputs via `POST /plan-trip`.
- F2: Show a readable, printable itinerary in the UI.
- F3: Provide a basic health check via `GET /health`.
- F4: Record which helper tools were used (returned in `tool_calls`).

### 4.2 Non-functional
- N1: P95 response time ≤ 6s for 5-day itineraries (OpenAI/OpenRouter).
- N2: Fresh sessions must work without auth (CORS enabled).
- N3: Observability optional but supported (Arize/OpenInference env-gated).
- N4: Deterministic test mode using `TEST_MODE=1` fake LLM.

## 5. Success metrics
- M1: Task success — ≥70% of users get a first itinerary without error.
- M2: Quality — CSAT ≥4.2/5 on usefulness/readability.
- M3: Engagement — ≥40% of sessions trigger “Print / PDF” or copy content.
- M4: Performance — P95 latency ≤ 6s; error rate < 2%.

## 6. User stories & acceptance criteria
1) As a traveler, I can submit destination and duration to get an itinerary.
   - AC: `POST /plan-trip` returns 200 with `result` string > 200 chars for typical inputs.
2) As a traveler, I can include interests and budget style to tailor suggestions.
   - AC: Output mentions interests at least once; budget language appears.
3) As a traveler, I can print or save to PDF from the UI.
   - AC: “Print / PDF” button triggers the browser print dialog; layout is readable.

## 7. UX outline (current)
- Single-page UI with hero, features, a form (destination, days, budget select, interests), and a results card.
- Loading state while planning; error card on failure.

## 8. API contract
### 8.1 `POST /plan-trip`
Request body (JSON):
```
{
  "destination": "Kyoto, Japan",            // string, required
  "duration": "5 days",                     // string, required
  "budget": "moderate" | "budget" | "luxury", // optional
  "interests": "food, culture",             // optional
  "travel_style": "standard"                // optional
}
```
Response body (200):
```
{
  "result": "<markdown itinerary>",
  "tool_calls": [ { "agent": "budget", "tool": "attraction_prices", "args": { ... } } ]
}
```

### 8.2 `GET /health`
Response: `{ "status": "healthy", "service": "ai-trip-planner" }`

## 9. Architecture
- Frontend: static HTML + Tailwind; fetches backend via relative path.
- Backend: FastAPI app (`backend/main.py`).
  - LLM initialization via OpenAI or OpenRouter; fake LLM under `TEST_MODE`.
  - LangGraph state machine with nodes: `research_agent`, `budget_agent`, `local_agent`, `itinerary_agent`.
  - Tools are simple deterministic `@tool` functions (placeholders in MVP).
- Observability: Optional Arize/OpenInference instrumentation if env keys are present.

## 10. Data & privacy
- No PII beyond free-text inputs; no persistence in MVP.
- vNext save/share introduces storage (SQLite/Airtable) with minimal metadata.

## 11. Risks & mitigations
- R1: Hallucinations due to placeholder tools → Replace with real APIs; cap prompt inputs; include citations in vNext.
- R2: Rate limits or API outages → Add caching and graceful fallbacks.
- R3: Latency spikes → Stream or chunk generation; reduce tokens; background prefetch of common data.

## 12. Rollout plan
1) Ship MVP (this repo) behind a single environment.
2) Instrument basic metrics; collect qualitative feedback.
3) Implement editable itinerary + scoped re-gen.
4) Integrate live data sources; add save/share/export.
5) Prepare multi-env deploy (staging/prod), add uptime checks.

## 13. Open questions
- Should we add streaming responses for perceived speed?
- Which POI/price providers are preferred (Google Places vs. open datasets)?
- What level of offline export (ICS, GPX) is valuable to users?


