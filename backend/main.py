from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import time
from datetime import datetime
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

# Minimal observability via Arize/OpenInference (optional)
try:
    from arize.otel import register
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from openinference.instrumentation.litellm import LiteLLMInstrumentor
    from openinference.instrumentation import using_prompt_template
    _TRACING = True
except Exception:
    def using_prompt_template(**kwargs):  # type: ignore
        from contextlib import contextmanager
        @contextmanager
        def _noop():
            yield
        return _noop()
    _TRACING = False

# LangGraph + LangChain
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict, Annotated
import operator
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


class TripRequest(BaseModel):
    destination: str
    duration: str
    budget: Optional[str] = None
    interests: Optional[str] = None
    travel_style: Optional[str] = None


class TripResponse(BaseModel):
    result: str
    tool_calls: List[Dict[str, Any]] = []


# ----------------------
# News Agent: Models
# ----------------------
class NewsBriefRequest(BaseModel):
    topics: List[str]
    max_items: Optional[int] = 8
    blocked_sources: Optional[List[str]] = None
    tone: Optional[str] = "brief"


class NewsBriefResponse(BaseModel):
    result: str
    tool_calls: List[Dict[str, Any]] = []


class FeedbackRequest(BaseModel):
    item_id: str
    signal: str  # "like" | "dislike"


def _init_llm():
    # Simple, test-friendly LLM init
    class _Fake:
        def __init__(self):
            pass
        def bind_tools(self, tools):
            return self
        def invoke(self, messages):
            class _Msg:
                content = "Test itinerary"
                tool_calls: List[Dict[str, Any]] = []
            return _Msg()

    if os.getenv("TEST_MODE"):
        return _Fake()
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7, max_tokens=1500)
    elif os.getenv("OPENROUTER_API_KEY"):
        # Use OpenRouter via OpenAI-compatible client
        return ChatOpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
            temperature=0.7,
        )
    else:
        # Require a key unless running tests
        raise ValueError("Please set OPENAI_API_KEY or OPENROUTER_API_KEY in your .env")


llm = _init_llm()


# Minimal tools (deterministic for tutorials)
@tool
def essential_info(destination: str) -> str:
    """Return essential destination info like weather, sights, and etiquette."""
    return f"Key info for {destination}: mild weather, popular sights, local etiquette."


@tool
def budget_basics(destination: str, duration: str) -> str:
    """Return high-level budget categories for a given destination and duration."""
    return f"Budget for {destination} over {duration}: lodging, food, transit, attractions."


@tool
def local_flavor(destination: str, interests: Optional[str] = None) -> str:
    """Suggest authentic local experiences matching optional interests."""
    return f"Local experiences for {destination}: authentic food, culture, and {interests or 'top picks'}."


@tool
def day_plan(destination: str, day: int) -> str:
    """Return a simple day plan outline for a specific day number."""
    return f"Day {day} in {destination}: breakfast, highlight visit, lunch, afternoon walk, dinner."


# Additional simple tools per agent (to mirror original multi-tool behavior)
@tool
def weather_brief(destination: str) -> str:
    """Return a brief weather summary for planning purposes."""
    return f"Weather in {destination}: generally mild; check season for specifics."


@tool
def visa_brief(destination: str) -> str:
    """Return a brief visa guidance placeholder for tutorial purposes."""
    return f"Visa guidance for {destination}: check your nationality's embassy site."


@tool
def attraction_prices(destination: str, attractions: Optional[List[str]] = None) -> str:
    """Return rough placeholder prices for attractions."""
    items = attractions or ["Museum", "Historic Site", "Viewpoint"]
    priced = ", ".join(f"{a}: $10-$40" for a in items)
    return f"Attraction prices in {destination}: {priced}"


@tool
def local_customs(destination: str) -> str:
    """Return simple etiquette reminders for the destination."""
    return f"Customs in {destination}: be polite, modest dress in sacred places, learn greetings."


@tool
def hidden_gems(destination: str) -> str:
    """Return a few off-the-beaten-path ideas."""
    return f"Hidden gems in {destination}: small cafes, local markets, lesser-known viewpoints."


@tool
def travel_time(from_location: str, to_location: str, mode: str = "public") -> str:
    """Return an approximate travel time placeholder."""
    return f"Travel from {from_location} to {to_location} by {mode}: ~20-60 minutes."


@tool
def packing_list(destination: str, duration: str, activities: Optional[List[str]] = None) -> str:
    """Return a generic packing list summary."""
    acts = ", ".join(activities or ["walking", "sightseeing"]) 
    return f"Packing for {destination} ({duration}): comfortable shoes, layers, adapter; for {acts}."


# ----------------------
# News Agent: Tools (placeholders)
# ----------------------
@tool
def fetch_rss(topics: List[str]) -> str:
    """Fetch mock RSS items for given topics."""
    items = [f"{t} headline from example.com" for t in topics][:10]
    return " | ".join(items)


@tool
def summarize_article(url: str, tone: str = "brief") -> str:
    """Return a short placeholder summary for an article URL."""
    return f"Summary ({tone}) of {url}: key points with citation to original."


@tool
def rank_candidates(candidates: List[Dict[str, Any]], prefs: Dict[str, Any]) -> str:
    """Return an ordered list of ids by simple heuristic (placeholder)."""
    ids = [c.get("id", str(i)) for i, c in enumerate(candidates)]
    return ",".join(ids)


@tool
def store_signal(item_id: str, signal: str) -> str:
    """Record a like/dislike signal (no-op placeholder)."""
    return f"stored:{item_id}:{signal}"


class TripState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    trip_request: Dict[str, Any]
    research: Optional[str]
    budget: Optional[str]
    local: Optional[str]
    final: Optional[str]
    tool_calls: Annotated[List[Dict[str, Any]], operator.add]


# ----------------------
# News Agent: State
# ----------------------
class NewsState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    user_prefs: Dict[str, Any]
    candidates: Optional[List[Dict[str, Any]]]
    summaries: Optional[List[Dict[str, Any]]]
    ranked: Optional[List[Dict[str, Any]]]
    final: Optional[str]
    tool_calls: Annotated[List[Dict[str, Any]], operator.add]


def research_agent(state: TripState) -> TripState:
    req = state["trip_request"]
    destination = req["destination"]
    prompt_t = (
        "You are a research assistant.\n"
        "Gather essential information about {destination}.\n"
        "Use at most one tool if needed."
    )
    vars_ = {"destination": destination}
    with using_prompt_template(template=prompt_t, variables=vars_, version="v1"):
        agent = llm.bind_tools([essential_info, weather_brief, visa_brief])
        res = agent.invoke([SystemMessage(content=prompt_t.format(**vars_))])

    out = res.content
    calls: List[Dict[str, Any]] = []
    if getattr(res, "tool_calls", None):
        for c in res.tool_calls:
            calls.append({"agent": "research", "tool": c["name"], "args": c.get("args", {})})
        tool_node = ToolNode([essential_info, weather_brief, visa_brief])
        tr = tool_node.invoke({"messages": [res]})
        msgs = tr["messages"]
        out = msgs[-1].content if msgs else out

    return {"messages": [SystemMessage(content=out)], "research": out, "tool_calls": calls}


def budget_agent(state: TripState) -> TripState:
    req = state["trip_request"]
    destination, duration = req["destination"], req["duration"]
    prompt_t = (
        "You are a budget analyst.\n"
        "Summarize high-level costs for {destination} over {duration}."
    )
    vars_ = {"destination": destination, "duration": duration}
    with using_prompt_template(template=prompt_t, variables=vars_, version="v1"):
        agent = llm.bind_tools([budget_basics, attraction_prices])
        res = agent.invoke([SystemMessage(content=prompt_t.format(**vars_))])

    out = res.content
    calls: List[Dict[str, Any]] = []
    if getattr(res, "tool_calls", None):
        for c in res.tool_calls:
            calls.append({"agent": "budget", "tool": c["name"], "args": c.get("args", {})})
        tool_node = ToolNode([budget_basics, attraction_prices])
        tr = tool_node.invoke({"messages": [res]})
        msgs = tr["messages"]
        out = msgs[-1].content if msgs else out

    return {"messages": [SystemMessage(content=out)], "budget": out, "tool_calls": calls}


def local_agent(state: TripState) -> TripState:
    req = state["trip_request"]
    destination = req["destination"]
    interests = req.get("interests", "local culture")
    prompt_t = (
        "You are a local guide.\n"
        "Suggest authentic experiences in {destination} for interests: {interests}."
    )
    vars_ = {"destination": destination, "interests": interests}
    with using_prompt_template(template=prompt_t, variables=vars_, version="v1"):
        agent = llm.bind_tools([local_flavor, local_customs, hidden_gems])
        res = agent.invoke([SystemMessage(content=prompt_t.format(**vars_))])

    out = res.content
    calls: List[Dict[str, Any]] = []
    if getattr(res, "tool_calls", None):
        for c in res.tool_calls:
            calls.append({"agent": "local", "tool": c["name"], "args": c.get("args", {})})
        tool_node = ToolNode([local_flavor, local_customs, hidden_gems])
        tr = tool_node.invoke({"messages": [res]})
        msgs = tr["messages"]
        out = msgs[-1].content if msgs else out

    return {"messages": [SystemMessage(content=out)], "local": out, "tool_calls": calls}


def itinerary_agent(state: TripState) -> TripState:
    req = state["trip_request"]
    destination = req["destination"]
    duration = req["duration"]
    travel_style = req.get("travel_style", "standard")
    prompt_t = (
        "Create a {duration} itinerary for {destination} ({travel_style}).\n\n"
        "Inputs:\nResearch: {research}\nBudget: {budget}\nLocal: {local}\n"
    )
    vars_ = {
        "duration": duration,
        "destination": destination,
        "travel_style": travel_style,
        "research": (state.get("research") or "")[:400],
        "budget": (state.get("budget") or "")[:400],
        "local": (state.get("local") or "")[:400],
    }
    with using_prompt_template(template=prompt_t, variables=vars_, version="v1"):
        res = llm.invoke([SystemMessage(content=prompt_t.format(**vars_))])
    return {"messages": [SystemMessage(content=res.content)], "final": res.content}


def build_graph():
    g = StateGraph(TripState)
    g.add_node("research", research_agent)
    g.add_node("budget", budget_agent)
    g.add_node("local", local_agent)
    g.add_node("itinerary", itinerary_agent)

    g.add_edge(START, "research")
    g.add_edge("research", "budget")
    g.add_edge("budget", "local")
    g.add_edge("local", "itinerary")
    g.add_edge("itinerary", END)

    return g.compile(checkpointer=MemorySaver())


# ----------------------
# News Agent: Nodes & Graph
# ----------------------
def ingest_agent(state: NewsState) -> NewsState:
    prefs = state["user_prefs"]
    topics = prefs.get("topics", [])
    prompt_t = (
        "You are a news ingestion assistant.\n"
        "Collect candidate headlines for topics: {topics}. Use at most one tool."
    )
    vars_ = {"topics": ", ".join(topics)}
    with using_prompt_template(template=prompt_t, variables=vars_, version="v1"):
        agent = llm.bind_tools([fetch_rss])
        res = agent.invoke([SystemMessage(content=prompt_t.format(**vars_))])
    calls: List[Dict[str, Any]] = []
    if getattr(res, "tool_calls", None):
        for c in res.tool_calls:
            calls.append({"agent": "ingest", "tool": c["name"], "args": c.get("args", {})})
        tool_node = ToolNode([fetch_rss])
        tr = tool_node.invoke({"messages": [res]})
        content = tr["messages"][-1].content if tr.get("messages") else ""
    else:
        content = res.content
    candidates = [
        {"id": f"i{i}", "url": f"https://example.com/{i}", "title": t.strip()}
        for i, t in enumerate((content or "").split("|")[: prefs.get("max_items", 8)])
        if t.strip()
    ]
    return {"messages": [SystemMessage(content=content)], "candidates": candidates, "tool_calls": calls}


def summarize_agent(state: NewsState) -> NewsState:
    prefs = state["user_prefs"]
    tone = prefs.get("tone", "brief")
    candidates = state.get("candidates") or []
    summaries: List[Dict[str, Any]] = []
    calls: List[Dict[str, Any]] = []
    if not candidates:
        return {"messages": [SystemMessage(content="No candidates")], "summaries": [], "tool_calls": []}
    agent = llm.bind_tools([summarize_article])
    for c in candidates[: prefs.get("max_items", 8)]:
        msg = SystemMessage(content=f"Summarize {c['url']} in tone {tone}")
        res = agent.invoke([msg])
        text = res.content
        if getattr(res, "tool_calls", None):
            for tc in res.tool_calls:
                calls.append({"agent": "summarize", "tool": tc["name"], "args": tc.get("args", {})})
            tr = ToolNode([summarize_article]).invoke({"messages": [res]})
            text = tr["messages"][-1].content if tr.get("messages") else text
        summaries.append({"id": c["id"], "url": c["url"], "summary": text, "title": c.get("title", "")})
    return {"messages": [SystemMessage(content=f"summarized:{len(summaries)}")], "summaries": summaries, "tool_calls": calls}


def rank_agent(state: NewsState) -> NewsState:
    prefs = state["user_prefs"]
    summaries = state.get("summaries") or []
    ranked = summaries[: prefs.get("max_items", 8)]
    text = "\n".join(f"- {s.get('title','')}" for s in ranked)
    return {"messages": [SystemMessage(content=text)], "ranked": ranked, "tool_calls": []}


def assemble_brief_agent(state: NewsState) -> NewsState:
    ranked = state.get("ranked") or []
    lines = [
        f"- {item.get('title','Item')}\n  {item.get('summary','')}\n  Source: {item.get('url')}"
        for item in ranked
    ]
    content = "\n\n".join(lines) if lines else "No items"
    return {"messages": [SystemMessage(content=content)], "final": content}


def build_news_graph():
    g = StateGraph(NewsState)
    g.add_node("ingest", ingest_agent)
    g.add_node("summarize", summarize_agent)
    g.add_node("rank", rank_agent)
    g.add_node("assemble", assemble_brief_agent)
    g.add_edge(START, "ingest")
    g.add_edge("ingest", "summarize")
    g.add_edge("summarize", "rank")
    g.add_edge("rank", "assemble")
    g.add_edge("assemble", END)
    return g.compile(checkpointer=MemorySaver())
app = FastAPI(title="AI Trip Planner")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_frontend():
    here = os.path.dirname(__file__)
    path = os.path.join(here, "..", "frontend", "index.html")
    if os.path.exists(path):
        return FileResponse(path)
    return {"message": "frontend/index.html not found"}


@app.get("/health")
def health():
    return {"status": "healthy", "service": "ai-trip-planner"}


@app.post("/plan-trip", response_model=TripResponse)
def plan_trip(req: TripRequest):
    if _TRACING:
        try:
            space_id = os.getenv("ARIZE_SPACE_ID")
            api_key = os.getenv("ARIZE_API_KEY")
            if space_id and api_key:
                tp = register(space_id=space_id, api_key=api_key, project_name="ai-trip-planner")
                LangChainInstrumentor().instrument(tracer_provider=tp, include_chains=True, include_agents=True, include_tools=True)
                LiteLLMInstrumentor().instrument(tracer_provider=tp, skip_dep_check=True)
        except Exception:
            pass

    graph = build_graph()
    state = {
        "messages": [],
        "trip_request": req.model_dump(),
        "research": None,
        "budget": None,
        "local": None,
        "final": None,
        "tool_calls": [],
    }
    cfg = {"configurable": {"thread_id": f"tut_{req.destination}_{datetime.now().strftime('%H%M%S')}"}}
    out = graph.invoke(state, cfg)
    return TripResponse(result=out.get("final", ""), tool_calls=out.get("tool_calls", []))


@app.post("/plan-brief", response_model=NewsBriefResponse)
def plan_brief(req: NewsBriefRequest):
    prefs = {
        "topics": req.topics,
        "max_items": req.max_items or 8,
        "blocked_sources": req.blocked_sources or [],
        "tone": req.tone or "brief",
    }
    graph = build_news_graph()
    state = {
        "messages": [],
        "user_prefs": prefs,
        "candidates": None,
        "summaries": None,
        "ranked": None,
        "final": None,
        "tool_calls": [],
    }
    cfg = {"configurable": {"thread_id": f"news_{datetime.now().strftime('%H%M%S')}"}}
    out = graph.invoke(state, cfg)
    return NewsBriefResponse(result=out.get("final", ""), tool_calls=out.get("tool_calls", []))


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    try:
        res = store_signal(item_id=req.item_id, signal=req.signal)
        return {"status": "ok", "stored": res}
    except Exception:
        raise HTTPException(status_code=400, detail="invalid feedback")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
