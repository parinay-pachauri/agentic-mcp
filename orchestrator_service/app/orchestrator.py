import os
import json
import logging
from typing import Any, Dict, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

from langchain_ollama import ChatOllama
from utils.agent_client import call_agent
from langchain_anthropic import ChatAnthropic

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s :: ORCHESTRATOR :: %(levelname)s :: %(message)s",
)
logger = logging.getLogger("orchestrator")


Action = Literal["FETCH", "STORE"]


class RoutePlan(BaseModel):
    symbol: Optional[str] = Field(None, description="Ticker symbol, e.g., AAPL")
    actions: List[Action] = Field(default_factory=list)
    decision: str = Field("", description="Short decision summary")


class InvokeRequest(BaseModel):
    message: str
    shared: Dict[str, Any] = Field(default_factory=dict)


class InvokeResponse(BaseModel):
    response: str
    shared: Dict[str, Any]
    plan: Dict[str, Any]


class OrchestratorState(TypedDict):
    messages: List[BaseMessage]
    shared: Dict[str, Any]
    plan: Dict[str, Any]


ROUTER_PROMPT = """You are the Orchestrator.

Decide which agent(s) should run.

Rules:
- If the user asks to store/save/insert in DB -> actions=[FETCH, STORE]
- If user asks only for quote/price -> actions=[FETCH]
- If user provides a JSON quote and asks to insert -> actions=[STORE]
- Extract one stock symbol if present.

Return ONLY JSON: {"symbol": "AAPL", "actions": ["FETCH"], "decision": "..."}
Do not include chain-of-thought.
"""


def _agent_registry() -> Dict[str, str]:
    # Scalable: allow JSON registry
    reg_json = os.getenv("AGENT_REGISTRY_JSON")
    if reg_json:
        try:
            data = json.loads(reg_json)
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except Exception:
            logger.warning("Invalid AGENT_REGISTRY_JSON; falling back to AGENT_A_URL/AGENT_B_URL")

    return {
        "agent_a": os.getenv("AGENT_A_URL", "http://localhost:8001"),
        "agent_b": os.getenv("AGENT_B_URL", "http://localhost:8002"),
    }


async def _route_with_llm(llm: Any, user_text: str) -> RoutePlan:
    try:
        router = llm.with_structured_output(RoutePlan)
        plan = await router.ainvoke([SystemMessage(content=ROUTER_PROMPT), HumanMessage(content=user_text)])
        return plan
    except Exception:
        resp = await llm.ainvoke([SystemMessage(content=ROUTER_PROMPT), HumanMessage(content=user_text)])
        raw = resp.content if isinstance(resp, AIMessage) else getattr(resp, "content", "")
        try:
            return RoutePlan(**json.loads(raw))
        except Exception as e:
            logger.warning("Router parse failed; default FETCH. err=%s raw=%s", str(e), raw)
            return RoutePlan(symbol=None, actions=["FETCH"], decision="fallback")


async def build_graph(llm: Any):
    registry = _agent_registry()

    async def router_node(state: OrchestratorState):
        user_text = state["messages"][-1].content
        plan = await _route_with_llm(llm, user_text)
        logger.info("Plan: %s", plan.model_dump())
        return {"plan": plan.model_dump()}

    async def call_agent_a(state: OrchestratorState):
        plan = state["plan"]
        symbol = plan.get("symbol")
        actions = plan.get("actions", [])

        if not symbol and "FETCH" in actions:
            return {"messages": [AIMessage(content="Please provide a stock ticker symbol (e.g., AAPL).")]} 

        mode = "fetch_and_store" if ("FETCH" in actions and "STORE" in actions) else "fetch"
        msg = state["messages"][-1].content

        # Make the symbol explicit (keeps the prompt simple).
        if symbol and symbol.upper() not in msg.upper():
            msg = f"{msg}\n\nTicker: {symbol.upper()}"

        logger.info("Orchestrator -> Agent A mode=%s", mode)
        payload = {"message": msg, "mode": mode, "shared": state["shared"]}
        res = await call_agent(registry["agent_a"], payload)
        state["shared"] = res.get("shared", state["shared"])
        return {"messages": [AIMessage(content=res.get("response", ""))], "shared": state["shared"]}

    async def call_agent_b(state: OrchestratorState):
        logger.info("Orchestrator -> Agent B")
        payload = {"message": state["messages"][-1].content, "shared": state["shared"]}
        res = await call_agent(registry["agent_b"], payload)
        state["shared"] = res.get("shared", state["shared"])
        return {"messages": [AIMessage(content=res.get("response", ""))], "shared": state["shared"]}

    def next_after_router(state: OrchestratorState):
        actions = state.get("plan", {}).get("actions", [])
        if "FETCH" in actions:
            return "agent_a"
        if "STORE" in actions:
            return "agent_b"
        return "respond"

    async def respond(state: OrchestratorState):
        # Return last assistant message if present.
        last = state["messages"][-1]
        if isinstance(last, AIMessage):
            return {"messages": [last]}
        return {"messages": [AIMessage(content="No action performed.")]} 

    graph = StateGraph(OrchestratorState)
    graph.add_node("router", router_node)
    graph.add_node("agent_a", call_agent_a)
    graph.add_node("agent_b", call_agent_b)
    graph.add_node("respond", respond)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", next_after_router, {"agent_a": "agent_a", "agent_b": "agent_b", "respond": "respond"})
    graph.add_edge("agent_a", "respond")
    graph.add_edge("agent_b", "respond")
    graph.add_edge("respond", END)

    return graph.compile()


async def create_app() -> FastAPI:
    app = FastAPI(title="Orchestrator Service", version="0.1.0")

    llm = ChatAnthropic(
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
        temperature=float(os.getenv("ANTHROPIC_TEMPERATURE", "0")),
        max_tokens=int(os.getenv("ANTHROPIC_MAX_TOKENS", "2048")),
        timeout=float(os.getenv("ANTHROPIC_TIMEOUT", "60")),
        max_retries=int(os.getenv("ANTHROPIC_MAX_RETRIES", "2")),
    )
    if llm is None:
        raise RuntimeError("LLM not configured. Check .env for LLM_* values.")

    graph = await build_graph(llm)

    @app.post("/invoke", response_model=InvokeResponse)
    async def invoke(req: InvokeRequest):
        logger.info("Invoke received")

        state: OrchestratorState = {
            "messages": [HumanMessage(content=req.message)],
            "shared": req.shared,
            "plan": {},
        }

        result = await graph.ainvoke(state)

        messages = result.get("messages") or []
        final = ""
        for m in reversed(messages):
            content = getattr(m, "content", None)
            if content:
                final = content
                break

        return InvokeResponse(
            response=final or "Done.",
            shared=result.get("shared", req.shared),
            plan=result.get("plan", {}),
        )

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "orchestrator"}

    return app


def main():
    import uvicorn
    import asyncio

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("ORCHESTRATOR_PORT", "8000"))

    # 1) Do async initialization once (MCP client, tools, graph, etc.)
    app = asyncio.run(create_app())

    # 2) Start uvicorn outside any running event loop
    logger.info(f"Starting Orchestrator on {host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level=LOG_LEVEL.lower())


if __name__ == "__main__":
    main()
