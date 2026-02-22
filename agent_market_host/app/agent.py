import os
import json
import logging
from typing import Any, Dict, Literal, Optional, Annotated, TypedDict

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage

from utils.mcp_client import build_mcp_client, get_tools_for_server
from langchain_anthropic import ChatAnthropic

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s :: AGENT_A :: %(levelname)s :: %(message)s",
)
logger = logging.getLogger("agent_a")

SYSTEM_PROMPT = """You are Agent A (MarketDataAgent).

Goal:
- Use the available MCP stock tool(s) to fetch a latest quote for a stock symbol.

Rules:
- ALWAYS use the stock tool when a symbol is provided.
- After calling the tool, return a short final answer that includes the quote fields.
"""


Mode = Literal["fetch", "fetch_and_store"]


class InvokeRequest(BaseModel):
    message: str = Field(..., description="User/orchestrator message")
    mode: Mode = Field("fetch", description="fetch or fetch_and_store")
    shared: Dict[str, Any] = Field(default_factory=dict)


class InvokeResponse(BaseModel):
    response: str
    shared: Dict[str, Any]


def _extract_json_from_text(text: str) -> Optional[dict]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    snippet = text[start : end + 1]
    try:
        return json.loads(snippet)
    except Exception:
        return None


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    shared: dict


async def _build_react_graph(llm: Any, tools: list[Any]):
    """
    Use langgraph.prebuilt.create_react_agent if available.
    Otherwise fallback to a ToolNode loop that APPENDS messages correctly.
    """
    try:
        from langgraph.prebuilt import create_react_agent

        logger.info("Using langgraph.prebuilt.create_react_agent")
        agent = create_react_agent(llm, tools, state_modifier=SYSTEM_PROMPT)
        return agent
    except Exception:
        logger.warning("create_react_agent not available; using ToolNode fallback (add_messages)")

        model = llm.bind_tools(tools)
        tool_node = ToolNode(tools)

        async def call_model(state: AgentState):
            logger.info("Agent A: calling LLM")
            resp = await model.ainvoke(state["messages"])
            return {"messages": [resp]}

        def should_continue(state: AgentState):
            last = state["messages"][-1]
            tool_calls = getattr(last, "tool_calls", None)
            return "tools" if tool_calls else "finalize"

        async def finalize(state: AgentState):
            # capture last tool structured payload
            for msg in reversed(state["messages"]):
                structured = getattr(msg, "structured_content", None) or getattr(msg, "structuredContent", None)
                if structured:
                    state["shared"]["quote"] = structured
                    logger.info("Agent A: stored quote in shared (structured_content)")
                    break
                # fallback: sometimes tool payload is inside msg.content as JSON string
                content = getattr(msg, "content", None)
                if isinstance(content, str):
                    parsed = _extract_json_from_text(content)
                    if parsed:
                        state["shared"]["quote"] = parsed
                        logger.info("Agent A: stored quote in shared (content JSON)")
                        break
            return {}

        graph = StateGraph(AgentState)
        graph.add_node("assistant", call_model)
        graph.add_node("tools", tool_node)
        graph.add_node("finalize", finalize)
        graph.add_edge(START, "assistant")
        graph.add_conditional_edges("assistant", should_continue, {"tools": "tools", "finalize": "finalize"})
        graph.add_edge("tools", "assistant")
        graph.add_edge("finalize", END)
        return graph.compile()


async def _a2a_handoff_to_agent_b(agent_b_url: str, quote: dict, shared: dict) -> dict:
    """Direct Agent-to-Agent call (A2A)."""
    msg = "A2A HANDOFF from Agent A. Insert the quote into MongoDB and return inserted_id."
    logger.info("A2A: Agent A -> Agent B handoff")

    payload = {
        "message": msg,
        "shared": {**(shared or {}), "quote": quote},
    }

    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(f"{agent_b_url.rstrip('/')}/invoke", json=payload)
        r.raise_for_status()
        return r.json()


async def create_app() -> FastAPI:
    app = FastAPI(title="Agent A (MarketDataAgent)", version="0.1.0")

    llm = ChatAnthropic(
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
        temperature=float(os.getenv("ANTHROPIC_TEMPERATURE", "0")),
        max_tokens=int(os.getenv("ANTHROPIC_MAX_TOKENS", "2048")),
        timeout=float(os.getenv("ANTHROPIC_TIMEOUT", "60")),
        max_retries=int(os.getenv("ANTHROPIC_MAX_RETRIES", "2")),
    )

    mcp_stock_url = os.getenv("MCP_STOCK_URL", "http://localhost:8011/mcp/")
    mcp_mongo_url = os.getenv("MCP_MONGO_URL", "http://localhost:8012/mcp/")
    agent_b_url = os.getenv("AGENT_B_URL", "http://localhost:8002")

    # MultiServerMCPClient required: connect to both servers for capability discovery.
    mcp_client = await build_mcp_client(mcp_stock_url, mcp_mongo_url)

    # Agent A ONLY uses stock tools (Mongo insert is handled via A2A to Agent B).
    stock_tools = await get_tools_for_server(mcp_client, "stock")

    graph = await _build_react_graph(llm, stock_tools)

    @app.post("/invoke", response_model=InvokeResponse)
    async def invoke(req: InvokeRequest):
        logger.info("Invoke received mode=%s", req.mode)

        # IMPORTANT: include SystemMessage ONCE at the start of the state.
        state: AgentState = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=req.message),
            ],
            "shared": req.shared or {},
        }

        logger.info("Agent A: running ReAct graph")
        result = await graph.ainvoke(state)

        shared = result.get("shared", req.shared or {})
        quote = shared.get("quote")

        # Best-effort final response from messages
        final_text = "Done."
        messages = result.get("messages") or []
        for m in reversed(messages):
            content = getattr(m, "content", None)
            if content:
                final_text = content
                break

        if req.mode == "fetch_and_store":
            if quote is None:
                final_text = "Could not fetch quote; nothing to store."
                return InvokeResponse(response=final_text, shared=shared)

            # A2A call to Agent B
            agent_b_result = await _a2a_handoff_to_agent_b(agent_b_url, quote, shared)

            # merge shared state
            shared = agent_b_result.get("shared", shared)
            final_text = f"Quote: {quote}\n\nAgent B result: {agent_b_result.get('response')}"

        return InvokeResponse(response=final_text, shared=shared)

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "agent-a"}

    return app


def main():
    import uvicorn
    import asyncio

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("AGENT_A_PORT", "8001"))

    # async init once
    app = asyncio.run(create_app())

    logger.info(f"Starting Agent A on {host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level=LOG_LEVEL.lower())


if __name__ == "__main__":
    main()