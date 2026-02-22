import os
import json
import logging
from typing import Any, Dict, Optional, Annotated, TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_anthropic import ChatAnthropic

from utils.mcp_client import build_mcp_client, get_tools_for_server

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s :: AGENT_B :: %(levelname)s :: %(message)s",
)
logger = logging.getLogger("agent_b")

SYSTEM_PROMPT = """You are Agent B (PortfolioDBAgent).

Goal:
- Insert a stock quote document into MongoDB.

Rules:
- ALWAYS use the available MCP mongo tool to insert.
- The quote may appear in the user message as JSON OR in shared state under shared['quote'].
- Return a short final answer with inserted_id.
"""


class InvokeRequest(BaseModel):
    message: str = Field(..., description="User/A2A message")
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
    Prefer create_react_agent if available.
    Otherwise fallback to ToolNode loop that APPENDS messages (required for Anthropic tool_use/tool_result pairing).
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
            logger.info("Agent B: calling LLM")
            resp = await model.ainvoke(state["messages"])
            return {"messages": [resp]}

        def should_continue(state: AgentState):
            last = state["messages"][-1]
            tool_calls = getattr(last, "tool_calls", None)
            return "tools" if tool_calls else "finalize"

        async def finalize(state: AgentState):
            # Try to capture last tool structured content and store it.
            for msg in reversed(state["messages"]):
                structured = getattr(msg, "structured_content", None) or getattr(msg, "structuredContent", None)
                if structured:
                    state["shared"]["insert_result"] = structured
                    logger.info("Agent B: stored insert_result in shared (structured_content)")
                    break
                content = getattr(msg, "content", None)
                if isinstance(content, str):
                    parsed = _extract_json_from_text(content)
                    if parsed:
                        state["shared"]["insert_result"] = parsed
                        logger.info("Agent B: stored insert_result in shared (content JSON)")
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


async def create_app() -> FastAPI:
    app = FastAPI(title="Agent B (PortfolioDBAgent)", version="0.1.0")

    llm = ChatAnthropic(
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
        temperature=float(os.getenv("ANTHROPIC_TEMPERATURE", "0")),
        max_tokens=int(os.getenv("ANTHROPIC_MAX_TOKENS", "2048")),
        timeout=float(os.getenv("ANTHROPIC_TIMEOUT", "60")),
        max_retries=int(os.getenv("ANTHROPIC_MAX_RETRIES", "2")),
    )

    mcp_mongo_url = os.getenv("MCP_MONGO_URL", "http://localhost:8012/mcp/")
    mcp_client = await build_mcp_client(mcp_mongo_url)
    mongo_tools = await get_tools_for_server(mcp_client, "mongo")

    graph = await _build_react_graph(llm, mongo_tools)

    @app.post("/invoke", response_model=InvokeResponse)
    async def invoke(req: InvokeRequest):
        logger.info("Invoke received")

        # Prefer explicit JSON in message; else fall back to shared['quote'].
        quote = _extract_json_from_text(req.message) or (req.shared or {}).get("quote")

        if quote is None:
            msg = "No quote JSON provided. Provide a JSON object or put it in shared['quote']."
            logger.warning(msg)
            return InvokeResponse(response=msg, shared=req.shared or {})

        message = f"Insert this quote into MongoDB using the mongo tool: {json.dumps(quote)}"

        state: AgentState = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=message),
            ],
            "shared": req.shared or {},
        }

        logger.info("Agent B: running ReAct graph")
        result = await graph.ainvoke(state)

        # Determine final response text.
        final_text = "Inserted."
        messages = result.get("messages") or []
        for m in reversed(messages):
            content = getattr(m, "content", None)
            if content:
                final_text = content
                break

        shared = result.get("shared", req.shared or {})
        insert_res = shared.get("insert_result")
        if insert_res:
            final_text = f"Insert result: {insert_res}"

        logger.info("Agent B: response ready")
        return InvokeResponse(response=final_text, shared=shared)

    @app.get("/health")
    async def health():
        return {"status": "ok", "service": "agent-b"}

    return app


def main():
    import uvicorn
    import asyncio

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("AGENT_B_PORT", "8002"))

    app = asyncio.run(create_app())

    logger.info(f"Starting Agent B on {host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level=LOG_LEVEL.lower())


if __name__ == "__main__":
    main()