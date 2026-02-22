# agent_market_host (Agent A)

Agent A is an **MCP Host**. It:
- Uses MCP Stock Server tool to fetch a quote.
- Demonstrates **A2A** by handing off to Agent B for Mongo insert.

## Create with uv
```bash
uv init
uv add fastapi uvicorn httpx python-dotenv pydantic langgraph langchain-core langchain-openai langchain-mcp-adapters msal requests urllib3 langchain_ollama langchain_anthropic
```

## Run
```bash

uv run agent-a
```

## Endpoint
- POST `http://localhost:8001/invoke`

