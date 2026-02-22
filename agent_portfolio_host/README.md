# agent_portfolio_host (Agent B)

Agent B is an **MCP Host**. It connects to MCP servers using `MultiServerMCPClient` and exposes an HTTP endpoint for orchestration and A2A.

## Create with uv
```bash
uv init
uv add fastapi uvicorn httpx python-dotenv pydantic langgraph langchain-core langchain-openai langchain-mcp-adapters msal requests urllib3 langchain_ollama langchain_anthropic
```

## Run
```bash
uv run agent-b
```

## Endpoint
- POST `http://localhost:8002/invoke`

