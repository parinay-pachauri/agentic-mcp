# orchestrator_service

A LangGraph Orchestrator that:
- Uses LLM routing to decide which agent(s) should run.
- Calls agents via HTTP.
- Demonstrates A2A by instructing Agent A to collaborate with Agent B when store is requested.

## Create with uv
```bash
uv init
uv add fastapi uvicorn httpx python-dotenv pydantic langgraph langchain-core langchain-openai msal requests urllib3 langchain_anthropic
```

## Run
```bash

uv run orchestrator
```

## Endpoint
- POST `http://localhost:8000/invoke`

