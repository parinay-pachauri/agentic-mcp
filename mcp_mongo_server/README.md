# mcp_mongo_server

FastMCP 2.0 server exposing **one MCP Tool** generated from an OpenAPI spec.

- REST API endpoint: `POST /api/v1/stock`
- Swagger: `http://localhost:8012/docs`
- OpenAPI: `http://localhost:8012/openapi.json`
- MCP endpoint (Streamable HTTP): `http://localhost:8012/mcp`

## Create with uv
```bash
uv init
uv add fastapi uvicorn httpx python-dotenv "fastmcp>=2,<3" pydantic motor
```

## Run
```bash
uv run mongo-server
```
