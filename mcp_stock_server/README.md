# mcp_stock_server

FastMCP 2.0 server exposing **one MCP Tool** generated from an OpenAPI spec.

- REST API endpoint: `GET /api/v1/quote/{symbol}`
- Swagger: `http://localhost:8011/docs`
- OpenAPI: `http://localhost:8011/openapi.json`
- MCP endpoint (Streamable HTTP): `http://localhost:8011/mcp`

## Create with uv
```bash
uv init
uv add fastapi uvicorn httpx python-dotenv "fastmcp>=2,<3" pydantic
```

## Run
```bash
uv run stock-server
```
