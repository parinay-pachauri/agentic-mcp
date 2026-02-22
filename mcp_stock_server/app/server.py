import os
import csv
import io
import logging
from datetime import datetime, timezone
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fastmcp import FastMCP
from fastmcp.server.openapi import RouteMap, MCPType

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s :: STOCK_SERVER :: %(levelname)s :: %(message)s",
)
logger = logging.getLogger("stock_server")


class QuoteResponse(BaseModel):
    symbol: str = Field(..., description="Input symbol")
    source: str = Field(..., description="Data source")
    as_of_utc: str = Field(..., description="Timestamp (UTC ISO8601)")
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    volume: int | None = None


def _normalize_symbol_for_stooq(symbol: str) -> str:
    s = symbol.strip().lower()
    # Stooq uses suffix like aapl.us for US stocks.
    if "." not in s:
        s = f"{s}.us"
    return s


async def _fetch_quote_from_stooq(symbol: str) -> dict:
    stooq_symbol = _normalize_symbol_for_stooq(symbol)
    url = "https://stooq.com/q/l/"
    params = {
        "s": stooq_symbol,
        "f": "sd2t2ohlcv",
        "h": "",
        "e": "csv",
    }

    logger.info(f"REST backend calling Stooq: symbol={stooq_symbol}")
    logger.debug(f"Stooq request: url={url} params={params}")

    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        text = r.text

    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        raise ValueError("Empty response")

    row = rows[0]
    if (row.get("Close") or "").strip() in {"", "N/A"}:
        raise ValueError(f"No quote for symbol '{symbol}'")

    def f(v: str | None) -> float | None:
        if v is None:
            return None
        v = v.strip()
        return float(v) if v and v != "N/A" else None

    def i(v: str | None) -> int | None:
        if v is None:
            return None
        v = v.strip()
        return int(float(v)) if v and v != "N/A" else None

    return {
        "symbol": symbol.upper(),
        "open": f(row.get("Open")),
        "high": f(row.get("High")),
        "low": f(row.get("Low")),
        "close": f(row.get("Close")),
        "volume": i(row.get("Volume")),
    }


async def _fetch_quote_from_alphavantage(symbol: str) -> dict:
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        raise ValueError("ALPHAVANTAGE_API_KEY not set")

    url = "https://www.alphavantage.co/query"
    params = {"function": "GLOBAL_QUOTE", "symbol": symbol.upper(), "apikey": api_key}

    logger.info(f"REST backend calling AlphaVantage: symbol={symbol.upper()}")
    logger.debug("AlphaVantage request: url=%s params=%s", url, {"function": "GLOBAL_QUOTE", "symbol": symbol.upper()})

    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        payload = r.json()

    quote = payload.get("Global Quote") or {}
    price = quote.get("05. price")
    if not price:
        raise ValueError(f"No quote for symbol '{symbol}'")

    def f(key: str) -> float | None:
        v = quote.get(key)
        return float(v) if v not in (None, "") else None

    def i(key: str) -> int | None:
        v = quote.get(key)
        return int(float(v)) if v not in (None, "") else None

    return {
        "symbol": symbol.upper(),
        "open": f("02. open"),
        "high": f("03. high"),
        "low": f("04. low"),
        "close": f("05. price"),
        "volume": i("06. volume"),
    }


async def fetch_quote(symbol: str) -> QuoteResponse:
    source = os.getenv("STOCK_SOURCE", "stooq").lower().strip()
    now = datetime.now(timezone.utc).isoformat()

    try:
        if source == "alphavantage":
            data = await _fetch_quote_from_alphavantage(symbol)
        else:
            source = "stooq"
            data = await _fetch_quote_from_stooq(symbol)

        return QuoteResponse(
            symbol=data["symbol"],
            source=source,
            as_of_utc=now,
            open=data.get("open"),
            high=data.get("high"),
            low=data.get("low"),
            close=data.get("close"),
            volume=data.get("volume"),
        )

    except httpx.HTTPError as e:
        logger.exception("HTTP error fetching quote")
        raise HTTPException(status_code=502, detail=f"Upstream error: {str(e)}")
    except Exception as e:
        logger.exception("Error fetching quote")
        raise HTTPException(status_code=400, detail=str(e))


# -----------------------------
# FastAPI app (Swagger/OpenAPI)
# -----------------------------

mcp_app = None  # assigned after MCP is created


@asynccontextmanager
async def lifespan(app: FastAPI):
    # FastMCP's Streamable HTTP server relies on lifespan initialization.
    if mcp_app is None:
        yield
        return
    async with mcp_app.lifespan(app):
        yield


api = FastAPI(
    title="Stock REST API",
    version="0.1.0",
    description="REST facade (Swagger) + MCP tool generated from OpenAPI via FastMCP.from_openapi().",
    lifespan=lifespan,
)


@api.get(
    "/api/v1/quote/{symbol}",
    response_model=QuoteResponse,
    tags=["stock"],
    operation_id="get_stock_quote",
)
async def get_quote(symbol: str):
    """Get a latest stock quote for a symbol."""
    logger.info(f"REST: GET /api/v1/quote/{symbol}")
    quote = await fetch_quote(symbol)
    logger.debug(f"REST: quote payload={quote.model_dump()}")
    return quote


@api.get("/health", tags=["internal"])
async def health():
    return {"status": "ok", "service": "mcp-stock-server"}


# -----------------------------
# FastMCP server (Streamable HTTP)
# -----------------------------

_openapi_spec = api.openapi()

host = os.getenv("HOST", "0.0.0.0")
port = int(os.getenv("STOCK_SERVER_PORT", "8011"))

# The MCP tool calls the REST endpoint. This base URL must be reachable by the server itself.
public_base_url = os.getenv("STOCK_SERVER_PUBLIC_BASE_URL", f"http://localhost:{port}")

_http_client = httpx.AsyncClient(base_url=public_base_url, timeout=30)

# Route mapping: ONLY expose /api/v1/quote/{symbol} as an MCP Tool.
route_maps = [
    RouteMap(methods=["GET"], pattern=r"^/api/v1/quote/.*", mcp_type=MCPType.TOOL),
    RouteMap(mcp_type=MCPType.EXCLUDE),
]

mcp = FastMCP.from_openapi(
    openapi_spec=_openapi_spec,
    client=_http_client,
    name="Stock Quote MCP",
    route_maps=route_maps,
    tags={"stock", "openapi"},
)

# Mount MCP at /mcp (HTTP transport compatible with streamable-http clients).
mcp_app = mcp.http_app(path="/")
api.mount("/mcp", mcp_app)


def main():
    import uvicorn

    logger.info(f"Starting Stock server on {host}:{port}")
    logger.info(f"Swagger UI: http://localhost:{port}/docs")
    logger.info(f"OpenAPI JSON: http://localhost:{port}/openapi.json")
    logger.info(f"MCP endpoint (Streamable HTTP): http://localhost:{port}/mcp/")

    uvicorn.run(api, host=host, port=port, log_level=LOG_LEVEL.lower())


if __name__ == "__main__":
    main()
