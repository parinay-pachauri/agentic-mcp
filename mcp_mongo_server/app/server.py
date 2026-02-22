import os
import logging
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel, Field

from fastmcp import FastMCP
from fastmcp.server.openapi import RouteMap, MCPType

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s :: MONGO_SERVER :: %(levelname)s :: %(message)s",
)
logger = logging.getLogger("mongo_server")


class StockDocument(BaseModel):
    symbol: str = Field(..., description="Stock symbol")
    source: str = Field(..., description="Source name")
    as_of_utc: str = Field(..., description="Timestamp (UTC ISO8601)")
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    volume: int | None = None


class InsertResponse(BaseModel):
    inserted_id: str
    db: str
    collection: str


mongo_client: AsyncIOMotorClient | None = None
mcp_app = None  # assigned after MCP is created


def _mongo_settings():
    return {
        "uri": os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
        "db": os.getenv("MONGODB_DB", "stocks"),
        "collection": os.getenv("MONGODB_COLLECTION", "quotes"),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    global mongo_client

    settings = _mongo_settings()
    mongo_client = AsyncIOMotorClient(settings["uri"])
    logger.info(f"Connected to MongoDB: {settings['uri']}")

    # FastMCP Streamable HTTP server relies on lifespan initialization.
    if mcp_app is None:
        yield
    else:
        async with mcp_app.lifespan(app):
            yield

    if mongo_client is not None:
        mongo_client.close()
        mongo_client = None
        logger.info("Closed MongoDB connection")


api = FastAPI(
    title="Mongo Stock Writer API",
    version="0.1.0",
    description="REST facade (Swagger) + MCP tool generated from OpenAPI via FastMCP.from_openapi().",
    lifespan=lifespan,
)


@api.post(
    "/api/v1/stock",
    response_model=InsertResponse,
    tags=["mongo"],
    operation_id="insert_stock_record",
)
async def insert_stock(doc: StockDocument):
    """Insert a stock quote document into MongoDB."""
    global mongo_client
    if mongo_client is None:
        raise HTTPException(status_code=500, detail="MongoDB client not initialized")

    settings = _mongo_settings()
    db = mongo_client[settings["db"]]
    coll = db[settings["collection"]]

    payload = doc.model_dump()
    logger.info(f"REST: insert symbol={payload.get('symbol')}")
    logger.debug(f"REST: insert payload={payload}")

    result = await coll.insert_one(payload)
    inserted_id = str(result.inserted_id)

    logger.info(f"REST: inserted_id={inserted_id}")
    return InsertResponse(inserted_id=inserted_id, db=settings["db"], collection=settings["collection"])


@api.get("/health", tags=["internal"])
async def health():
    return {"status": "ok", "service": "mcp-mongo-server"}


# -----------------------------
# FastMCP server (Streamable HTTP)
# -----------------------------

_openapi_spec = api.openapi()

host = os.getenv("HOST", "0.0.0.0")
port = int(os.getenv("MONGO_SERVER_PORT", "8012"))
public_base_url = os.getenv("MONGO_SERVER_PUBLIC_BASE_URL", f"http://localhost:{port}")

_http_client = httpx.AsyncClient(base_url=public_base_url, timeout=30)

# Route mapping: ONLY expose /api/v1/stock as an MCP Tool.
route_maps = [
    RouteMap(methods=["POST"], pattern=r"^/api/v1/stock$", mcp_type=MCPType.TOOL),
    RouteMap(mcp_type=MCPType.EXCLUDE),
]

mcp = FastMCP.from_openapi(
    openapi_spec=_openapi_spec,
    client=_http_client,
    name="Mongo Stock Writer MCP",
    route_maps=route_maps,
    tags={"mongo", "openapi"},
)

mcp_app = mcp.http_app(path="/")
api.mount("/mcp", mcp_app)


def main():
    import uvicorn

    logger.info(f"Starting Mongo server on {host}:{port}")
    logger.info(f"Swagger UI: http://localhost:{port}/docs")
    logger.info(f"OpenAPI JSON: http://localhost:{port}/openapi.json")
    logger.info(f"MCP endpoint (Streamable HTTP): http://localhost:{port}/mcp/")

    uvicorn.run(api, host=host, port=port, log_level=LOG_LEVEL.lower())


if __name__ == "__main__":
    main()
