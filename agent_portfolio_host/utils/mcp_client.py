import logging
import os
from typing import Any, Awaitable, Callable, List

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.interceptors import MCPToolCallRequest

logger = logging.getLogger("agent_b.mcp")


class LoggingToolInterceptor:
    """Logs each MCP tool call request/response."""

    async def __call__(
        self,
        request: MCPToolCallRequest,
        handler: Callable[[MCPToolCallRequest], Awaitable[Any]],
    ) -> Any:
        try:
            logger.info(
                "MCP TOOL CALL -> server=%s tool=%s args=%s",
                getattr(request, "server_name", None),
                getattr(request, "name", None),
                getattr(request, "arguments", None),
            )
        except Exception:
            logger.info("MCP TOOL CALL -> (unable to introspect request)")

        result = await handler(request)

        structured = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
        content = getattr(result, "content", None)

        logger.info(
            "MCP TOOL RESULT <- tool=%s structured=%s content=%s",
            getattr(request, "name", None),
            structured,
            content,
        )
        return result


async def build_mcp_client(mcp_mongo_url: str) -> MultiServerMCPClient:
    transport = os.getenv("MCP_TRANSPORT", "http")
    connections = {
        "mongo": {
            # Python docs frequently use "http" for Streamable HTTP. Some setups use "streamable_http".
            "transport": transport,
            "url": mcp_mongo_url,
        }
    }

    client = MultiServerMCPClient(
        connections,
        tool_interceptors=[LoggingToolInterceptor()],
        tool_name_prefix=True,
    )

    tools = await client.get_tools()
    logger.info("MCP tools discovered (%s): %s", len(tools), [t.name for t in tools])
    return client


async def get_tools_for_server(client: MultiServerMCPClient, server_name: str) -> List[Any]:
    tools = await client.get_tools(server_name=server_name)
    logger.info("Tools from server '%s': %s", server_name, [t.name for t in tools])
    return tools
