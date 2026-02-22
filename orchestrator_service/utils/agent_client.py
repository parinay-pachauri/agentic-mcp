import logging
from typing import Any, Dict

import httpx

logger = logging.getLogger("orchestrator.agent_client")


async def call_agent(agent_url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    logger.info("Calling agent: %s", agent_url)
    logger.debug("Agent payload: %s", payload)

    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{agent_url}/invoke", json=payload)
        r.raise_for_status()
        data = r.json()

    logger.info("Agent responded")
    logger.debug("Agent response: %s", data)
    return data
