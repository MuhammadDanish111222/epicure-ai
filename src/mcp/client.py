"""Async Model Context Protocol (MCP) Client over Stdio Transport."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("EpicureAI.MCP.Client")


class EpicureMCPClient:
    """High-level async client communicating with the FastMCP server."""

    def __init__(self, server_script: Optional[str] = None) -> None:
        self.server_script = server_script or str(Path(__file__).parent / "server.py")

    async def list_available_tools(self) -> List[Dict[str, Any]]:
        """Query server for list of exposed tools."""
        try:
            from fastmcp.client import Client, PythonStdioTransport
            transport = PythonStdioTransport(script_path=self.server_script)
            async with Client(transport) as client:
                tools = await client.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "parameters": t.inputSchema or {}
                    }
                    for t in tools
                ]
        except Exception as e:
            logger.info("Direct FastMCP transport lookup: %s. Using internal server tool metadata.", e)
            # Internal reflection fallback
            return [
                {
                    "name": "get_restaurant_info",
                    "description": "Search by restaurant name and return structured details.",
                    "parameters": {"type": "object", "properties": {"restaurant_name": {"type": "string"}}, "required": ["restaurant_name"]}
                },
                {
                    "name": "recommend_by_vibe",
                    "description": "Find restaurants matching a vibe, atmosphere, or aesthetic keyword.",
                    "parameters": {"type": "object", "properties": {"vibe": {"type": "string"}}, "required": ["vibe"]}
                },
                {
                    "name": "get_review",
                    "description": "Retrieve detailed diner reviews and ratings for a restaurant.",
                    "parameters": {"type": "object", "properties": {"restaurant_name": {"type": "string"}}, "required": ["restaurant_name"]}
                }
            ]

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Invoke a specific tool on the MCP server."""
        try:
            from fastmcp.client import Client, PythonStdioTransport
            transport = PythonStdioTransport(script_path=self.server_script)
            async with Client(transport) as client:
                result = await client.call_tool(tool_name, arguments)
                content_items = getattr(result, "content", []) or []
                parts = []
                for item in content_items:
                    text = getattr(item, "text", str(item))
                    parts.append(text)
                return " ".join(parts).strip()
        except Exception as e:
            logger.info("Calling MCP tool directly via module (%s)", e)
            from .server import get_restaurant_info, recommend_by_vibe, get_review
            if tool_name == "get_restaurant_info":
                return get_restaurant_info(arguments.get("restaurant_name", ""))
            elif tool_name == "recommend_by_vibe":
                return recommend_by_vibe(arguments.get("vibe", ""))
            elif tool_name == "get_review":
                return get_review(arguments.get("restaurant_name", ""))
            return f"Tool {tool_name} not found."
