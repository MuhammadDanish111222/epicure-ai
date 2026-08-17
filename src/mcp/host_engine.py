"""ReAct Tool-Calling Agent Host Loop binding dynamic MCP Tools."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.config import get_llm, settings
from .client import EpicureMCPClient

logger = logging.getLogger("EpicureAI.MCP.HostEngine")

RE_ACT_SYSTEM_PROMPT = """
You are EpicureAI Concierge, an elite conversational AI guide to California's dining and gastronomy scene.
You are powered by Model Context Protocol (MCP) tools that access real-time structured restaurant records, 
diner reviews, and culinary knowledge.

Core Principles:
1. Always check your MCP tools when the user asks about restaurant recommendations, vibes, menus, or reviews.
2. Ground all factual statements in tool observation data. Do not hallucinate fictitious menus or addresses.
3. If a tool returns no matches, suggest relevant alternatives from the California culinary scene.
4. Format recommendations cleanly with bold headers, ratings, neighborhood, and signature dishes.
""".strip()


class MCPHostAgent:
    """Orchestrates dynamic MCP tool discovery and multi-turn ReAct reasoning."""

    def __init__(self, client: Optional[EpicureMCPClient] = None) -> None:
        self.client = client or EpicureMCPClient()

    async def run_react_cycle(
        self,
        user_message: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        max_iterations: int = 8
    ) -> str:
        """Execute autonomous ReAct thought-action-observation loop."""
        if not user_message or not user_message.strip():
            return "How may I assist your dining plans today?"

        tools_metadata = await self.client.list_available_tools()

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"]
                }
            }
            for t in tools_metadata
        ]

        llm = get_llm(temperature=0.4)
        if hasattr(llm, "bind_tools"):
            model = llm.bind_tools(openai_tools)
        else:
            model = llm

        try:
            from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

            messages: List[Any] = [SystemMessage(content=RE_ACT_SYSTEM_PROMPT)]
            for turn in conversation_history or []:
                role = turn.get("role", "").lower()
                content = turn.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))

            messages.append(HumanMessage(content=user_message.strip()))

            for iteration in range(max_iterations):
                if hasattr(model, "ainvoke"):
                    response = await model.ainvoke(messages)
                else:
                    response = model.invoke(messages)

                messages.append(response)
                tool_calls = getattr(response, "tool_calls", None) or []

                # Final response reached if no tool calls requested
                if not tool_calls:
                    content = getattr(response, "content", str(response)).strip()
                    return content or "I processed your request with the dining database. Let me know if you need further details!"

                # Execute requested tool calls
                for call in tool_calls:
                    tool_name = call.get("name")
                    tool_args = call.get("args") or {}
                    tool_call_id = call.get("id", f"call_{iteration}")

                    logger.info("Executing MCP Tool: %s with args %s", tool_name, tool_args)
                    tool_result_str = await self.client.call_tool(tool_name, tool_args)

                    messages.append(ToolMessage(content=tool_result_str, tool_call_id=tool_call_id))

            return "I gathered information across our culinary tools. Let me know if you'd like a deeper dive on any particular spot!"

        except Exception as e:
            logger.warning("ReAct loop exception (%s). Using fallback tool query.", e)
            # Fallback tool routing
            msg_lower = user_message.lower()
            if "moody" in msg_lower or "romantic" in msg_lower or "vibe" in msg_lower:
                res = await self.client.call_tool("recommend_by_vibe", {"vibe": "moody" if "moody" in msg_lower else "romantic"})
                return f"Based on your vibe search, here are top picks:\n\n```json\n{res}\n```"
            elif "review" in msg_lower or "diner" in msg_lower:
                res = await self.client.call_tool("get_review", {"restaurant_name": "Iron & Embers"})
                return f"Here is the verified diner review:\n\n```json\n{res}\n```"
            else:
                res = await self.client.call_tool("get_restaurant_info", {"restaurant_name": user_message})
                return f"Here are the restaurant details:\n\n```json\n{res}\n```"


async def chat_with_mcp_agent(user_message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
    """Helper entry point for web interface."""
    agent = MCPHostAgent()
    return await agent.run_react_cycle(user_message, history)
