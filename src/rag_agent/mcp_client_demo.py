"""MCP client side: connect to our own MCP server and hand its tools to a LangGraph ReAct agent.

This way the same RAG capability can be plugged into any agent over MCP.
Other MCP servers (filesystem, SAP, email, ...) can be added to SERVERS as well.

    python -m rag_agent.mcp_client_demo "What are the supplier evaluation criteria?"
"""
from __future__ import annotations

import asyncio
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent

from .config import PROJECT_ROOT
from .providers import get_llm

SERVERS = {
    "supply-chain-rag": {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", "rag_agent.mcp_server"],
        "cwd": str(PROJECT_ROOT / "src"),
    },
    # Example of adding another MCP server:
    # "filesystem": {"transport": "stdio", "command": "npx",
    #                "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:/Reports"]},
}


async def run(question: str) -> None:
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()
    print("MCP tools:", ", ".join(t.name for t in tools))

    agent = create_react_agent(
        get_llm(),
        tools,
        prompt="You are a supply chain assistant. For company-specific questions always use the `ask_agent` tool and cite the sources.",
    )
    result = await agent.ainvoke({"messages": [("user", question)]})
    for m in result["messages"]:
        kind = m.type.upper()
        if getattr(m, "tool_calls", None):
            print(f"[{kind}] tool call -> {[c['name'] for c in m.tool_calls]}")
        elif m.content:
            print(f"[{kind}] {m.content}")


if __name__ == "__main__":
    asyncio.run(run(" ".join(sys.argv[1:]) or "How do I raise an urgent purchase request?"))
