"""Exposes the RAG agent as an MCP (Model Context Protocol) server.

Any MCP client (Claude Desktop, Cursor, VS Code, ...) can use these tools.

Run:
    python -m rag_agent.mcp_server            # stdio (Claude Desktop)
    python -m rag_agent.mcp_server --http     # streamable HTTP at http://127.0.0.1:8000/mcp
"""
from __future__ import annotations

import logging
import sys

from langchain_core.documents import Document
from mcp.server.fastmcp import FastMCP

# With the stdio transport stdout belongs to the protocol, so logs go to stderr
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

mcp = FastMCP(
    "supply-chain-rag",
    instructions=(
        "RAG over internal supply chain / SAP procurement documents. "
        "Use `ask_agent` for a verified answer with sources, `search_documents` for raw chunks."
    ),
)


@mcp.tool()
def ask_agent(question: str) -> dict:
    """Ask the LangGraph RAG agent. It routes the question, searches the vector store, grades the chunks,
    rewrites the query if nothing relevant comes back and checks that the answer is grounded in the documents.
    Returns the answer, the source files and the steps it took."""
    from .graph import ask

    result = ask(question)
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "grounded": result.get("grounded"),
        "steps": result.get("steps", []),
    }


@mcp.tool()
def search_documents(query: str, k: int = 4) -> list[dict]:
    """Semantic search over the vector store. Returns the k most similar chunks with scores (no LLM call)."""
    from .vectorstore import search

    return [
        {"source": d.metadata.get("source"), "page": d.metadata.get("page"), "score": round(float(s), 3),
         "content": d.page_content}
        for d, s in search(query, k=k)
    ]


@mcp.tool()
def add_document(title: str, content: str) -> str:
    """Add a text document to the knowledge base (replaces it if the title already exists). The title is used as the source name."""
    from .vectorstore import index_documents

    n = index_documents([Document(page_content=content, metadata={"source": title})])
    return f"Added '{title}': {n} chunks indexed."


@mcp.tool()
def list_sources() -> dict[str, int]:
    """List the indexed source files and how many chunks each has."""
    from .vectorstore import list_sources as _ls

    return _ls()


@mcp.resource("docs://sources")
def sources_resource() -> str:
    """Readable list of indexed sources."""
    from .vectorstore import list_sources as _ls

    return "\n".join(f"- {s} ({n} chunks)" for s, n in _ls().items()) or "(empty)"


@mcp.prompt()
def supply_chain_question(topic: str) -> str:
    """Prompt template asking for a document-based answer on a topic."""
    return f"Use the `ask_agent` tool to explain the following topic based on the company documents and cite the sources: {topic}"


def main() -> None:
    if "--http" in sys.argv:
        mcp.run(transport="streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
