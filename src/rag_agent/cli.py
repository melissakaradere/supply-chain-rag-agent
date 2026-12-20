"""Chat with the agent from the terminal.

    python -m rag_agent.cli
    python -m rag_agent.cli "How is the reorder point calculated?"
"""
from __future__ import annotations

import sys

from .graph import build_graph


def show(result: dict) -> None:
    print(f"\n{result.get('answer', '')}")
    if result.get("sources"):
        print(f"\nSources: {', '.join(result['sources'])}")
    print(f"Steps:   {' -> '.join(result.get('steps', []))}\n")


def main() -> None:
    graph = build_graph()
    if len(sys.argv) > 1:
        show(graph.invoke({"question": " ".join(sys.argv[1:]), "steps": []}))
        return
    print("Supply chain RAG agent - type 'q' to quit")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"q", "quit", "exit"}:
            break
        if q:
            show(graph.invoke({"question": q, "steps": []}))


if __name__ == "__main__":
    main()
