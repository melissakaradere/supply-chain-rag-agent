"""Agentic RAG graph (adaptive routing + corrective retrieval + self-check), built with LangGraph.

Flow:
    START -> route --"direct"--------------------------------------> direct_answer -> END
                   `-"vectorstore"-> retrieve -> grade --relevant--> generate -> check --grounded--> END
                                        ^            |                   ^          `-not grounded-> generate (max N)
                                        `- rewrite <-+-none, retries left
                                                     `-none, no retries -> no_answer -> END
"""
from __future__ import annotations

import logging
import operator
import re
from typing import Annotated, Literal, TypedDict

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from . import prompts
from .config import settings

log = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    question: str               # original user question
    search_query: str           # query sent to the vector store (may be rewritten)
    route: Literal["vectorstore", "direct"]
    documents: list[Document]   # chunks kept after grading
    answer: str
    sources: list[str]
    rewrites: int
    regenerations: int
    grounded: bool
    steps: Annotated[list[str], operator.add]  # trace of visited nodes


def _ask(llm: BaseChatModel, system: str, user: str) -> str:
    out = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    content = out.content
    if isinstance(content, list):  # some providers return a list of content blocks
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return content.strip()


def _yes(text: str) -> bool:
    """Lenient yes/no parsing so small local models work too."""
    words = re.sub(r"[^a-z]", " ", text.lower()).split()
    return bool(words) and words[0] in {"yes", "true"}


def _format_docs(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "?")
        page = f" p.{d.metadata['page']}" if "page" in d.metadata else ""
        parts.append(f"[{i}] (source: {src}{page})\n{d.page_content}")
    return "\n\n".join(parts)


def build_graph(llm: BaseChatModel | None = None, store: Chroma | None = None):
    if llm is None:
        from .providers import get_llm

        llm = get_llm()
    if store is None:
        from .vectorstore import get_store

        store = get_store()

    # ---------- nodes ----------
    def route(state: AgentState) -> AgentState:
        verdict = _ask(llm, prompts.ROUTER, state["question"]).lower()
        r = "direct" if "direct" in verdict else "vectorstore"
        return {"route": r, "search_query": state["question"], "rewrites": 0, "regenerations": 0, "steps": [f"route:{r}"]}

    def retrieve(state: AgentState) -> AgentState:
        hits = store.similarity_search_with_score(state["search_query"], k=settings.top_k)
        docs = []
        for d, dist in hits:
            d.metadata["score"] = round(1 - float(dist), 3)
            docs.append(d)
        return {"documents": docs, "steps": [f"retrieve:{len(docs)}"]}

    def grade(state: AgentState) -> AgentState:
        kept = []
        for d in state["documents"]:
            verdict = _ask(llm, prompts.GRADER, f"Question: {state['question']}\n\nDocument:\n{d.page_content}")
            if _yes(verdict):
                kept.append(d)
        return {"documents": kept, "steps": [f"grade:{len(kept)}/{len(state['documents'])}"]}

    def rewrite(state: AgentState) -> AgentState:
        q = _ask(llm, prompts.REWRITER, f"Original question: {state['question']}\nPrevious query: {state['search_query']}")
        q = q.splitlines()[0].strip().strip('"') or state["question"]
        return {"search_query": q, "rewrites": state.get("rewrites", 0) + 1, "steps": [f"rewrite:{q}"]}

    def generate(state: AgentState) -> AgentState:
        docs = state["documents"]
        retry = state.get("grounded") is False
        system = prompts.GENERATOR + (prompts.REGENERATE_HINT if retry else "")
        answer = _ask(llm, system, f"Context:\n{_format_docs(docs)}\n\nQuestion: {state['question']}")
        sources = sorted({d.metadata.get("source", "?") for d in docs})
        n = state.get("regenerations", 0) + (1 if retry else 0)
        return {"answer": answer, "sources": sources, "regenerations": n, "steps": ["generate"]}

    def check(state: AgentState) -> AgentState:
        verdict = _ask(llm, prompts.GROUNDING, f"Context:\n{_format_docs(state['documents'])}\n\nAnswer:\n{state['answer']}")
        ok = _yes(verdict)
        return {"grounded": ok, "steps": [f"check:{'ok' if ok else 'not_grounded'}"]}

    def direct_answer(state: AgentState) -> AgentState:
        return {"answer": _ask(llm, prompts.DIRECT, state["question"]), "sources": [], "steps": ["direct"]}

    def no_answer(state: AgentState) -> AgentState:
        return {"answer": prompts.NO_ANSWER, "sources": [], "steps": ["no_answer"]}

    # ---------- conditional edges ----------
    def after_route(state: AgentState) -> str:
        return "direct_answer" if state["route"] == "direct" else "retrieve"

    def after_grade(state: AgentState) -> str:
        if state["documents"]:
            return "generate"
        return "rewrite" if state.get("rewrites", 0) < settings.max_rewrites else "no_answer"

    def after_check(state: AgentState) -> str:
        if state["grounded"] or state.get("regenerations", 0) >= settings.max_regenerations:
            return END
        return "generate"

    g = StateGraph(AgentState)
    for name, fn in [("route", route), ("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite),
                     ("generate", generate), ("check", check), ("direct_answer", direct_answer),
                     ("no_answer", no_answer)]:
        g.add_node(name, fn)

    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route, ["retrieve", "direct_answer"])
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "no_answer"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "check")
    g.add_conditional_edges("check", after_check, ["generate", END])
    g.add_edge("direct_answer", END)
    g.add_edge("no_answer", END)
    return g.compile()


_graph = None


def ask(question: str) -> AgentState:
    """Run the agent with the default providers."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph.invoke({"question": question, "steps": []})
