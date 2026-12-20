"""Tests that need no API key: a fake LLM and fake embeddings exercise every branch of the graph."""
from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from rag_agent import vectorstore
from rag_agent.config import settings
from rag_agent.graph import build_graph


class RuleLLM(BaseChatModel):
    """Fake chat model that answers deterministically based on the [TAG] in the system prompt."""

    relevant_word: str = "ME51N"
    grounded_answers: list[str] = []
    calls: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "rule"

    def _generate(self, messages, stop=None, run_manager=None, **kw: Any) -> ChatResult:
        system, user = messages[0].content, messages[-1].content
        tag = system.split("]")[0].strip("[")
        self.calls.append(tag)
        if tag == "ROUTER":
            out = "direct" if "hello" in user.lower() else "vectorstore"
        elif tag == "GRADER":
            out = "yes" if self.relevant_word in user.split("Document:")[1] else "no"
        elif tag == "REWRITER":
            out = "rewritten query"
        elif tag == "GENERATOR":
            out = "A PR is created with ME51N [1]."
        elif tag == "GROUNDING":
            out = self.grounded_answers.pop(0) if self.grounded_answers else "yes"
        else:
            out = "Hi! How can I help?"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=out))])


@pytest.fixture(autouse=True)
def wide_top_k():
    """Fake embeddings are not semantic, so retrieve every chunk to make sure the relevant one is included."""
    old = settings.top_k
    object.__setattr__(settings, "top_k", 100)
    yield
    object.__setattr__(settings, "top_k", old)


@pytest.fixture()
def store(tmp_path):
    s = vectorstore.get_store(embeddings=DeterministicFakeEmbedding(size=64), persist_dir=tmp_path / "db")
    vectorstore.index_directory(settings.docs_dir, store=s)
    return s


def test_ingest_is_idempotent(store):
    before = sum(vectorstore.list_sources(store).values())
    vectorstore.index_directory(settings.docs_dir, store=store)
    assert sum(vectorstore.list_sources(store).values()) == before
    assert set(vectorstore.list_sources(store)) == {
        "inventory_policy.md", "procurement_procedure.md", "supplier_management.md"}


def test_rag_happy_path(store):
    res = build_graph(llm=RuleLLM(), store=store).invoke({"question": "How do I create a purchase requisition?", "steps": []})
    assert res["route"] == "vectorstore"
    assert "procurement_procedure.md" in res["sources"]
    assert res["grounded"] is True
    assert res["steps"][-1] == "check:ok"


def test_direct_route(store):
    res = build_graph(llm=RuleLLM(), store=store).invoke({"question": "Hello!", "steps": []})
    assert res["steps"] == ["route:direct", "direct"]
    assert res["sources"] == []


def test_rewrite_then_no_answer(store):
    llm = RuleLLM(relevant_word="BU_KELIME_HIC_YOK")
    res = build_graph(llm=llm, store=store).invoke({"question": "What is on the cafeteria menu?", "steps": []})
    assert llm.calls.count("REWRITER") == settings.max_rewrites
    assert res["steps"][-1] == "no_answer"


def test_regenerates_when_ungrounded(store):
    llm = RuleLLM(grounded_answers=["no", "yes"])
    res = build_graph(llm=llm, store=store).invoke({"question": "How is a PR created?", "steps": []})
    assert llm.calls.count("GENERATOR") == 2
    assert res["steps"][-4:] == ["generate", "check:not_grounded", "generate", "check:ok"]
    assert res["grounded"] is True


def test_mcp_server_exposes_tools():
    from rag_agent.mcp_server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"ask_agent", "search_documents", "add_document", "list_sources"} <= names
