"""Streamlit chat UI for the agent.

    streamlit run src/rag_agent/app.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from rag_agent.config import settings
from rag_agent.graph import build_graph
from rag_agent.vectorstore import index_directory, index_documents, list_sources, load_file

st.set_page_config(page_title="Supply Chain RAG Agent", page_icon="📦", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_graph():
    return build_graph()


def sidebar() -> None:
    with st.sidebar:
        st.header("Knowledge base")
        sources = list_sources()
        if sources:
            for name, n in sources.items():
                st.markdown(f"- `{name}` · {n} chunks")
        else:
            st.info("The index is empty. Index the sample documents or upload your own.")

        if st.button("Index data/docs", use_container_width=True):
            with st.spinner("Indexing..."):
                n = index_directory()
            st.success(f"{n} chunks indexed")
            st.rerun()

        uploads = st.file_uploader("Add documents", type=["md", "txt", "pdf"], accept_multiple_files=True)
        if uploads and st.button("Index uploaded files", use_container_width=True):
            with st.spinner("Indexing..."), tempfile.TemporaryDirectory() as tmp:
                docs = []
                for f in uploads:
                    path = Path(tmp) / f.name
                    path.write_bytes(f.getvalue())
                    docs.extend(load_file(path))
                n = index_documents(docs)
            st.success(f"{n} chunks indexed")
            st.rerun()

        st.divider()
        st.caption(f"LLM: {settings.llm_provider} / {settings.llm_model}")
        st.caption(f"Embeddings: {settings.embedding_provider}")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def render_details(msg: dict) -> None:
    if msg.get("sources"):
        st.caption("Sources: " + ", ".join(f"`{s}`" for s in msg["sources"]))
    if msg.get("steps"):
        with st.expander("Agent steps"):
            st.code(" -> ".join(msg["steps"]), language=None)
            if msg.get("grounded") is not None:
                st.write("Grounded in sources:", "yes" if msg["grounded"] else "no")


def main() -> None:
    st.title("Supply Chain RAG Agent")
    st.caption("LangGraph · Chroma · MCP. Ask about procurement, inventory policy or supplier management.")
    sidebar()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_details(msg)

    examples = ["How many quotations are needed above 50,000 TRY?",
                "How is the reorder point calculated?",
                "What are the supplier evaluation criteria?"]
    clicked = None
    if not st.session_state.messages:
        cols = st.columns(len(examples))
        for col, q in zip(cols, examples):
            if col.button(q, use_container_width=True):
                clicked = q

    question = st.chat_input("Ask a question") or clicked
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = get_graph().invoke({"question": question, "steps": []})
        msg = {
            "role": "assistant",
            "content": result.get("answer", ""),
            "sources": result.get("sources", []),
            "steps": result.get("steps", []),
            "grounded": result.get("grounded"),
        }
        st.markdown(msg["content"])
        render_details(msg)
    st.session_state.messages.append(msg)


main()
