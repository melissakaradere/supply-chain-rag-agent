# Supply Chain RAG Agent

An agentic RAG assistant that answers questions about internal supply chain, procurement and SAP documents.

- **LangGraph** drives the agent: it routes the question, retrieves, grades the results, rewrites the query when retrieval misses and checks the final answer for hallucinations.
- **Chroma** stores the document chunks. Embeddings run locally with fastembed, so the only API key you need is for the LLM.
- **Streamlit** provides a small chat UI that shows each answer with its sources and the steps the agent took.
- **MCP** exposes the agent as a server that Claude Desktop, Cursor, VS Code or any other MCP client can call. A second demo shows the client side: a separate LangGraph agent loads these tools over MCP.

The documents in `data/docs/` are fictional examples. Put your own PDF, Markdown or text files in the same folder.

## Architecture

```mermaid
graph TD
    START([start]) --> route
    route -.->|small talk| direct_answer --> END([end])
    route -.->|company question| retrieve
    retrieve --> grade
    grade -.->|relevant chunks| generate
    grade -.->|none, retries left| rewrite --> retrieve
    grade -.->|none, out of retries| no_answer --> END
    generate --> check
    check -.->|grounded| END
    check -.->|not grounded| generate
```

| Node | What it does |
|---|---|
| `route` | Decides whether the question needs company documents or is general chat (adaptive RAG) |
| `retrieve` | Gets the top-k chunks from Chroma by cosine similarity |
| `grade` | Has the LLM grade each chunk for relevance and drops the rest (corrective RAG) |
| `rewrite` | If nothing relevant came back, rewrites the query with SAP / supply chain terms and searches again |
| `generate` | Answers only from the retrieved context, with citations like `[1]` |
| `check` | Verifies the answer is supported by the context and regenerates once if it isn't (self-RAG) |

### MCP server (`supply-chain-rag`)

| Type | Name | Description |
|---|---|---|
| Tool | `ask_agent(question)` | Runs the full graph and returns the answer, sources, `grounded` flag and steps |
| Tool | `search_documents(query, k)` | Plain semantic search, no LLM call |
| Tool | `add_document(title, content)` | Adds or replaces a document in the knowledge base |
| Tool | `list_sources()` | Lists indexed sources |
| Resource | `docs://sources` | Source list |
| Prompt | `supply_chain_question(topic)` | Question template |

## Project structure

```
rag-agent/
├── data/docs/                 # documents to index (md, txt, pdf)
├── src/rag_agent/
│   ├── config.py              # settings from .env
│   ├── providers.py           # LLM and embedding factories
│   ├── vectorstore.py         # loading, chunking, Chroma upsert, search
│   ├── prompts.py             # node prompts
│   ├── graph.py               # LangGraph agent
│   ├── ingest.py              # CLI: index documents
│   ├── cli.py                 # CLI: chat in the terminal
│   ├── app.py                 # Streamlit chat UI
│   ├── mcp_server.py          # MCP server (stdio / streamable HTTP)
│   └── mcp_client_demo.py     # MCP client + ReAct agent
├── tests/test_agent.py        # runs without API keys (fake LLM + fake embeddings)
├── setup_and_test.bat         # Windows: create venv, install, run tests
├── run_chat.bat               # Windows: index documents and start the terminal chat
└── run_ui.bat                 # Windows: start the web UI
```

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env      # Windows: copy .env.example .env
```

Then set `ANTHROPIC_API_KEY` in `.env`. On Windows you can also just double-click `setup_and_test.bat`.

Embeddings default to fastembed with `paraphrase-multilingual-MiniLM-L12-v2`, which handles English and Turkish and needs no API key. The model (~200 MB) is downloaded on first run. OpenAI, Azure OpenAI, Ollama and Hugging Face are also supported; see `.env.example`.

To run fully local with [Ollama](https://ollama.com):
```bash
pip install -e ".[ollama]"
ollama pull llama3.1
# .env: LLM_PROVIDER=ollama, LLM_MODEL=llama3.1
```

## Usage

```bash
rag-ingest                                              # index data/docs into chroma_db/
rag-chat "How many quotations are needed above 50,000 TRY?"
rag-chat                                                # interactive mode
```

Each answer is followed by its sources and the path the agent took through the graph:
```
Sources: procurement_procedure.md
Steps:   route:vectorstore -> retrieve:5 -> grade:2/5 -> generate -> check:ok
```

### Web UI

```bash
streamlit run src/rag_agent/app.py --server.headless true   # Windows: double-click run_ui.bat
```

Opens at http://localhost:8501. The sidebar lists the indexed sources, re-indexes `data/docs` and lets you upload
your own PDF / Markdown / text files. Each answer shows its sources, and the full agent trace is one click away.

### Using it from Claude Desktop

Add the server to `claude_desktop_config.json` (Settings > Developer > Edit Config) and point `command` at the Python inside your venv. Because the package is installed with `pip install -e .`, no working directory is needed.

```json
{
  "mcpServers": {
    "supply-chain-rag": {
      "command": "C:\\path\\to\\rag-agent\\.venv\\Scripts\\python.exe",
      "args": ["-m", "rag_agent.mcp_server"]
    }
  }
}
```

Restart Claude Desktop and ask something like "What are the purchase approval limits?". Claude will call `ask_agent`.

To serve over HTTP instead:
```bash
python -m rag_agent.mcp_server --http          # http://127.0.0.1:8000/mcp
npx @modelcontextprotocol/inspector            # try the tools in the browser
```

### MCP client demo
```bash
python -m rag_agent.mcp_client_demo "What are the supplier evaluation criteria?"
```
`langchain-mcp-adapters` connects to the server and turns its MCP tools into LangChain tools for a `create_react_agent` agent. More servers (filesystem, email, SAP, ...) can be added to `SERVERS`.

## Tests
```bash
pytest -q
```
The tests cover every branch of the graph (normal answer, direct answer, rewrite then no answer, regeneration after a failed grounding check), re-indexing without duplicates and the MCP tool list. No API key is needed.

## Ideas for next steps
- Hybrid search (BM25 + vectors) for exact matches such as SAP transaction codes
- A cross-encoder reranker before the `grade` step
- Multi-turn memory with a LangGraph checkpointer and `thread_id`
- Evaluation with RAGAS or LangSmith (faithfulness, answer relevancy)
- SharePoint / Confluence loaders and calling the agent from Copilot Studio over MCP

## Tech stack
LangGraph, LangChain, ChromaDB, fastembed, Model Context Protocol (FastMCP, langchain-mcp-adapters), Anthropic Claude / OpenAI / Ollama, pytest

## License
[MIT](LICENSE) © 2026 Melissa Karadere
