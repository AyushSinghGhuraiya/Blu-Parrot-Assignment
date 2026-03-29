# Smart Query Assistant

A multi-source RAG (Retrieval-Augmented Generation) pipeline that answers questions about the CampusX LangChain and LangGraph course playlist. It retrieves from a YouTube transcript vector database and Wikipedia in parallel, uses an LLM to decide the best source, maintains per-user conversation memory, and serves everything through a FastAPI backend and Streamlit chat UI.

---

## Architecture

```
User Query (user_id, thread_id, query)
        │
        ▼
 [thread_check]        — detects new vs existing conversation thread
        │
        ▼
   [memory]            — retrieves relevant past exchanges from FAISS memory store
        │
        ├──────────────────────────────────────┐
        ▼                                      ▼
[youtube_retriever]                    [wiki_retriever]       ← runs in PARALLEL
 ChromaDB · LaBSE                       Wikipedia via MCP
 1156 chunks · 26 videos                (Model Context Protocol)
        │                                      │
        └──────────────┬───────────────────────┘
                       ▼
                   [merge]             — deduplicates and combines results
                       │
                       ▼
                  [decision]           — LLM evaluates both sources, returns strict JSON
                       │
          ┌────────────┼────────────┬────────────┐
          ▼            ▼            ▼            ▼
    [yt_answer]  [wiki_answer]  [hybrid]    [fallback]   ← conditional routing
          │            │            │            │
          └────────────┴────────────┴────────────┘
                       │
                       ▼
                    [save]            — persists Q&A pair to FAISS memory store
                       │
                       ▼
                      END
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph (StateGraph) |
| LLM | Groq — `llama-3.3-70b-versatile` |
| YouTube embeddings | `sentence-transformers/LaBSE` (cross-lingual) |
| Memory embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| YouTube vector store | ChromaDB (persistent, 1156 chunks) |
| Memory store | FAISS (in-memory, per-session) |
| Wikipedia tool | MCP (Model Context Protocol) via `langchain-mcp-adapters` |
| Translation | `deep-translator` (GoogleTranslator, free) |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Session storage | SQLite (`db/chat_history.db`) |
| Transcript fetch | `yt-dlp` + `youtube-transcript-api` |

---

## Project Structure

```
Smart Query Assistant/
│
├── pipeline.py               ← Core LangGraph pipeline + Wikipedia MCP server (dual-mode)
├── api.py                    ← FastAPI server — exposes POST /query
│
├── scripts/
│   ├── 01_fetch_transcripts.py   ← Download YouTube transcripts per playlist
│   └── 02_build_rag.py           ← Translate → Chunk → Embed → ChromaDB
│
├── data/
│   ├── langchain/            ← Raw Hindi transcripts (LangChain playlist, 13 videos)
│   ├── langchain_en/         ← English translated (ready for embedding)
│   ├── langgraph/            ← Raw Hindi transcripts (LangGraph playlist, 13 videos)
│   └── langgraph_en/         ← English translated (ready for embedding)
│
├── vdb/
│   ├── chroma/               ← Persistent ChromaDB (1156 chunks, LaBSE embeddings)
│   └── models/               ← HuggingFace model cache
│
├── db/
│   └── chat_history.db       ← SQLite — sessions and messages for the UI
│
└── frontend/
    ├── app.py                ← Streamlit chat UI
    ├── api_client.py         ← HTTP client to FastAPI
    └── db.py                 ← SQLite read/write helpers
```

---

## How It Works

### 1. Data Pipeline

Before the assistant can answer questions, transcripts need to be fetched, translated, and embedded. This is a one-time setup.

**Step 1 — Fetch transcripts**

`scripts/01_fetch_transcripts.py` uses `yt-dlp` to get all video metadata from a playlist, then `youtube-transcript-api` to download each transcript. Each video is saved as an individual JSON file:

```json
{
  "video_id": "D5KhiCDM9XQ",
  "title": "LangGraph Core Concepts",
  "url": "https://www.youtube.com/watch?v=D5KhiCDM9XQ",
  "duration_min": 52,
  "channel": "CampusX",
  "transcript_lang": "hi",
  "transcript": "..."
}
```

The script is resume-safe — already-downloaded videos are skipped. If YouTube rate-limits the IP, failed videos are saved to `_pending.json` so you can retry later without re-fetching successful ones.

**Step 2 — Build RAG (translate + chunk + embed)**

`scripts/02_build_rag.py` runs in two phases:

- **Phase A — Translation**: The CampusX transcripts are in Hindi. `GoogleTranslator` translates each transcript to English in 2000-character segments (the web API's limit). Translated files are saved to `data/langchain_en/` and `data/langgraph_en/`. This phase has no ML models — it is lightweight.

- **Phase B — Chunk → Embed → Store**: Loads LaBSE once, then for each translated transcript: splits into 1200-char overlapping chunks (`RecursiveCharacterTextSplitter`, overlap=250), wraps each chunk in a `Document` with metadata (`video_id`, `title`, `url`, `playlist`), and adds to ChromaDB. Videos already in the collection are skipped automatically.

Both phases are idempotent — safe to re-run at any time.

### 2. Pipeline (`pipeline.py`)

This file is the core of the project. It does two things depending on how it is invoked:

**As a pipeline** (normal execution):

The pipeline is built as a LangGraph `StateGraph`. Every request flows through these nodes:

- **`thread_check`** — determines if this is a new or existing conversation thread. New threads skip memory retrieval.

- **`memory`** — searches the FAISS memory store for semantically similar past Q&A pairs from this user's thread. Injects relevant history as context into the state.

- **`youtube_retriever` + `wiki_retriever`** — these run in **parallel** using LangGraph's fan-out pattern (`add_edge` to both simultaneously). YouTube retrieval hits ChromaDB with a LaBSE embedding of the query. Wikipedia retrieval calls the `search_wikipedia` MCP tool. Retrieved YouTube chunks are translated to English before being passed downstream.

- **`merge`** — combines and deduplicates results from both sources.

- **`decision`** — the LLM receives both source previews and the query, then returns a strict JSON routing decision: `{"decision": "youtube|wiki|hybrid|fallback"}`. The prompt explicitly tells the LLM that YouTube contains CampusX LangChain/LangGraph course content, so it doesn't incorrectly route course questions to Wikipedia.

- **Answer nodes** — conditional routing sends to `yt_answer`, `wiki_answer`, `hybrid_answer`, or `fallback_answer` based on the decision. Each node generates a final answer using only its designated source.

- **`save`** — persists the Q&A pair to the FAISS memory store so future turns in the same thread have context.

**As an MCP server** (launched with `--mcp-server`):

When `api.py` starts up, it spawns `pipeline.py --mcp-server` as a subprocess over stdio. In this mode the file registers a `search_wikipedia` tool using FastMCP and serves it via the Model Context Protocol. The `MultiServerMCPClient` connects to this subprocess and exposes it as a LangChain tool that the pipeline's `wiki_retriever` node calls.

This means the same file plays two roles — the pipeline and its own Wikipedia tool server.

### 3. Why LaBSE for YouTube Retrieval

The CampusX transcripts are in Hindi. LaBSE (`sentence-transformers/LaBSE`) is a multilingual embedding model trained on 109 languages. It maps sentences from different languages into the same vector space, so an English query like *"what are nodes in LangGraph"* produces a vector that is numerically close to the Hindi transcript chunk that discusses the same concept.

This means the vector search works cross-lingually without any query translation step. The translation only happens after retrieval — to convert the retrieved Hindi chunks to English so the Decision LLM can read and evaluate them.

### 4. API (`api.py`)

FastAPI with a lifespan context manager. On startup:

1. Loads LaBSE (~16s) and all-MiniLM-L6-v2 (~7s) **once**
2. Opens ChromaDB and FAISS stores
3. Starts the Wikipedia MCP subprocess and fetches the tool
4. Compiles the LangGraph

All of this is stored in a module-level `_graph` variable. Every `POST /query` request reuses the pre-compiled graph — only LLM inference and MCP calls happen per-request, bringing response time from ~23s to ~5-8s.

**Request:**
```json
{
  "query": "what are nodes in LangGraph",
  "user_id": "tejas",
  "thread_id": "abc-123"
}
```

**Response:**
```json
{
  "answer": "In LangGraph, nodes represent tasks...",
  "selected_source": "youtube",
  "user_id": "tejas",
  "thread_id": "abc-123"
}
```

### 5. Frontend (`frontend/`)

Three files with clear single responsibilities:

- **`api_client.py`** — the only file that knows the backend URL. One function: `query()`.
- **`db.py`** — SQLite helpers. Manages two tables: `sessions` (one row per conversation) and `messages` (one row per message with role, content, source).
- **`app.py`** — Streamlit UI. Sidebar shows user name input, New Chat button, and past sessions with a delete button per session. Main area renders the chat with colour-coded source badges (YouTube = red, Wikipedia = blue, Hybrid = purple). Sessions persist across app restarts via SQLite.

The SQLite database is purely for the UI — it stores what the user sees. The actual RAG memory (semantic retrieval of past exchanges) lives in `pipeline.py`'s FAISS store, keyed by `thread_id`.

---

## Running the Project

### Prerequisites

```bash
conda activate bluParrot
```

### One-time data setup

```bash
# 1. Fetch transcripts (requires internet, YouTube may rate-limit)
python scripts/01_fetch_transcripts.py \
  "https://www.youtube.com/watch?v=pSVk-5WemQ0&list=PLKnIA16_RmvaTbihpo4MtzVm4XOQa0ER0" \
  langchain

python scripts/01_fetch_transcripts.py \
  "https://www.youtube.com/watch?v=yC36gN-rqjo&list=PLKnIA16_RmvYsvB8qkUQuJmJNuiCUJFPL" \
  langgraph

# 2. Translate + embed into ChromaDB (Phase A then Phase B)
python scripts/02_build_rag.py
```

### Running the app

```bash
# Terminal 1 — backend
uvicorn api:app --port 8000

# Terminal 2 — frontend
streamlit run frontend/app.py
```

Open `http://localhost:8501` in your browser.

### API only (no UI)

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "what is RAG", "user_id": "tejas", "thread_id": "t1"}'
```

Interactive docs: `http://localhost:8000/docs`

---

## Key Design Decisions

**Dual-mode `pipeline.py`** — having the pipeline file also serve as the MCP server avoids deploying a separate process. The same file handles both roles depending on the `--mcp-server` flag.

**Parallel retrieval** — YouTube and Wikipedia are queried simultaneously using LangGraph's fan-out. This cuts latency compared to sequential retrieval.

**Translation at retrieval time, not ingestion time** — LaBSE retrieves cross-lingually so Hindi chunks are stored as-is. Translation only happens after retrieval so the Decision LLM can read them. This avoids re-embedding if translation quality improves later.

**FastAPI lifespan** — embedding models are loaded once at server startup and shared across all requests. Without this, each request would reload LaBSE (16s) and all-MiniLM (7s), making the API unusably slow.

**Two-phase RAG build script** — translation (Phase A) is network I/O with no ML models. Embedding (Phase B) loads LaBSE into RAM. Separating them prevents the system from running out of memory and allows either phase to be re-run independently.

**SQLite for session persistence** — Streamlit's `session_state` is lost on page refresh. SQLite stores the full conversation history so users can return to past chats. The `thread_id` links the UI's stored messages to the pipeline's FAISS memory, keeping both in sync.
