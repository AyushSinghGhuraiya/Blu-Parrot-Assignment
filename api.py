#!/usr/bin/env python3
"""
api.py  —  FastAPI wrapper for the Smart Query Assistant pipeline
=================================================================

Speed fix — why lifespan matters:
    LaBSE takes ~16s to load.  all-MiniLM takes ~7s.
    Without lifespan → both models reload on EVERY request = 23s overhead.
    With lifespan    → both models load ONCE at startup.
    Per-query time after fix: ~5-8s (LLM inference + MCP + translation only).

Run:
    conda activate bluParrot
    cd "Smart Query Assistant"
    uvicorn api:app --port 8000

Docs:  http://localhost:8000/docs
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from pipeline import (
    build_embeddings,
    build_yt_embeddings,
    build_youtube_store,
    build_memory_store,
    build_llm,
    build_graph,
    MultiServerMCPClient,
    QueryState,
)

_PIPELINE_FILE = str(Path(__file__).parent / "pipeline.py")

# Compiled graph — set once during lifespan, reused on every request
_graph = None


# ── Startup / Shutdown ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load all heavy components ONCE when the server starts.
    They stay in memory and are reused for every request.

    Without this:  every request rebuilds embeddings = 23s overhead
    With this:     startup costs 25s once, each query costs ~5-8s
    """
    print("\n[Startup] Loading embedding models (one-time, ~25s)…")
    mem_embeddings = build_embeddings()     # all-MiniLM-L6-v2  — memory store
    yt_embeddings  = build_yt_embeddings()  # LaBSE             — YouTube ChromaDB
    print("[Startup] Embeddings ready.")

    youtube_store = build_youtube_store(yt_embeddings)
    memory_store  = build_memory_store(mem_embeddings)
    print("[Startup] Vector stores ready.")

    llm = build_llm()
    print("[Startup] LLM ready.")

    # Wikipedia MCP tool — each invocation spawns its own subprocess,
    # so we just store the tool object, no persistent connection needed.
    mcp_client = MultiServerMCPClient({
        "wikipedia": {
            "command":   sys.executable,
            "args":      [_PIPELINE_FILE, "--mcp-server"],
            "transport": "stdio",
        }
    })
    tools     = await mcp_client.get_tools()
    wiki_tool = next(t for t in tools if t.name == "search_wikipedia")
    print(f"[Startup] MCP tool ready: {wiki_tool.name!r}")

    # Compile graph once — stored in module-level variable, reused on every request
    global _graph
    _graph = build_graph(llm, youtube_store, memory_store, wiki_tool)
    print("[Startup] LangGraph compiled. Server is ready.\n")

    yield   # ← server handles requests here

    print("[Shutdown] Server stopped.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "Smart Query Assistant",
    description = "Multi-source RAG: YouTube (ChromaDB/LaBSE) + Wikipedia (MCP) + Memory",
    lifespan    = lifespan,
)


# ── Schemas ───────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query:     str
    user_id:   str = "user_1"
    thread_id: str = "thread_1"

class QueryResponse(BaseModel):
    answer:          str
    selected_source: str
    user_id:         str
    thread_id:       str


# ── Endpoint ──────────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Run the pipeline for one query.
    Graph is pre-compiled — only LLM inference + MCP + translation run here.
    """
    initial_state: QueryState = {
        "query":           request.query,
        "user_id":         request.user_id,
        "thread_id":       request.thread_id,
        "is_new_thread":   False,
        "memory_context":  "",
        "youtube_results": [],
        "wiki_results":    [],
        "merged_context":  "",
        "selected_source": "",
        "final_answer":    "",
    }

    final_state = await _graph.ainvoke(initial_state)

    return QueryResponse(
        answer          = final_state["final_answer"],
        selected_source = final_state["selected_source"],
        user_id         = request.user_id,
        thread_id       = request.thread_id,
    )
