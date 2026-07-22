"""
RAG-Based News Chatbot — FastAPI backend with a streaming chat endpoint.

Run with:
    uvicorn api:app --reload

Then open http://127.0.0.1:8000 in a browser.
"""

import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag.embed_store import VectorStore
from rag.generate import extractive_answer, llm_answer_stream
from rag.ingest import build_chunk_records, load_documents

load_dotenv()

DATA_FOLDER = "data/sample_docs/news_articles/"

# --- Global, in-memory app state ---------------------------------------
# `conversation` is intentionally a single shared list, not keyed by session
# or user — every browser tab talking to this server sees and adds to the
# same running conversation, per your setup.
state: Dict[str, object] = {"store": None, "docs": [], "chunks": []}
conversation: List[Dict[str, str]] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build/load the index once at startup, exactly like the old
    # @st.cache_resource did — not per-request.
    docs = load_documents(DATA_FOLDER)
    chunks = build_chunk_records(docs)
    store = VectorStore()
    store.build(chunks)
    state["store"], state["docs"], state["chunks"] = store, docs, chunks
    print(f"Indexed {len(docs)} documents \u2192 {len(chunks)} chunks")
    yield


app = FastAPI(title="RAG News Chatbot", lifespan=lifespan)


def format_date(ts) -> str:
    if not ts:
        return "Unknown date"
    try:
        return datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d")
    except (ValueError, TypeError, OSError):
        return "Unknown date"


class ChatRequest(BaseModel):
    query: str
    top_k: int = 3
    mode: str = "llm"  # "llm" (streamed, grounded) or "extractive" (instant, no API call)


def sse(payload: dict) -> str:
    """Format one Server-Sent-Events frame."""
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/api/meta")
def meta():
    """Sidebar-equivalent info: what's indexed, and the current conversation."""
    docs = state["docs"]
    return {
        "num_documents": len(docs),
        "num_chunks": len(state["chunks"]),
        "titles": [d.get("title", "Untitled") for d in docs],
        "conversation": conversation,
    }


@app.post("/api/reset")
def reset_conversation():
    conversation.clear()
    return {"status": "cleared"}


@app.post("/api/chat")
def chat(req: ChatRequest):
    query = req.query.strip()
    store: Optional[VectorStore] = state["store"]  # type: ignore[assignment]

    def error_stream(message: str):
        yield sse({"type": "error", "message": message})

    if not query:
        return StreamingResponse(error_stream("Type a question first."), media_type="text/event-stream")
    if store is None:
        return StreamingResponse(error_stream("Index is still loading — try again in a moment."),
                                  media_type="text/event-stream")

    retrieved = store.query(query, top_k=req.top_k)

    sources = [
        {
            "title": c.title,
            "url": c.url,
            "date": format_date(c.date),
            "score": round(score, 3),
            "text": c.text,
        }
        for c, score in retrieved
    ]

    # Snapshot prior turns for LLM context BEFORE appending this turn, then
    # record the user turn immediately so it isn't lost if generation fails.
    history_snapshot = list(conversation)
    conversation.append({"role": "user", "content": query})

    def token_source(mode: str):
        """Yields text deltas regardless of mode, so the SSE loop below
        doesn't need to care whether generation is streamed or instant."""
        if mode == "extractive":
            yield extractive_answer(query, retrieved)
        else:
            yield from llm_answer_stream(query, retrieved, history=history_snapshot)

    def event_stream():
        start = time.monotonic()
        yield sse({"type": "sources", "sources": sources})

        full_answer = ""
        for token in token_source(req.mode):
            full_answer += token
            yield sse({"type": "token", "token": token})

        conversation.append({"role": "assistant", "content": full_answer})
        latency_ms = round((time.monotonic() - start) * 1000)
        yield sse({"type": "done", "latency_ms": latency_ms})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Serve the frontend. Must be mounted last so it doesn't shadow /api/* routes.
app.mount("/", StaticFiles(directory="static", html=True), name="static")