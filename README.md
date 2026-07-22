# News-Article RAG Chatbot

A retrieval-augmented chatbot that answers questions related to sport news articles in cambodia from 1 January 2026. Questions are embedded locally, matched against a persistent vector store, and answered by an LLM grounded in the retrieved passages, custom web UI.

## Project structure

```
.
├── api.py                 FastAPI app: startup indexing, /api/chat (SSE), /api/meta, /api/reset
├── rag/
│   ├── ingest.py           load raw .txt articles, chunk them into overlapping pieces
│   ├── embed_store.py      Chroma wrapper: build the index, run similarity + date-filtered queries
│   ├── classify_query.py   LLM call that extracts date filters and strips them from the search query
│   └── generate.py         answer generation: extractive, blocking LLM, and streaming LLM
├── static/
│   ├── index.html          page shell (rail-free, single chat column)
│   ├── style.css            light theme, chat bubbles, docked composer
│   └── app.js               SSE client, history rendering, settings wiring
├── data/
│   ├── sample_docs/news_articles         source .txt articles
│   └── chroma_db/                         persistent vector store (created on first run)
├── .env
└── requirements.txt
```

## Setup

1. **Install dependencies**

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # .venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

2. copy .env.example
   cp .env.example .env # copy .env.example .env on window

3. **Add your GROQ API KEYy** — in `.env`:

   ```
   GROQ_API_KEY=your_key_here
   GROQ_MODEL=your_prefer_model   # optional override
   ```

   Without a key, the app still runs — it just falls back to extractive mode automatically.

4. **Run the server**

   ```bash
   uvicorn api:app --reload
   ```

   The first request builds the index (embeds and upserts every chunk into Chroma); subsequent restarts reuse the persisted `data/chroma_db/`.

5. Open `http://127.0.0.1:8000`.

## Architecture

```
 Documents        Ingest &        Embeddings          Chroma DB          Groq LLM
 (.txt files)  →   Chunk      →  (MiniLM-L6-v2,   →  (persistent    →   (grounded,
                  ingest.py       local, no API        vector store)     streamed)
                                  key)                                   generate.py
                                                                              │
                                                                              ▼
                                              FastAPI (api.py) — SSE streaming to the browser UI
```

**Request flow for one question:**

1. Browser POSTs the question to `/api/chat`.
2. `classify_and_extract_query()` (Gemini call) pulls out any date expression ("last week", "yesterday") and returns a cleaned query plus a start/end date.
3. `VectorStore.query()` embeds the cleaned query locally, runs Chroma similarity search (optionally filtered by the extracted date range), and drops any match below a similarity threshold.
4. The server immediately streams a `sources` event back with the retrieved chunks' metadata.
5. `llm_answer_stream()` sends the retrieved context + running conversation history to Gemini with `stream=True` and forwards each token to the browser as a `token` event.
6. On completion, the full answer is appended to the shared conversation history, and a `done` event (with latency) closes out the turn.

## Design decisions

**FastAPI + custom HTML/JS instead of Streamlit.**
Streamlit is great for quickly verifying retrieval quality, but it re-runs the whole script on every changing Moving to FastAPI gave direct control over Server-Sent Events for streaming, and a custom frontend that can render a real chat layout.

**Chroma with a persistent local path, not in-memory.**
Rebuilding embeddings on every process start would be wasteful once the corpus grows past a trivial size. Chroma's `PersistentClient` writes to `data/chroma_db/` so the index still remaining event though server restarts. Persistence allows us to process documents once and load the existing database instantly on future runs.

**Local sentence-transformers embeddings, not an API embedding model.**
`all-MiniLM-L6-v2` runs on CPU, needs no API key, and is fast enough for a few thousand chunks and in this project has the total ducuments 70 and chucks around 711 the retrieval.

**A similarity threshold (0.4) that can return zero results.**
I set the threhold 0.4, that mean the chunk that get the similarity score below the threhold will drop because traditionally we do not want to pass the low-similarity or irrelevant chunk to the LLM.

**Date extraction as a separate classification step.**
Rather than asking one LLM call to both interpret dates _and_ write the final answer, date/time parsing is split into its own lightweight call (`classify_query.py`) that runs before retrieval. This keeps the retrieval query clean and keeps the date logic testable.

## Known limitations

- Conversation state is in-memory and single-process — restarting the server clears it, and it isn't safe for concurrent multi-user isolation.
  \_ FastAPI/RAG backend is passing only the standalone latest query string to ChromaDB without incorporating conversational context, so the system might product the next answer go out of the topic from the previous conversation in case user do not clarify the prompt clearly.
