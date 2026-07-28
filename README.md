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

   ```bash
   cp .env.example .env # copy .env.example .env on window
   ```

3. **Add your DEEPSEEK_API_KEY** — in `.env`:

   ```
   DEEPSEEK_API_KEY=your_key_here
   DEEPSEEK_MODEL=your_prefer_model   # optional override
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
 Documents        Ingest &        Embeddings          Chroma DB          DeepSeek LLM
 (.txt files)  →   Chunk      →  (MiniLM-L6-v2,   →  (persistent    →   (grounded,
                  ingest.py       local, no API        vector store)     streamed)
                                  key)                                   generate.py
                                                                              │
                                                                              ▼
                                              FastAPI (api.py) — SSE streaming to the browser UI
```

**Request flow for one question:**

1. Browser POSTs the question to `/api/chat`.
2. `classify_and_extract_query()` (DeepSeek call) pulls out any date expression ("last week", "yesterday") and returns a cleaned query plus with a date if the the question has.
3. `VectorStore.query()` embeds the cleaned query locally, runs Chroma similarity search (optionally filtered by the extracted date range), and drops any match below a similarity threshold.
4. The server immediately streams a `sources` event back with the retrieved chunks' metadata.
5. `llm_answer_stream()` sends the retrieved context + running conversation history to DeepSeek with `stream=True` and forwards each token to the browser as a `token` event.
6. On completion, the full answer is appended to the shared conversation history, and a `done` event (with latency) closes out the turn.

## Design decisions

**FastAPI + custom HTML/JS instead of Streamlit.**
Streamlit is great for quickly verifying retrieval quality, but it re-runs the whole script on every changing. Moving to FastAPI gave direct control over Server-Sent Events for streaming, and a custom frontend that can render a real chat layout.

**Chroma with a persistent local path, not in-memory.**
Rebuilding embeddings on every process start would be wasteful once the corpus grows past a trivial size. Chroma's `PersistentClient` writes to `data/chroma_db/` so the index still remaining event though server restarts. Persistence allows us to process documents once and load the existing database instantly on future runs.

**Local sentence-transformers embeddings, not an API embedding model.**
`all-MiniLM-L6-v2` runs on CPU, needs no API key, and is fast enough for a few thousand chunks and in this project has the total ducuments 70 and chucks around 711.

**A similarity threshold (0.4) that can return zero results.**
I set the threhold 0.4, that mean the chunk that get the similarity score below the threhold will drop because traditionally we do not want to pass the low-similarity or irrelevant chunk to the LLM.

**Date extraction as a separate classification step.**
Rather than asking one LLM call to both interpret dates _and_ write the final answer, date/time parsing is split into its own lightweight call (`classify_query.py`) that runs before retrieval. This keeps the retrieval query clean and keeps the date logic testable.

## Known limitations

Conversation state is in-memory and single-process — restarting the server clears it, and it isn't safe for concurrent multi-user isolation.
\_ FastAPI/RAG backend is passing only the standalone latest query string to ChromaDB without incorporating conversational context, so the system might product the next answer go out of the topic from the previous conversation in case user do not clarify the prompt clearly.

## Query Evaludation

1. Lists Cambodia Volleyball team news in recent 1 month ago (top_k = 3) \
   Answer:

```
   Based on the context provided from "Cambodia celebrates historic volleyball title with hard fought win over regional rivals - Phnom Penh Post", here are some news about the Cambodia Volleyball team from the recent past:

   1. Historic Volleyball Title: The Cambodian men's volleyball team won the SEA V-Cup 2026 trophy with a 3-2 victory over Indonesia.
   2. Gritty Win: The team stunned Indonesia, a regional powerhouse, with a score of 25-23, 28-26, 23-25, 22-25, 15-11.
   3. Upset in Volleyball History: This win is considered one of the greatest upsets in Cambodia's volleyball history.
   4. Previous Loss: Cambodia had previously lost to Indonesia 3-0 during the group stage and had never beaten them in international competition.
   5. Call for Official Welcome: Many supporters have called for an official welcome home for the team to recognize their unprecedented international success.

```

Result: The date filter successfully captured articles published within the last few days (July 20–21, 2026), satisfying the temporal requirement of "recent 1 month ago" and purely related to the Cambodia volleyball team. The top score chucks that we get have 4 out of the 5 retrieved chunks originating from the exact same article (Cambodia celebrates historic volleyball title...). While this ensures high context coverage for that single event, it reduces topic diversity across the 5 allocated slots.

2.  help descript the situation right now about Cambodia Kun khmer.(top_k = 3) \
    Answer:

```
   According to Khov Chhay, the situation with Cambodia's Kun Khmer is very promising. As stated in the article "Khov Chhay: “Kun Khmer no longer seeking the world — world coming to Kun Khmer'” from the Phnom Penh Post, there is a strong wave of support for Kun Khmer, with many countries and organizations from around the world wanting to join and become part of the Kun Khmer family.

   In fact, Chhay describes the situation as a "flood breaking through a dam" with daily inquiries from organizations wanting to be involved with Kun Khmer. This has led to a shift where "Kun Khmer is no longer going out to seek the world — the world is coming to Kun Khmer" (Khov Chhay: “Kun Khmer no longer seeking the world — world coming to Kun Khmer'” - Phnom Penh Post).

   Additionally, events like the Kun Khmer world championships have also helped promote Cambodia's coastal tourism, with foreign participants sharing their experiences on social media and showcasing the country's natural beauty to a global audience (Kun Khmer world champs a 'double whammy' with coastal tourism promotion - Phnom Penh Post). Overall, it seems like Kun Khmer is gaining international recognition and attention, which is also benefiting Cambodia's tourism industry.
```

Result: The LLM demonstrated strong safety behavior. Instead of inventing or hallucinating match results for Sydney because the containing document does not mention the result. This confirms the grounded prompt template is working as expected.

3. I see the news that there were a conflict after the match end between Cambodia athletes VS Thailand athletes , does it true? (top_k = 3) \
   Answer

```
   According to the article "Khov Chhay: “Kun Khmer no longer seeking the world — world coming to Kun Khmer'” from the Phnom Penh Post, Cambodia sent a team of boxers to compete in a tournament in Sydney, Australia.

   The event was held on July 17, through cooperation between Cambodian and Australian partners. Cambodia sent five male fighters and one female athlete to defend and challenge for championship belts. Unfortunately, the article does not provide the specific results of the competition.

   If you're looking for more information on the event, I recommend checking the article "Khov Chhay: “Kun Khmer no longer seeking the world — world coming to Kun Khmer'” from the Phnom Penh Post for more details.
```

Result:The answer is out of the topic Kun Khmer and go to the football topic, this happened because the FastAPI/RAG backend is passing only the standalone latest query string to ChromaDB without incorporating conversational context, the system completely lost the "Kun Khmer" context.

4. I see the news that there were a conflict after the match end between Cambodia athletes VS Thailand athletes , does it true? (top_k = 3) \
   Answer:

```
   I don't have information about that in my knowledge base. The provided context does mention tensions between Cambodia and Thailand, particularly in the article "Can the Young Kouprey upset Thailand and set a second historic record today? - Phnom Penh Post", which notes that there are ongoing border-related tensions between the two countries. However, it does not specifically mention a conflict between Cambodian and Thai athletes after a match. If you're looking for information on a specific incident, I recommend checking the latest news updates or official reports for more information.

```

Result: The answer is out of the topic Kun Khmer and go to the football topic, this happened because the FastAPI/RAG backend is passing only the standalone latest query string to ChromaDB without incorporating conversational context, the system completely lost the "Kun Khmer" context.

5. help listing place that held half marathon starting from 1 January 2026 in Cambodia. (top_k = 3) \
   Answer:

```
   I don't have information about that in my knowledge base. The provided context only mentions a possible 2027 international half marathon on Koh Rong and an adjusted route for the Sihanoukville half marathon, but it does not provide a list of places that have held half marathons in Cambodia starting from January 1, 2026. If you're looking for information on upcoming or past half marathons in Cambodia, I recommend checking the official website of the National Olympic Committee of Cambodia (NOCC) or other reliable sources for more information.
```

Result:The automatic query classifier/extractor extracted start_date="2026-01-01" from the prompt. Both retrieved articles (published March 5, 2026, and May 13, 2026) satisfy the temporal requirement (greater than 1 January 2026). Rather than making assumptions or falsely listing them as completed events, the LLM correctly identified the context to mention a possible 2027 international half marathon event on Koh Rong.

6. help listing place that held half marathon starting from 1 January 2026 in Cambodia (top_k = 5) \
   Answer:

```
   Based on the provided context, here are the places that are likely to hold or have held a half marathon in Cambodia starting from 1 January 2026:

   1. Sihanoukville - The 11th International Half Marathon was scheduled for March 22, with a route featuring nearly 20km of coastline (Source: Sihanoukville half marathon route adjusted; now features nearly 20km of coastline - Phnom Penh Post)

   2. Koh Rong - The National Olympic Committee of Cambodia (NOCC) is planning to inspect conditions on Koh Rong for a possible 2027 international half marathon (Source: Running on island time: Koh Rong half marathon looking likely - Phnom Penh Post)

   Note: The context does not provide information on other half marathons that may have taken place in Cambodia starting from 1 January 2026. These are the only two places mentioned in the context as potential or planned locations for half marathons.
```

Result: Having more repetitive chunks of the same query gave the LLM extra context regarding the date (March 22 for Sihanoukville). As a result, it shifted from a hard refusal to a helpful list of locations hosting the half marathon.
