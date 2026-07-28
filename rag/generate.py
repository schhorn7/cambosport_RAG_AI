
"""
Generation: turn retrieved chunks + a query into a final answer.

Modes provided:
- "extractive" (default): no API key needed, works immediately. Just stitches
  together the retrieved chunks so you can verify retrieval quality before
  wiring up an LLM.
- "llm": calls a Gemini model (via the OpenAI-compatible endpoint) to write a
  grounded answer from the retrieved context. Requires GEMINI_API_KEY.
- "llm" streaming: same as above, but yields the answer token-by-token so a
  caller (e.g. a FastAPI StreamingResponse) can stream it to the client as
  it's generated, instead of waiting for the full response.
"""

# import os
# from typing import List, Tuple, Optional, Iterator, Dict

# from openai import OpenAI
# from groq import AsyncGroq

# from .ingest import Chunk

# BOT_TOPIC = "Sport News Article Chatbot"

# # Change this if "gemini-2.0-flash" isn't the model your API key has access
# # to — check https://ai.google.dev/gemini-api/docs/models for current names.
# # DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "deepseek-v4-flash")
# API_KEY=os.environ.get("DEEPSEEK_API_KEY")
# DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-flash"
# SYSTEM_PROMPT_TEMPLATE = """\
# You are a helpful {topic} assistant.

# Rules:
# - Answer ONLY using the context provided below. Cite the source title(s).
# - If the answer is not in the context, say:
#   "I don't have information about that in my knowledge base."
# - Be friendly, clear, and encouraging.
# - Do not make up facts.

# Context:
# {context}
# """


# def _build_messages(query: str, retrieved: List[Tuple[Chunk, float]],
#                      history: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, str]]:
#     """Shared message-building logic for both the blocking and streaming paths."""
#     context = "\n---\n".join(
#         f"Source: {c.title}\n{c.text}" for c, _ in retrieved
#     )
#     system_prompt = SYSTEM_PROMPT_TEMPLATE.format(topic=BOT_TOPIC, context=context)

#     messages = [{"role": "system", "content": system_prompt}]
#     if history:
#         # history is a plain list of {"role": "user"/"assistant", "content": str}
#         # representing the single, global running conversation.
#         messages.extend(history)
#     messages.append({"role": "user", "content": query})
#     return messages


# def _client() -> OpenAI:
#     return OpenAI(
#         api_key=API_KEY,
#         base_url="https://api.deepseek.com",
#     )


# def extractive_answer(query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
#     if not retrieved:
#         return "No relevant passages were found for that query."
#     lines = [f"Top passages related to: \u201c{query}\u201d\n"]
#     for chunk, score in retrieved:
#         lines.append(f"[{chunk.title}, score={score:.2f}] {chunk.text}\n")
#     return "\n".join(lines)


# def llm_answer(query: str, retrieved: List[Tuple[Chunk, float]],
#                history: Optional[List[Dict[str, str]]] = None) -> str:
#     # api_key = os.environ.get("GEMINI_API_KEY")
#     if not API_KEY:
#         return (
#             "[LLM mode not configured] Set GEMINI_API_KEY to enable grounded "
#             "LLM answers. Falling back to extractive mode:\n\n"
#             + extractive_answer(query, retrieved)
#         )

#     if not retrieved:
#         return "I don't have information about that in my knowledge base."

#     messages = _build_messages(query, retrieved, history)

#     try:
#         response = _client().chat.completions.create(
#             model=DEFAULT_GEMINI_MODEL,
#             messages=messages,
#             temperature=0.1,  # Low temperature keeps responses grounded
#         )
#         return response.choices[0].message.content
#     except Exception as e:
#         return f"[Gemini API Error]: {str(e)}"


# def llm_answer_stream(query: str, retrieved: List[Tuple[Chunk, float]],
#                        history: Optional[List[Dict[str, str]]] = None) -> Iterator[str]:
#     """Same as llm_answer, but yields text deltas as they arrive from Gemini.

#     Every branch yields at least one chunk (never returns silently) so a
#     caller streaming this straight into an HTTP response always has
#     something to send.
#     """
#     # api_key = os.environ.get("GEMINI_API_KEY")
#     if not API_KEY:
#         yield (
#             "[LLM mode not configured] Set GEMINI_API_KEY to enable grounded "
#             "LLM answers. Falling back to extractive mode:\n\n"
#             + extractive_answer(query, retrieved)
#         )
#         return

#     if not retrieved:
#         yield "I don't have information about that in my knowledge base."
#         return

#     messages = _build_messages(query, retrieved, history)

#     try:
#         stream = _client().chat.completions.create(
#             model=DEFAULT_GEMINI_MODEL,
#             messages=messages,
#             stream=True,
#         )
#         got_any = False
#         for event in stream:
#             delta = event.choices[0].delta.content
#             if delta:
#                 got_any = True
#                 yield delta
#         if not got_any:
#             yield "[No content returned by the model]"
#     except Exception as e:
#         yield f"[Gemini API Error]: {str(e)}"


# def generate_answer(query: str, retrieved: List[Tuple[Chunk, float]], mode: str = "extractive") -> str:
#     if mode == "llm":
#         return llm_answer(query, retrieved)
#     return extractive_answer(query, retrieved)

import os
from datetime import datetime
from typing import List, Tuple, Optional, Iterator, Dict

from openai import OpenAI

from .ingest import Chunk


def _format_date(ts) -> str:
    """Convert a Unix timestamp (int or str) to YYYY-MM-DD, or return as-is if already formatted."""
    if not ts:
        return "Unknown date"
    try:
        return datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d")
    except (ValueError, TypeError, OSError):
        return str(ts)

BOT_TOPIC = "Sport News Article Chatbot"

# Change this if "deepseek-v4-flash" isn't the model your API key has
# access to — verify against DeepSeek's published model list.
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-pro"

# BUG FIX: this used to be a module-level constant —
#   API_KEY = os.environ.get("DEEPSEEK_API_KEY")
# — which gets evaluated the moment this file is *imported*. app.py imports
# rag.generate BEFORE it calls load_dotenv(), so the env var was always read
# as empty/None at import time regardless of what was actually in .env,
# permanently freezing API_KEY at None for the whole process (that's why you
# always landed in the "not configured" fallback even with a valid key).
# Reading it inside a function instead means it's looked up at call time,
# after load_dotenv() has already populated os.environ.
def _get_api_key() -> Optional[str]:
    return os.environ.get("DEEPSEEK_API_KEY")


SYSTEM_PROMPT_TEMPLATE = """\
You are a helpful {topic} assistant.

Rules:
- Answer ONLY using the context provided below. Cite the source title(s).
- If the answer is not in the context, say:
  "I don't have information about that in my knowledge base."
- Be friendly, clear, and encouraging.
- Do not make up facts.

Context:
{context}
"""


def _build_messages(query: str, retrieved: List[Tuple[Chunk, float]],
                     history: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, str]]:
    """Shared message-building logic for both the blocking and streaming paths."""
    context = "\n---\n".join(
        f"Source: {c.title}\nDate: {_format_date(c.date)}\nURL: {c.url}\n{c.text}" for c, _ in retrieved
    )
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(topic=BOT_TOPIC, context=context)

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        # history is a plain list of {"role": "user"/"assistant", "content": str}
        # representing the single, global running conversation.
        messages.extend(history)
    messages.append({"role": "user", "content": query})
    return messages


def _client() -> OpenAI:
    return OpenAI(
        api_key=_get_api_key(),
        base_url="https://api.deepseek.com",
    )


def extractive_answer(query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
    if not retrieved:
        return "No relevant passages were found for that query."
    lines = [f"Top passages related to: \u201c{query}\u201d\n"]
    for chunk, score in retrieved:
        lines.append(f"[{chunk.title}, score={score:.2f}] {chunk.text}\n")
    return "\n".join(lines)


def llm_answer(query: str, retrieved: List[Tuple[Chunk, float]],
               history: Optional[List[Dict[str, str]]] = None) -> str:
    api_key = _get_api_key()
    if not api_key:
        return (
            "[LLM mode not configured] Set DEEPSEEK_API_KEY to enable grounded "
            "LLM answers. Falling back to extractive mode:\n\n"
            + extractive_answer(query, retrieved)
        )

    if not retrieved:
        return "I don't have information about that in my knowledge base."

    messages = _build_messages(query, retrieved, history)

    try:
        # BUG FIX: this used to reference `DEFAULT_GEMINI_MODEL`, a name that
        # no longer exists in this file (its definition was commented out
        # when this was renamed to DEFAULT_DEEPSEEK_MODEL) — every real call
        # raised a NameError here, which the broad except below silently
        # turned into a misleading "[Gemini API Error]" message.
        response = _client().chat.completions.create(
            model=DEFAULT_DEEPSEEK_MODEL,
            messages=messages,
            temperature=0.1,  # Low temperature keeps responses grounded
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[DeepSeek API Error]: {str(e)}"


def llm_answer_stream(query: str, retrieved: List[Tuple[Chunk, float]],
                       history: Optional[List[Dict[str, str]]] = None) -> Iterator[str]:
    """Same as llm_answer, but yields text deltas as they arrive from DeepSeek.

    Every branch yields at least one chunk (never returns silently) so a
    caller streaming this straight into an HTTP response always has
    something to send.
    """
    api_key = _get_api_key()
    if not api_key:
        yield (
            "[LLM mode not configured] Set DEEPSEEK_API_KEY to enable grounded "
            "LLM answers. Falling back to extractive mode:\n\n"
            + extractive_answer(query, retrieved)
        )
        return

    if not retrieved:
        yield "I don't have information about that in my knowledge base."
        return

    messages = _build_messages(query, retrieved, history)

    try:
        stream = _client().chat.completions.create(
            model=DEFAULT_DEEPSEEK_MODEL,
            messages=messages,
            stream=True,
        )
        got_any = False
        for event in stream:
            delta = event.choices[0].delta.content
            if delta:
                got_any = True
                yield delta
        if not got_any:
            yield "[No content returned by the model]"
    except Exception as e:
        yield f"[DeepSeek API Error]: {str(e)}"


def generate_answer(query: str, retrieved: List[Tuple[Chunk, float]], mode: str = "extractive") -> str:
    if mode == "llm":
        return llm_answer(query, retrieved)
    return extractive_answer(query, retrieved)
