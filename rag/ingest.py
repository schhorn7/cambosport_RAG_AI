"""
Ingestion: load raw documents from disk and split them into overlapping chunks.

Upgrade path (for your final project):
- Add PDF/HTML/Markdown loaders (e.g. pypdf, BeautifulSoup) alongside plain .txt
- Swap the naive word-count chunker below for a sentence- or token-aware chunker
- Store document metadata (source URL, author, date) alongside each chunk
"""


import os
import uuid
from dataclasses import dataclass
from typing import List, Dict, Any
from datetime import datetime


@dataclass
class Chunk:
    chunk_id: str
    title: str
    text: str
    url: str
    date: str
    source: str
    author: str


def load_documents(folder: str) -> List[dict]:
    """Load every .txt file in `folder` into {"title": ..., "text": ...} dicts."""
    docs = []
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue
        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()

        doc_data = {
            "title": os.path.splitext(filename)[0].replace("_", " ").title(),
            "text": text
        }

        if "---\n" in text:
            header_part, body_part = text.split("---\n", 1)

            doc_data["text"] = body_part.strip()

            for line in header_part.strip().split("\n"):
                if ":" in line:
                    key, val = line.split(":", 1)
                    key_clean = key.strip().lower()
                    val_clean = val.strip()
                    doc_data[key_clean] = val_clean

        docs.append(doc_data)
    return docs


def chunk_text(text: str, chunk_size: int = 80, overlap: int = 20) -> List[str]:

    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap
    return chunks


def group_lines_into_chunks(lines: List[str], chunk_size: int = 80, overlap_lines: int = 1) -> List[str]:

    chunks: List[str] = []
    current: List[str] = []
    current_words = 0

    for line in lines:
        line_word_count = len(line.split())

        # A single line longer than the whole budget can't be grouped with
        # anything else — flush what we have, then hard-split just this line.
        if line_word_count > chunk_size:
            if current:
                chunks.append("\n".join(current))
            chunks.extend(chunk_text(line, chunk_size=chunk_size, overlap=20))
            current, current_words = [], 0
            continue

        # Adding this line would blow the budget — close out the current
        # chunk and start a new one, carrying a little overlap forward.
        if current and current_words + line_word_count > chunk_size:
            chunks.append("\n".join(current))

            overlap_part = current[-overlap_lines:] if overlap_lines else []
            overlap_words = sum(len(l.split()) for l in overlap_part)

            if overlap_words + line_word_count <= chunk_size:
                current = overlap_part + [line]
                current_words = overlap_words + line_word_count
            else:
                # The overlap alone would already exceed budget with this
                # new line — drop the overlap at this boundary rather than
                # loop trying to fit it (this guarantees every line is
                # consumed in exactly one pass).
                current = [line]
                current_words = line_word_count
            continue

        current.append(line)
        current_words += line_word_count

    if current:
        chunks.append("\n".join(current))

    return chunks


def build_chunk_records(docs: List[dict], word_chunk_size: int = 80, overlap: int = 20) -> List[Chunk]:
    """Turn loaded documents into a flat list of Chunk records ready for embedding."""
    records = []

    for doc in docs:
        title = doc.get("title", "Untitled")
        url = doc.get("url", "")
        date = doc.get("date", "")
        source = doc.get("source", "")
        author = doc.get("author", "")
        body_text = doc.get("text", "")

        date_timestamp = 0
        if date:
            try:
                # Handle string dates safely
                dt = datetime.strptime(str(date), "%Y-%m-%d")
                date_timestamp = int(dt.timestamp())
            except (ValueError, TypeError):
                # Fallback if date is formatted differently or invalid
                date_timestamp = 0

       
        lines = [l.strip() for l in body_text.split("\n") if l.strip()]

        chunk_counter = 0
        pieces = group_lines_into_chunks(lines, chunk_size=word_chunk_size, overlap_lines=1)

        for piece in pieces:
            text_with_title = f"Article Title: {title}\n\n{piece}"

            records.append(
                Chunk(
                    chunk_id=f"{title}::{uuid.uuid4().hex[:8]}",
                    title=title,
                    url=url,
                    date=date_timestamp,
                    source=source,
                    author=author,
                    text=text_with_title
                )
            )
            chunk_counter += 1

    return records