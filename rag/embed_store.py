"""
Vector store: turn chunks into vectors and support similarity search over them.

Uses ChromaDB with a local sentence-transformers embedding model
(all-MiniLM-L6-v2), plus optional date-range filtering driven by
classify_query.classify_and_extract_query().
"""

import os
from datetime import datetime
from typing import List, Tuple, Set, Optional

import chromadb
from chromadb.utils import embedding_functions

from .ingest import Chunk
from .classify_query import classify_and_extract_query


def convert_to_timestamp(date_str: Optional[str]) -> Optional[int]:
    """Converts a YYYY-MM-DD string into a Unix timestamp integer."""
    if not date_str:
        return None
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        return int(dt.timestamp())
    except (ValueError, TypeError):
        # Malformed date from the LLM extractor shouldn't crash the query.
        return None


class VectorStore:
    def __init__(self, db_path: str = "data/chroma_db", collection_name: str = "knowledge_base"):
        self.db_path = db_path
        self.collection_name = collection_name

        # Initialize Persistent Chroma Client
        self.client = chromadb.PersistentClient(path=self.db_path)

        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )

    def build(self, chunks: List[Chunk]) -> None:
        """Stores chunk documents and metadata in ChromaDB. Embeddings are generated automatically."""
        ids = [c.chunk_id for c in chunks]
        texts = [
            f"title: {c.title}. Author: {c.author}. date: {c.date}. content: {c.text}"
             for c in chunks
            
            ]
        metadatas = [{
            "title": c.title,
            "url": c.url,
            "date": c.date,
            "source": c.source,
            "author": c.author
        } for c in chunks]

        print(f"Embedding and upserting {len(chunks)} chunks locally via all-MiniLM-L6-v2...")
        self.collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )
        print("✅ Local vector store build complete!")

    # def query(
    #     self,
    #     query: str,
    #     top_k: int = 3,
    #     candidate_k: int = 15,
    #     start_date: Optional[str] = None,
    #     end_date: Optional[str] = None
    # ) -> List[Tuple[Chunk, float]]:

    #     threshold = 0.4
    #     search_query = query
    #     seen_ids: Set[str] = Set()


    #     # If dates are not manually passed, run automatic classification/extraction
    #     if not start_date and not end_date:
    #         api_key = os.environ.get("DEEPSEEK_API_KEY")
    #         intent = classify_and_extract_query(query, api_key=api_key)

    #         search_query = intent["clean_query"]
    #         if intent.get("has_date_filter"):
    #             start_date = intent["start_date"]
    #             end_date = intent["end_date"]
        
    #     start_ts = convert_to_timestamp(start_date)
        
    #     end_ts = convert_to_timestamp(end_date)

    #     where_filter = None
    #     if start_ts and end_ts:
    #         if start_ts == end_ts:
    #             where_filter = {"date": start_ts}
    #         else:
    #             where_filter = {
    #                 "$and": [
    #                     {"date": {"$gte": start_ts}},
    #                     {"date": {"$lte": end_ts}}
    #                 ]
    #             }
    #     elif start_ts:
    #         where_filter = {"date": {"$gte": start_ts}}
    #     elif end_ts:
    #         where_filter = {"date": {"$lte": end_ts}}

    #     results = self.collection.query(
    #         query_texts=[search_query],
    #         n_results=candidate_k,
    #         where=where_filter
    #     )

    #     if not results['documents'] or not results['documents'][0]:
    #         return []

    #     retrieved_items = []
    #     # seen_chunks: Set[str] = set()
    #     seen_ids: Set[str] = set()


    #     for doc_text, meta, dist, chunk_id in zip(
    #         results['documents'][0],
    #         results['metadatas'][0],
    #         results['distances'][0],
    #         results['ids'][0]
    #     ):
    #         #title = meta.get("title", "Untitled")

    #         if chunk_id in seen_ids:
    #             continue

    #         seen_ids.add(chunk_id)


    #         # Cosine similarity conversion (Chroma stores cosine *distance*
    #         # when hnsw:space="cosine", so similarity = 1 - distance)
    #         similarity_score = 1.0 - dist

    #         if similarity_score < threshold:
    #             continue

    #         clean_text = doc_text


    #         chunk = Chunk(
    #             chunk_id=chunk_id,
    #             title=meta.get("title", "Untitled"),
    #             url=meta.get("url", ""),
    #             date=meta.get("date", ""),
    #             source=meta.get("source", ""),
    #             author=meta.get("author", ""),
    #             text=doc_text
    #         )

           
            
    #         retrieved_items.append((chunk, similarity_score))

    #         # Stop as soon as we have top_k distinct chunks
    #         if len(retrieved_items) == top_k:
    #             break

    #     if not retrieved_items:
    #         return []
            
    #     return retrieved_items

    def query(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 15,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> List[Tuple[Chunk, float]]:

        threshold = 0.4
        search_query = query

        if not start_date and not end_date:
            api_key = os.environ.get("DEEPSEEK_API_KEY")
            intent = classify_and_extract_query(query, api_key=api_key)

            search_query = intent["clean_query"]
            if intent.get("has_date_filter"):
                start_date = intent["start_date"]
                end_date = intent["end_date"]
        
        start_val = convert_to_timestamp(start_date)
        end_val = convert_to_timestamp(end_date)

        where_filter = None
        if start_val and end_val:
            if start_val == end_val:
                where_filter = {"date": start_val}
            else:
                where_filter = {
                    "$and": [
                        {"date": {"$gte": start_val}},
                        {"date": {"$lte": end_val}}
                    ]
                }
        elif start_val:
            where_filter = {"date": {"$gte": start_val}}
        elif end_val:
            where_filter = {"date": {"$lte": end_val}}

        results = self.collection.query(
            query_texts=[search_query],
            n_results=candidate_k,
            where=where_filter
        )

        if not results['documents'] or not results['documents'][0]:
            return []

        retrieved_items = []
        seen_ids: Set[str] = set() # 💡 CHANGED: Track IDs instead of full text for safety

        for doc_text, meta, dist, chunk_id in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0],
            results['ids'][0]
        ):
            # 💡 CHANGED: Prevent duplicate chunks using unique IDs
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)

            similarity_score = 1.0 - dist
            if similarity_score < threshold:
                continue

            # Optional Step: If you want to clean Option B's injected headers out of 
            # your downstream text before giving it to your LLM, do it here:
            clean_text = doc_text
            if "Content: " in doc_text:
                clean_text = doc_text.split("Content: ", 1)[1]

            chunk = Chunk(
                chunk_id=chunk_id,
                title=meta.get("title", "Untitled"),
                url=meta.get("url", ""),
                date=meta.get("date", ""),
                source=meta.get("source", ""),
                author=meta.get("author", ""),
                text=clean_text # Restores the original text body to your application
            )
            
            retrieved_items.append((chunk, similarity_score))

            if len(retrieved_items) == top_k:
                break
                
        return retrieved_items
