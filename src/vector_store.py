from __future__ import annotations

from typing import Any

import chromadb

from . import config
from .utils import slugify


def collection_name() -> str:
    model_slug = slugify(config.get_active_embedding_model()) or "default"
    provider_slug = slugify(config.get_embedding_provider()) or "default"
    return f"nyc_school_policy_{provider_slug}_{model_slug}"


def get_client() -> chromadb.PersistentClient:
    config.ensure_directories()
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def get_collection(reset: bool = False):
    client = get_client()
    target_name = collection_name()
    if reset:
        try:
            client.delete_collection(target_name)
        except Exception:
            pass
    return client.get_or_create_collection(name=target_name)


def upsert_chunks(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    reset: bool = False,
) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError("Chunk count and embedding count must match.")
    collection = get_collection(reset=reset)
    collection.upsert(
        ids=[chunk["chunk_id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[
            {
                "title": chunk["title"],
                "topic": chunk["topic"],
                "source_url": chunk["source_url"],
                "document_type": chunk.get("document_type", "html"),
                "accessed_date": chunk.get("accessed_date", ""),
                "heading": chunk.get("heading", ""),
            }
            for chunk in chunks
        ],
        embeddings=embeddings,
    )


def query_chunks(
    query_embedding: list[float],
    top_k: int = 5,
    where: dict[str, Any] | None = None,
) -> dict[str, Any]:
    collection = get_collection(reset=False)
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
    )
