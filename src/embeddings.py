from __future__ import annotations

from typing import Any, Iterable

from . import config
from .utils import load_project_env


def _openai_client() -> Any:
    load_project_env()
    api_key = config.get_openai_api_key()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required to generate embeddings.")
    try:
        from openai import OpenAI
    except Exception as exc:  # pragma: no cover - depends on optional deployment dependency
        raise RuntimeError("OpenAI SDK is unavailable. Install `requirements-local.txt` to use OpenAI embeddings.") from exc
    return OpenAI(api_key=api_key)


def _local_embedding_function() -> Any:
    load_project_env()
    model_name = config.get_local_embedding_model().strip().lower()
    if model_name != "all-minilm-l6-v2":
        raise RuntimeError(
            f"Unsupported local embedding model '{config.get_local_embedding_model()}'. "
            "This project currently supports local semantic retrieval with all-MiniLM-L6-v2 only."
        )
    try:
        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
    except Exception as exc:  # pragma: no cover - depends on optional deployment dependency
        raise RuntimeError(
            "Local MiniLM embeddings require Chroma. Install `requirements-local.txt` "
            "or set EMBEDDING_PROVIDER=none for hosted deterministic mode."
        ) from exc
    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = str(config.get_local_embedding_cache_dir())
    return ONNXMiniLM_L6_V2()


def _normalize_embeddings(raw_vectors: Iterable[Iterable[float]]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for vector in raw_vectors:
        vectors.append([float(value) for value in vector])
    return vectors


def embed_texts(texts: Iterable[str], model: str | None = None) -> list[list[float]]:
    payload = [text for text in texts if str(text).strip()]
    if not payload:
        return []
    provider = config.get_embedding_provider()
    if provider == "local":
        embedding_function = _local_embedding_function()
        return _normalize_embeddings(embedding_function(payload))
    if provider == "openai":
        client = _openai_client()
        response = client.embeddings.create(
            model=model or config.get_embedding_model(),
            input=payload,
        )
        return [item.embedding for item in response.data]
    raise RuntimeError(f"Semantic embeddings are disabled for EMBEDDING_PROVIDER={provider!r}.")


def embed_query(text: str, model: str | None = None) -> list[float]:
    embeddings = embed_texts([text], model=model)
    if not embeddings:
        raise ValueError("Query embedding returned no vectors.")
    return embeddings[0]
