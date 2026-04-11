from __future__ import annotations

import re
from typing import Any

from . import config
from .embeddings import embed_query
from .utils import read_json_lines


STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "your",
    "into",
    "about",
    "what",
    "when",
    "where",
    "how",
    "why",
    "area",
    "areas",
    "grade",
    "school",
    "schools",
    "district",
    "access",
    "policy",
    "guide",
}


def _tokenize(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9']+", text.lower()) if len(token) > 2 and token not in STOPWORDS]


def _snippet_for_row(text: str, query_text: str, max_chars: int = 220) -> str:
    tokens = set(_tokenize(query_text))
    if not text:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        sentence_tokens = set(_tokenize(sentence))
        if tokens.intersection(sentence_tokens):
            snippet = sentence.strip()
            return snippet[:max_chars] + ("..." if len(snippet) > max_chars else "")
    return text[:max_chars] + ("..." if len(text) > max_chars else "")


def _lexical_retrieve(query_text: str, top_k: int, topic: str | None) -> list[dict[str, Any]]:
    rows = read_json_lines(config.POLICY_CHUNKS_PATH)
    query_tokens = set(_tokenize(query_text))
    ranked: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        if topic and str(row.get("topic", "")) != topic:
            continue
        searchable = " ".join(
            [
                str(row.get("title", "")),
                str(row.get("heading", "")),
                str(row.get("topic", "")),
                str(row.get("text", "")),
            ]
        )
        row_tokens = set(_tokenize(searchable))
        overlap = query_tokens.intersection(row_tokens)
        if query_tokens and not overlap:
            continue
        score = float(len(overlap) * 4)
        title_tokens = set(_tokenize(str(row.get("title", ""))))
        heading_tokens = set(_tokenize(str(row.get("heading", ""))))
        score += float(len(query_tokens.intersection(title_tokens)) * 3)
        score += float(len(query_tokens.intersection(heading_tokens)) * 2)
        if topic and row.get("topic") == topic:
            score += 2.0
        if score <= 0:
            continue
        ranked.append((score, row))
    ranked.sort(key=lambda item: item[0], reverse=True)
    results: list[dict[str, Any]] = []
    for _, row in ranked[:top_k]:
        results.append(
            {
                "chunk_id": row.get("chunk_id", ""),
                "text": row.get("text", ""),
                "title": row.get("title", ""),
                "heading": row.get("heading", ""),
                "topic": row.get("topic", ""),
                "source_url": row.get("source_url", ""),
                "document_type": row.get("document_type", ""),
                "accessed_date": row.get("accessed_date", ""),
                "snippet": _snippet_for_row(str(row.get("text", "")), query_text),
            }
        )
    return results


def _query_chunks(query_embedding: list[float], top_k: int, where: dict[str, Any] | None = None) -> dict[str, Any]:
    from .vector_store import query_chunks

    return query_chunks(query_embedding=query_embedding, top_k=top_k, where=where)


def _semantic_retrieve(query_text: str, top_k: int, topic: str | None) -> list[dict[str, Any]]:
    if not config.semantic_retrieval_enabled():
        return []
    filters = {"topic": topic} if topic else None
    try:
        results = _query_chunks(
            query_embedding=embed_query(query_text),
            top_k=top_k,
            where=filters,
        )
    except Exception:
        return []
    if not results.get("ids") or not results["ids"][0]:
        return []
    rows: list[dict[str, Any]] = []
    for idx, chunk_id in enumerate(results["ids"][0]):
        metadata = results["metadatas"][0][idx]
        document = results["documents"][0][idx]
        rows.append(
            {
                "chunk_id": chunk_id,
                "text": document,
                "title": metadata.get("title", ""),
                "heading": metadata.get("heading", ""),
                "topic": metadata.get("topic", ""),
                "source_url": metadata.get("source_url", ""),
                "document_type": metadata.get("document_type", ""),
                "accessed_date": metadata.get("accessed_date", ""),
                "snippet": _snippet_for_row(str(document), query_text),
            }
        )
    return rows


def _merge_ranked_results(semantic_rows: list[dict[str, Any]], lexical_rows: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    if semantic_rows and not lexical_rows:
        return semantic_rows[:top_k]
    if lexical_rows and not semantic_rows:
        return lexical_rows[:top_k]
    combined_scores: dict[str, float] = {}
    row_lookup: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(semantic_rows, start=1):
        chunk_id = row["chunk_id"]
        row_lookup[chunk_id] = row
        combined_scores[chunk_id] = combined_scores.get(chunk_id, 0.0) + (1.0 / (index + 1))
    for index, row in enumerate(lexical_rows, start=1):
        chunk_id = row["chunk_id"]
        row_lookup.setdefault(chunk_id, row)
        combined_scores[chunk_id] = combined_scores.get(chunk_id, 0.0) + (0.8 / (index + 1))
    ranked_ids = sorted(combined_scores, key=lambda chunk_id: combined_scores[chunk_id], reverse=True)
    return [row_lookup[chunk_id] for chunk_id in ranked_ids[:top_k]]


def retrieve_policy_chunks(
    query_text: str,
    top_k: int = 5,
    topic: str | None = None,
) -> list[dict[str, Any]]:
    semantic_rows = _semantic_retrieve(query_text=query_text, top_k=top_k, topic=topic)
    lexical_rows = _lexical_retrieve(query_text=query_text, top_k=max(top_k * 2, 6), topic=topic)
    return _merge_ranked_results(semantic_rows=semantic_rows, lexical_rows=lexical_rows, top_k=top_k)


def build_policy_query(
    nta_name: str,
    district: str,
    needs_ell: bool,
    needs_special_ed: bool,
    wants_charter: bool,
    borough: str = "",
    grade_level: str = "",
    top_reasons: list[str] | None = None,
    tradeoffs: list[str] | None = None,
) -> str:
    focus = [f"NTA {nta_name}", f"District {district}", "elementary admissions", "K-5 school access"]
    if borough:
        focus.append(f"{borough} borough")
    if grade_level:
        focus.append(f"grade {grade_level}")
    if top_reasons:
        focus.append("strengths: " + "; ".join(top_reasons[:2]))
    if tradeoffs:
        focus.append("tradeoffs: " + "; ".join(tradeoffs[:2]))
    if needs_ell:
        focus.append("English Language Learners and language access")
    if needs_special_ed:
        focus.append("special education settings and supports")
    if wants_charter:
        focus.append("charter school admissions and lotteries")
    return "; ".join(focus)


def build_policy_comparison_query(
    left_nta_name: str,
    right_nta_name: str,
    left_district: str,
    right_district: str,
    preferences_summary: str,
) -> str:
    return "; ".join(
        [
            f"Compare {left_nta_name} and {right_nta_name}",
            f"Districts {left_district} and {right_district}",
            preferences_summary,
            "elementary admissions policy",
            "school access tradeoffs",
        ]
    )
