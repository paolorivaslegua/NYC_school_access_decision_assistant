from __future__ import annotations

from typing import Any

from .utils import current_iso_timestamp, safe_json_dumps, slugify


def _split_paragraphs(text: str) -> list[str]:
    lines = [line.strip() for line in text.replace("\r", "\n").split("\n")]
    blocks: list[str] = []
    current: list[str] = []
    for line in lines:
        if not line:
            if current:
                blocks.append(" ".join(current).strip())
                current = []
            continue
        current.append(line)
    if current:
        blocks.append(" ".join(current).strip())
    return [block for block in blocks if block]


def _document_blocks(document: dict[str, Any]) -> list[dict[str, str]]:
    sections = document.get("sections")
    if isinstance(sections, list) and sections:
        blocks: list[dict[str, str]] = []
        for section in sections:
            heading = str(section.get("heading") or document["title"]).strip()
            text = str(section.get("text") or "").strip()
            if not text:
                continue
            blocks.append({"heading": heading, "text": text})
        if blocks:
            return blocks
    fallback_blocks = _split_paragraphs(document.get("content", ""))
    return [{"heading": document["title"], "text": block} for block in fallback_blocks]


def _coalesce_chunks(blocks: list[str], chunk_size: int, overlap_blocks: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    window: list[str] = []
    for block in blocks:
        candidate = f"{current}\n\n{block}".strip() if current else block
        if len(candidate) <= chunk_size:
            current = candidate
            window.append(block)
            continue
        if current:
            chunks.append(current)
            overlap = window[-overlap_blocks:] if overlap_blocks else []
            window = overlap + [block]
            current = "\n\n".join(window).strip()
        else:
            chunks.append(block)
            current = ""
            window = []
    if current:
        chunks.append(current)
    return chunks


def chunk_policy_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = 1600,
    overlap_blocks: int = 1,
) -> list[dict[str, Any]]:
    chunk_records: list[dict[str, Any]] = []
    for document in documents:
        block_rows = _document_blocks(document)
        blocks = [f"{row['heading']}\n{row['text']}" for row in block_rows]
        if not blocks:
            continue
        chunks = _coalesce_chunks(blocks, chunk_size=chunk_size, overlap_blocks=overlap_blocks)
        for index, chunk in enumerate(chunks, start=1):
            first_heading = chunk.split("\n", 1)[0].strip()
            chunk_records.append(
                {
                    "chunk_id": f"{slugify(document['title'])}_{index}",
                    "title": document["title"],
                    "topic": document["topic"],
                    "source_url": document["url"],
                    "document_type": document.get("document_type", "html"),
                    "accessed_date": document.get("accessed_date", current_iso_timestamp()),
                    "heading": first_heading,
                    "text": chunk,
                    "metadata_json": safe_json_dumps(
                        {
                            "title": document["title"],
                            "topic": document["topic"],
                            "source_url": document["url"],
                            "document_type": document.get("document_type", "html"),
                            "heading": first_heading,
                        }
                    ),
                }
            )
    return chunk_records
