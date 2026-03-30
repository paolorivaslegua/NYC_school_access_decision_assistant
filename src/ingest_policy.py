from __future__ import annotations

from typing import Any

import requests
from bs4 import BeautifulSoup

from . import config
from .utils import current_iso_timestamp, read_json_lines, write_json_lines


def _clean_text(value: str) -> str:
    return " ".join(part.strip() for part in value.split() if part.strip())


def _html_to_sections(html: str, title: str) -> list[dict[str, str]]:
    soup = BeautifulSoup(html, "lxml")
    for unwanted in soup(["script", "style", "noscript"]):
        unwanted.extract()
    root = soup.body or soup
    sections: list[dict[str, str]] = []
    current_heading = title
    for node in root.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = _clean_text(node.get_text(" ", strip=True))
        if len(text) < 3:
            continue
        if node.name in {"h1", "h2", "h3", "h4"}:
            current_heading = text
            continue
        sections.append({"heading": current_heading, "text": text})
    if sections:
        return sections
    fallback_text = _clean_text(root.get_text("\n", strip=True))
    if not fallback_text:
        return []
    return [{"heading": title, "text": fallback_text}]


def _sections_to_text(sections: list[dict[str, str]]) -> str:
    blocks = [f"## {section['heading']}\n{section['text']}" for section in sections if section.get("text")]
    return "\n\n".join(blocks)


def _legacy_sections_from_content(content: str, title: str) -> list[dict[str, str]]:
    blocks = [block.strip() for block in content.replace("\r", "\n").split("\n\n") if block.strip()]
    if not blocks:
        cleaned = _clean_text(content)
        return [{"heading": title, "text": cleaned}] if cleaned else []
    return [{"heading": title, "text": _clean_text(block)} for block in blocks if _clean_text(block)]


def _normalize_cached_documents(documents: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    normalized: list[dict[str, Any]] = []
    changed = False
    for document in documents:
        doc = dict(document)
        sections = doc.get("sections")
        if not isinstance(sections, list) or not sections:
            sections = _legacy_sections_from_content(str(doc.get("content", "")), str(doc.get("title", "Document")))
            doc["sections"] = sections
            doc["content"] = _sections_to_text(sections)
            changed = True
        normalized.append(doc)
    return normalized, changed


def build_policy_corpus(refresh: bool = False) -> list[dict[str, Any]]:
    config.ensure_directories()
    if config.POLICY_CORPUS_PATH.exists() and not refresh:
        cached = read_json_lines(config.POLICY_CORPUS_PATH)
        normalized, changed = _normalize_cached_documents(cached)
        if changed:
            write_json_lines(config.POLICY_CORPUS_PATH, normalized)
        return normalized

    documents: list[dict[str, Any]] = []
    for document in config.POLICY_DOCUMENTS:
        response = requests.get(document["url"], timeout=60, headers={"User-Agent": "nyc-school-access-assistant/1.0"})
        response.raise_for_status()
        sections = _html_to_sections(response.text, document["title"])
        documents.append(
            {
                "title": document["title"],
                "topic": document["topic"],
                "document_type": document["document_type"],
                "url": document["url"],
                "accessed_date": current_iso_timestamp(),
                "sections": sections,
                "content": _sections_to_text(sections),
            }
        )

    write_json_lines(config.POLICY_CORPUS_PATH, documents)
    return documents
