from __future__ import annotations

import json
from typing import Any

import requests

from . import config
from .retrieve import build_policy_comparison_query, build_policy_query, retrieve_policy_chunks
from .utils import ComparisonRecord, RecommendationRecord, UserPreferences, load_project_env


COMPONENT_COMPARISON_LABELS = {
    "affordability_score": "budget fit is stronger",
    "quality_score": "school-quality signals are stronger",
    "class_size_score": "class-size conditions look more favorable",
    "school_density_score": "nearby elementary options are denser",
    "commute_score": "school access looks easier from the area",
    "ell_support_score": "ELL context is stronger",
    "special_ed_support_score": "special-education context is stronger",
    "charter_access_score": "charter access is stronger",
}

EXPLANATION_SCHEMA = {
    "type": "object",
    "properties": {
        "grounded_summary": {"type": "string"},
        "policy_notes": {"type": "array", "items": {"type": "string"}},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"chunk_id": {"type": "string"}},
                "required": ["chunk_id"],
            },
        },
    },
    "required": ["grounded_summary", "policy_notes", "citations"],
}

COMPARISON_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "policy_watchouts": {"type": "array", "items": {"type": "string"}},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"chunk_id": {"type": "string"}},
                "required": ["chunk_id"],
            },
        },
    },
    "required": ["summary", "policy_watchouts", "citations"],
}


def _topic_sequence(preferences: UserPreferences) -> list[str]:
    topics = ["district_summaries", "school_quality"]
    if preferences.wants_charter_options:
        topics.append("charter")
    if preferences.needs_ell_support:
        topics.append("ell")
    if preferences.needs_special_education_support:
        topics.append("special_education")
    topics.append("diversity_in_admissions")
    return list(dict.fromkeys(topics))


def _openai_client() -> Any | None:
    load_project_env()
    if not config.openai_reasoning_enabled():
        return None
    api_key = config.get_openai_api_key()
    if not api_key:
        return None
    try:
        from openai import OpenAI
    except Exception:
        return None
    return OpenAI(api_key=api_key)


def _ollama_json_response(
    system_text: str,
    prompt_payload: dict[str, Any],
    schema: dict[str, Any],
) -> dict[str, Any]:
    response = requests.post(
        f"{config.get_ollama_base_url()}/chat",
        json={
            "model": config.get_ollama_reasoning_model(),
            "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": json.dumps(prompt_payload)},
            ],
            "format": schema,
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=(config.get_ollama_connect_timeout_seconds(), config.get_ollama_timeout_seconds()),
    )
    response.raise_for_status()
    payload = response.json()
    return _safe_json_object(str(payload.get("message", {}).get("content", "")))


def _strip_json_fences(value: str) -> str:
    cleaned = value.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    return cleaned.strip()


def _safe_json_object(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(_strip_json_fences(value))
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _normalize_string_list(value: Any, fallback: list[str], limit: int = 4) -> list[str]:
    if not isinstance(value, list):
        return fallback[:limit]
    cleaned: list[str] = []
    for item in value:
        text = str(item).strip()
        if not text:
            continue
        cleaned.append(text)
        if len(cleaned) == limit:
            break
    return cleaned or fallback[:limit]


def _citations_from_context(context_chunks: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    for chunk in context_chunks[:limit]:
        citations.append(
            {
                "chunk_id": chunk["chunk_id"],
                "title": chunk["title"],
                "source_url": chunk["source_url"],
                "topic": chunk["topic"],
                "snippet": chunk.get("snippet", ""),
            }
        )
    return citations


def _normalize_citations(value: Any, context_chunks: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    context_lookup = {chunk["chunk_id"]: chunk for chunk in context_chunks}
    if not isinstance(value, list):
        return _citations_from_context(context_chunks, limit=limit)
    citations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in value:
        chunk_id = ""
        if isinstance(item, dict):
            chunk_id = str(item.get("chunk_id") or item.get("id") or "").strip()
        else:
            chunk_id = str(item).strip()
        if not chunk_id or chunk_id not in context_lookup or chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunk = context_lookup[chunk_id]
        citations.append(
            {
                "chunk_id": chunk_id,
                "title": chunk["title"],
                "source_url": chunk["source_url"],
                "topic": chunk["topic"],
                "snippet": chunk.get("snippet", ""),
            }
        )
        if len(citations) == limit:
            break
    return citations or _citations_from_context(context_chunks, limit=limit)


def _preferences_summary(preferences: UserPreferences) -> str:
    parts = [
        f"budget ${preferences.monthly_budget:,.0f}",
        f"bedrooms {preferences.desired_bedrooms}",
        f"grade {preferences.grade_level}",
        f"max commute {preferences.max_commute_tolerance} minutes",
    ]
    if preferences.needs_ell_support:
        parts.append("ELL support matters")
    if preferences.needs_special_education_support:
        parts.append("special-education support matters")
    if preferences.wants_charter_options:
        parts.append("charter options requested")
    return "; ".join(parts)


def _prompt_context_rows(context_chunks: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chunk in context_chunks:
        snippet = str(chunk.get("snippet", "")).strip()
        source_text = snippet if len(snippet) >= 40 else str(chunk.get("text", "")).strip()
        rows.append(
            {
                "chunk_id": chunk["chunk_id"],
                "title": chunk["title"],
                "topic": chunk["topic"],
                "heading": chunk.get("heading", ""),
                "source_url": chunk["source_url"],
                "text": source_text[:max_chars],
            }
        )
    return rows


def _retrieve_context(preferences: UserPreferences, recommendation: RecommendationRecord) -> list[dict[str, Any]]:
    query = build_policy_query(
        nta_name=recommendation.nta_name,
        district=recommendation.primary_district,
        needs_ell=preferences.needs_ell_support,
        needs_special_ed=preferences.needs_special_education_support,
        wants_charter=preferences.wants_charter_options,
        borough=recommendation.borough,
        grade_level=preferences.grade_level,
        top_reasons=recommendation.top_reasons,
        tradeoffs=recommendation.tradeoffs,
    )
    collected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for topic in _topic_sequence(preferences):
        for row in retrieve_policy_chunks(query_text=query, top_k=config.RAG_TOPIC_TOP_K, topic=topic):
            if row["chunk_id"] in seen:
                continue
            seen.add(row["chunk_id"])
            collected.append(row)
            if len(collected) >= config.RAG_EXPLANATION_CONTEXT_LIMIT:
                return collected[: config.RAG_EXPLANATION_CONTEXT_LIMIT]
    return collected[: config.RAG_EXPLANATION_CONTEXT_LIMIT]


def _retrieve_comparison_context(
    preferences: UserPreferences,
    left: RecommendationRecord,
    right: RecommendationRecord,
) -> list[dict[str, Any]]:
    query = build_policy_comparison_query(
        left_nta_name=left.nta_name,
        right_nta_name=right.nta_name,
        left_district=left.primary_district,
        right_district=right.primary_district,
        preferences_summary=_preferences_summary(preferences),
    )
    collected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for topic in _topic_sequence(preferences):
        for row in retrieve_policy_chunks(query_text=query, top_k=config.RAG_TOPIC_TOP_K, topic=topic):
            if row["chunk_id"] in seen:
                continue
            seen.add(row["chunk_id"])
            collected.append(row)
            if len(collected) >= config.RAG_COMPARISON_CONTEXT_LIMIT:
                return collected[: config.RAG_COMPARISON_CONTEXT_LIMIT]
    return collected[: config.RAG_COMPARISON_CONTEXT_LIMIT]


def _fallback_explanation(
    recommendation: RecommendationRecord,
    context_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    policy_notes = []
    if recommendation.primary_district:
        policy_notes.append(
            f"District {recommendation.primary_district} policy and enrollment context should be checked against the official NYCPS district summaries."
        )
    if any(chunk["topic"] == "charter" for chunk in context_chunks):
        policy_notes.append("Charter access reflects available options, but admissions still depend on separate applications and lottery rules.")
    if any(chunk["topic"] == "ell" for chunk in context_chunks):
        policy_notes.append("ELL support should be confirmed school by school because language-access policy does not guarantee the same service model at every campus.")
    if any(chunk["topic"] == "special_education" for chunk in context_chunks):
        policy_notes.append("Special-education settings and supports vary by school, so exact services should be verified before relying on an area recommendation.")
    summary = (
        f"{recommendation.nta_name} remains a structured fit based on the scoring model. "
        "Official policy sources mainly add enrollment caveats and support-program context rather than changing the ranking."
    )
    return {
        "grounded_summary": summary,
        "policy_notes": policy_notes[:3],
        "citations": _citations_from_context(context_chunks),
    }


def _comparison_strengths(primary: RecommendationRecord, secondary: RecommendationRecord) -> list[str]:
    ranked = []
    for component, label in COMPONENT_COMPARISON_LABELS.items():
        difference = primary.component_scores.get(component, 0.0) - secondary.component_scores.get(component, 0.0)
        ranked.append((difference, label))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [label for difference, label in ranked if difference > 2.0][:3]


def _fallback_comparison(
    left: RecommendationRecord,
    right: RecommendationRecord,
    context_chunks: list[dict[str, Any]],
) -> ComparisonRecord:
    stronger = left if left.fit_score >= right.fit_score else right
    summary = (
        f"{stronger.nta_name} is the stronger overall fit for the current search. "
        "The difference comes from the structured scoring model, while the retrieved policy sources mostly clarify admission and support caveats."
    )
    policy_watchouts = [
        "Neither recommendation guarantees placement, zoning, or charter admission.",
    ]
    if any(chunk["topic"] == "diversity_in_admissions" for chunk in context_chunks):
        policy_watchouts.append("Some admissions pathways and priorities can vary by program, so final school-level rules still need to be checked.")
    if any(chunk["topic"] == "special_education" for chunk in context_chunks):
        policy_watchouts.append("Special-education settings still need school-level verification even when area-level indicators look strong.")
    return ComparisonRecord(
        left_nta_id=left.nta_id,
        right_nta_id=right.nta_id,
        left_nta_name=left.nta_name,
        right_nta_name=right.nta_name,
        summary=summary,
        left_strengths=_comparison_strengths(left, right),
        right_strengths=_comparison_strengths(right, left),
        policy_watchouts=policy_watchouts[:3],
        citations=_citations_from_context(context_chunks),
        retrieved_context=context_chunks,
        disclaimer=config.DISCLAIMER,
    )


def _openai_explanation(
    client: OpenAI,
    preferences: UserPreferences,
    recommendation: RecommendationRecord,
    context_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    prompt = {
        "user_preferences": preferences.as_dict(),
        "recommendation": {
            "nta_name": recommendation.nta_name,
            "borough": recommendation.borough,
            "district": recommendation.primary_district,
            "fit_score": recommendation.fit_score,
            "top_reasons": recommendation.top_reasons,
            "tradeoffs": recommendation.tradeoffs,
            "caveats": recommendation.caveats,
        },
        "retrieved_context": _prompt_context_rows(context_chunks, max_chars=config.RAG_PROMPT_CHARS),
        "instructions": [
            "Do not change ranking, fit scores, or deterministic top reasons/tradeoffs.",
            "Write only a short grounded_summary plus policy_notes and citations.",
            "Use only chunk_ids from retrieved_context in citations.",
            "Return valid JSON only.",
        ],
    }
    system_text = (
        "You explain NYC school-access recommendations using only retrieved public-policy context. "
        "You do not rank or rescore areas. Output JSON only."
    )
    response = client.responses.create(
        model=config.get_reasoning_model(),
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": system_text,
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": json.dumps(prompt)}],
            },
        ],
    )
    return _safe_json_object(response.output_text)


def _ollama_explanation(
    preferences: UserPreferences,
    recommendation: RecommendationRecord,
    context_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    prompt = {
        "user_preferences": preferences.as_dict(),
        "recommendation": {
            "nta_name": recommendation.nta_name,
            "borough": recommendation.borough,
            "district": recommendation.primary_district,
            "fit_score": recommendation.fit_score,
            "top_reasons": recommendation.top_reasons,
            "tradeoffs": recommendation.tradeoffs,
            "caveats": recommendation.caveats,
        },
        "retrieved_context": _prompt_context_rows(context_chunks, max_chars=config.RAG_PROMPT_CHARS),
        "instructions": [
            "Do not change ranking, fit scores, or deterministic top reasons/tradeoffs.",
            "Write only a short grounded_summary plus policy_notes and citations.",
            "Use only chunk_ids from retrieved_context in citations.",
            f"Return JSON that matches this schema exactly: {json.dumps(EXPLANATION_SCHEMA)}",
        ],
    }
    return _ollama_json_response(
        system_text=(
            "You explain NYC school-access recommendations using only retrieved public-policy context. "
            "You do not rank or rescore areas. Output valid JSON only."
        ),
        prompt_payload=prompt,
        schema=EXPLANATION_SCHEMA,
    )


def _openai_comparison(
    client: OpenAI,
    preferences: UserPreferences,
    left: RecommendationRecord,
    right: RecommendationRecord,
    context_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    prompt = {
        "user_preferences": preferences.as_dict(),
        "left_area": {
            "nta_name": left.nta_name,
            "fit_score": left.fit_score,
            "component_scores": left.component_scores,
            "top_reasons": left.top_reasons,
            "tradeoffs": left.tradeoffs,
        },
        "right_area": {
            "nta_name": right.nta_name,
            "fit_score": right.fit_score,
            "component_scores": right.component_scores,
            "top_reasons": right.top_reasons,
            "tradeoffs": right.tradeoffs,
        },
        "retrieved_context": _prompt_context_rows(context_chunks, max_chars=config.RAG_COMPARISON_PROMPT_CHARS),
        "instructions": [
            "Do not change the underlying ranking or invent numeric evidence.",
            "Summarize how the policy context affects comparison between these two areas.",
            "Return JSON with summary, policy_watchouts, citations.",
        ],
    }
    system_text = (
        "You compare two NYC school-access recommendations using structured scores and retrieved policy context. "
        "You do not rerank or invent facts. Output JSON only."
    )
    response = client.responses.create(
        model=config.get_reasoning_model(),
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": system_text,
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": json.dumps(prompt)}],
            },
        ],
    )
    return _safe_json_object(response.output_text)


def _ollama_comparison(
    preferences: UserPreferences,
    left: RecommendationRecord,
    right: RecommendationRecord,
    context_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    prompt = {
        "user_preferences": preferences.as_dict(),
        "left_area": {
            "nta_name": left.nta_name,
            "fit_score": left.fit_score,
            "component_scores": left.component_scores,
            "top_reasons": left.top_reasons,
            "tradeoffs": left.tradeoffs,
        },
        "right_area": {
            "nta_name": right.nta_name,
            "fit_score": right.fit_score,
            "component_scores": right.component_scores,
            "top_reasons": right.top_reasons,
            "tradeoffs": right.tradeoffs,
        },
        "retrieved_context": _prompt_context_rows(context_chunks, max_chars=config.RAG_COMPARISON_PROMPT_CHARS),
        "instructions": [
            "Do not change the underlying ranking or invent numeric evidence.",
            "Summarize how the policy context affects comparison between these two areas.",
            f"Return JSON that matches this schema exactly: {json.dumps(COMPARISON_SCHEMA)}",
        ],
    }
    return _ollama_json_response(
        system_text=(
            "You compare two NYC school-access recommendations using structured scores and retrieved policy context. "
            "You do not rerank or invent facts. Output valid JSON only."
        ),
        prompt_payload=prompt,
        schema=COMPARISON_SCHEMA,
    )


def _explanation_payload(
    preferences: UserPreferences,
    recommendation: RecommendationRecord,
    context_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    provider = config.get_reasoning_provider()
    if provider == "openai":
        client = _openai_client()
        if client:
            return _openai_explanation(client, preferences, recommendation, context_chunks)
        return {}
    if provider == "ollama":
        return _ollama_explanation(preferences, recommendation, context_chunks)
    return {}


def _comparison_payload(
    preferences: UserPreferences,
    left: RecommendationRecord,
    right: RecommendationRecord,
    context_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    provider = config.get_reasoning_provider()
    if provider == "openai":
        client = _openai_client()
        if client:
            return _openai_comparison(client, preferences, left, right, context_chunks)
        return {}
    if provider == "ollama":
        return _ollama_comparison(preferences, left, right, context_chunks)
    return {}


def _normalize_explanation_payload(
    payload: dict[str, Any],
    recommendation: RecommendationRecord,
    context_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    fallback = _fallback_explanation(recommendation, context_chunks)
    summary = str(payload.get("grounded_summary", "")).strip() or fallback["grounded_summary"]
    policy_notes = _normalize_string_list(payload.get("policy_notes"), fallback["policy_notes"], limit=3)
    citations = _normalize_citations(payload.get("citations"), context_chunks, limit=5)
    return {
        "grounded_summary": summary,
        "policy_notes": policy_notes,
        "citations": citations,
    }


def _normalize_comparison_payload(
    payload: dict[str, Any],
    fallback: ComparisonRecord,
    context_chunks: list[dict[str, Any]],
) -> ComparisonRecord:
    summary = str(payload.get("summary", "")).strip() or fallback.summary
    policy_watchouts = _normalize_string_list(payload.get("policy_watchouts"), fallback.policy_watchouts, limit=3)
    citations = _normalize_citations(payload.get("citations"), context_chunks, limit=5)
    fallback.summary = summary
    fallback.policy_watchouts = policy_watchouts
    fallback.citations = citations
    return fallback


def generate_grounded_explanation(
    preferences: UserPreferences,
    recommendation: RecommendationRecord,
) -> RecommendationRecord:
    context_chunks = _retrieve_context(preferences, recommendation)
    recommendation.retrieved_context = context_chunks
    explanation = _fallback_explanation(recommendation, context_chunks)
    if context_chunks:
        try:
            llm_payload = _explanation_payload(preferences, recommendation, context_chunks)
            if llm_payload:
                explanation = _normalize_explanation_payload(llm_payload, recommendation, context_chunks)
        except Exception:
            explanation = _fallback_explanation(recommendation, context_chunks)
    recommendation.grounded_summary = explanation.get("grounded_summary", "")
    recommendation.policy_notes = explanation.get("policy_notes", [])
    recommendation.citations = explanation.get("citations", [])
    recommendation.disclaimer = config.DISCLAIMER
    return recommendation


def generate_grounded_explanations(
    preferences: UserPreferences,
    recommendations: list[RecommendationRecord],
) -> list[RecommendationRecord]:
    return [generate_grounded_explanation(preferences, recommendation) for recommendation in recommendations]


def compare_grounded_recommendations(
    preferences: UserPreferences,
    left: RecommendationRecord,
    right: RecommendationRecord,
) -> ComparisonRecord:
    context_chunks = _retrieve_comparison_context(preferences, left, right)
    fallback = _fallback_comparison(left, right, context_chunks)
    if context_chunks:
        try:
            llm_payload = _comparison_payload(preferences, left, right, context_chunks)
            if llm_payload:
                fallback = _normalize_comparison_payload(llm_payload, fallback, context_chunks)
        except Exception:
            pass
    fallback.retrieved_context = context_chunks
    fallback.disclaimer = config.DISCLAIMER
    return fallback
