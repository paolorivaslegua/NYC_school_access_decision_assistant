from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

try:
    from . import config
    from .chunking import chunk_policy_documents
    from .embeddings import embed_texts
    from .explain import generate_grounded_explanations
    from .ingest_policy import build_policy_corpus
    from .ingest_structured import build_structured_artifacts
    from .recommend import generate_recommendations, recommendations_to_frame
    from .utils import UserPreferences, current_iso_timestamp, ensure_columns, file_metadata, write_json_file, write_json_lines
    from .vector_store import collection_name, upsert_chunks
except ImportError:  # pragma: no cover
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    import src.config as config
    from src.chunking import chunk_policy_documents
    from src.embeddings import embed_texts
    from src.explain import generate_grounded_explanations
    from src.ingest_policy import build_policy_corpus
    from src.ingest_structured import build_structured_artifacts
    from src.recommend import generate_recommendations, recommendations_to_frame
    from src.utils import UserPreferences, current_iso_timestamp, ensure_columns, file_metadata, write_json_file, write_json_lines
    from src.vector_store import collection_name, upsert_chunks


STRUCTURED_SOURCE_SPECS = [
    ("nta_geojson", config.NTA_GEOJSON_PATH, config.SOURCES["nta_geojson_url"]),
    ("nta_demographics", config.NTA_DEMOGRAPHICS_PATH, config.SOURCES["nta_demographics_url"]),
    ("school_districts_geojson", config.SCHOOL_DISTRICTS_GEOJSON_PATH, config.SOURCES["school_districts_url"]),
    ("school_locations", config.SCHOOL_LOCATIONS_PATH, config.SOURCES["school_locations_url"]),
    ("school_points", config.SCHOOL_POINTS_PATH, config.SOURCES["school_points_url"]),
    ("test_results_school", config.TEST_RESULTS_PATH, config.SOURCES["test_results_page"]),
    ("attendance_school", config.ATTENDANCE_PATH, config.SOURCES["attendance_page"]),
    ("school_quality", config.SCHOOL_QUALITY_PATH, config.SOURCES["school_quality_page"]),
    ("demographic_snapshot", config.DEMOGRAPHICS_PATH, config.SOURCES["demographic_snapshot_page"]),
    ("class_size", config.CLASS_SIZE_PATH, config.SOURCES["class_size_excel_url"]),
    ("district_summary_index", config.DISTRICT_SUMMARY_INDEX_PATH, config.SOURCES["district_summaries_page"]),
]


def _latest_timestamp(values: list[str]) -> str | None:
    cleaned = [value for value in values if value]
    return max(cleaned) if cleaned else None


def _artifact_summary(df: pd.DataFrame, required_columns: list[str], source_timestamp_column: str | None = None) -> dict[str, object]:
    ensure_columns(df, required_columns, "artifact")
    timestamps: list[str] = []
    if source_timestamp_column and source_timestamp_column in df.columns:
        timestamps = [str(value) for value in df[source_timestamp_column].dropna().astype(str).tolist()]
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "source_timestamp": _latest_timestamp(timestamps),
    }


def _build_source_manifest(
    structured,
    policy_documents: list[dict[str, object]],
    chunks: list[dict[str, object]],
    vector_store_ready: bool,
    semantic_retrieval_error: str = "",
) -> dict[str, object]:
    school_master_summary = _artifact_summary(
        structured.school_master,
        required_columns=[
            "dbn",
            "school_name",
            "borough",
            "district",
            "quality_features",
            "class_size_features",
            "ell_features",
            "special_ed_features",
        ],
        source_timestamp_column="source_timestamp",
    )
    district_context_summary = _artifact_summary(
        structured.district_context,
        required_columns=[
            "district",
            "district_school_count",
            "district_summary_url",
            "data_as_of",
        ],
        source_timestamp_column="data_as_of",
    )
    area_grade_summary = _artifact_summary(
        structured.area_grade_table,
        required_columns=[
            "nta_id",
            "grade_level",
            "example_schools",
            "quality_score",
            "class_size_score",
            "school_density_score",
        ],
        source_timestamp_column="source_timestamp",
    )
    policy_accessed_dates = [str(document.get("accessed_date", "")) for document in policy_documents]
    manifest = {
        "generated_at": current_iso_timestamp(),
        "openai_available": bool(config.get_openai_api_key()),
        "openai_reasoning_enabled": config.openai_reasoning_enabled(),
        "reasoning_provider": config.get_reasoning_provider(),
        "reasoning_model": config.get_active_reasoning_model(),
        "embedding_provider": config.get_embedding_provider(),
        "embedding_model": config.get_active_embedding_model(),
        "vector_store_ready": vector_store_ready,
        "vector_store_collection": collection_name(),
        "semantic_retrieval_error": semantic_retrieval_error,
        "structured_sources": [
            {
                "name": name,
                "source_url": source_url,
                **file_metadata(path),
            }
            for name, path, source_url in STRUCTURED_SOURCE_SPECS
        ],
        "structured_outputs": {
            "school_master": school_master_summary,
            "district_context": district_context_summary,
            "area_grade_table": area_grade_summary,
        },
        "policy_corpus": {
            "document_count": len(policy_documents),
            "chunk_count": len(chunks),
            "topics": sorted({str(document.get("topic", "")) for document in policy_documents if document.get("topic")}),
            "latest_accessed_date": _latest_timestamp(policy_accessed_dates),
            "documents": [
                {
                    "title": str(document.get("title", "")),
                    "topic": str(document.get("topic", "")),
                    "source_url": str(document.get("url", "")),
                    "accessed_date": str(document.get("accessed_date", "")),
                    "section_count": len(document.get("sections", [])) if isinstance(document.get("sections"), list) else 0,
                }
                for document in policy_documents
            ],
            "chunk_file": file_metadata(config.POLICY_CHUNKS_PATH),
        },
    }
    return manifest


def _save_figures(area_grade_table: pd.DataFrame, school_master: pd.DataFrame) -> None:
    area_view = area_grade_table[area_grade_table["grade_level"] == "3"].copy()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        area_view["overall_median_gross_rent"],
        area_view["quality_score"],
        alpha=0.55,
        color="#0f766e",
    )
    ax.set_title("Affordability Proxy vs School Quality")
    ax.set_xlabel("Median Gross Rent Proxy")
    ax.set_ylabel("Quality Score")
    fig.tight_layout()
    fig.savefig(config.AFFORDABILITY_QUALITY_PATH, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    school_master["borough"].value_counts().sort_values(ascending=False).plot(kind="bar", ax=ax, color="#1d4ed8")
    ax.set_title("School Distribution by Borough")
    ax.set_xlabel("Borough")
    ax.set_ylabel("School Count")
    fig.tight_layout()
    fig.savefig(config.SCHOOL_DISTRIBUTION_PATH, dpi=180)
    plt.close(fig)

    support_by_borough = (
        school_master.groupby("borough", as_index=False)
        .agg(
            ell_support_raw=("ell_support_raw", "mean"),
            special_ed_support_raw=("special_ed_support_raw", "mean"),
        )
        .melt(id_vars="borough", var_name="metric", value_name="value")
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    for metric, subset in support_by_borough.groupby("metric"):
        ax.bar(
            subset["borough"] + f" ({metric.replace('_raw', '')})",
            subset["value"],
            label=metric.replace("_raw", "").replace("_", " ").title(),
        )
    ax.set_title("Support Indicators by Borough")
    ax.set_ylabel("Average Indicator")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(config.SUPPORT_INDICATORS_PATH, dpi=180)
    plt.close(fig)


def _sample_preferences() -> UserPreferences:
    return UserPreferences(
        monthly_budget=3200.0,
        desired_bedrooms="2 BR",
        preferred_boroughs=["Brooklyn", "Queens"],
        max_commute_tolerance=30,
        grade_level="3",
        prioritize_school_quality=True,
        prioritize_small_class_size=False,
        needs_ell_support=False,
        needs_special_education_support=False,
        wants_charter_options=True,
    )


def run_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    os.environ.setdefault("MPLCONFIGDIR", str(config.MPL_CONFIG_DIR))
    config.ensure_directories()
    structured = build_structured_artifacts(refresh=refresh)
    policy_documents = build_policy_corpus(refresh=refresh)
    chunks = chunk_policy_documents(policy_documents)
    write_json_lines(config.POLICY_CHUNKS_PATH, chunks)

    vector_store_ready = False
    semantic_retrieval_error = ""
    if chunks and config.semantic_retrieval_enabled():
        try:
            embeddings = embed_texts([chunk["text"] for chunk in chunks])
            upsert_chunks(chunks=chunks, embeddings=embeddings, reset=refresh)
            vector_store_ready = True
        except Exception as exc:
            semantic_retrieval_error = f"{type(exc).__name__}: {exc}"
    elif chunks:
        semantic_retrieval_error = "Semantic retrieval is disabled by configuration."

    preferences = _sample_preferences()
    recommendations = generate_recommendations(preferences, area_grade_table=structured.area_grade_table)
    if recommendations:
        recommendations = generate_grounded_explanations(preferences, recommendations)
    recommendations_df = recommendations_to_frame(recommendations)
    recommendations_df.to_csv(config.RECOMMENDATION_OUTPUT_PATH, index=False)

    scored_distribution = structured.area_grade_table[structured.area_grade_table["grade_level"] == preferences.grade_level].copy()
    if not scored_distribution.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        scored_distribution["quality_score"].hist(ax=ax, color="#9f1239", bins=25)
        ax.set_title("Ranking Distribution")
        ax.set_xlabel("Quality Score")
        ax.set_ylabel("NTA-grade rows")
        fig.tight_layout()
        fig.savefig(config.AREA_SCORE_DISTRIBUTION_PATH, dpi=180)
        plt.close(fig)

    _save_figures(structured.area_grade_table, structured.school_master)
    source_manifest = _build_source_manifest(
        structured=structured,
        policy_documents=policy_documents,
        chunks=chunks,
        vector_store_ready=vector_store_ready,
        semantic_retrieval_error=semantic_retrieval_error,
    )
    write_json_file(config.SOURCE_MANIFEST_PATH, source_manifest)

    evaluation_rows = [
        {
            "query_profile": preferences.as_dict(),
            "vector_store_ready": vector_store_ready,
            "recommendation_count": len(recommendations),
        }
    ]
    write_json_lines(config.POLICY_EVALUATION_PATH, evaluation_rows)
    return {
        "school_master": structured.school_master,
        "district_context": structured.district_context,
        "area_grade_table": structured.area_grade_table,
        "recommendations": recommendations_df,
    }


def main() -> None:
    artifacts = run_all(refresh=False)
    print("NYC School Access Decision Assistant Summary")
    print(f"School master rows: {len(artifacts['school_master'])}")
    print(f"Area-grade rows: {len(artifacts['area_grade_table'])}")
    print(f"Recommendation rows: {len(artifacts['recommendations'])}")


if __name__ == "__main__":
    main()
