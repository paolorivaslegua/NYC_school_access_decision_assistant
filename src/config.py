from __future__ import annotations

import os
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
POLICY_DIR = DATA_DIR / "policy_corpus"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
EVALUATIONS_DIR = OUTPUTS_DIR / "evaluations"
CACHE_DIR = BASE_DIR / ".cache"
CHROMA_DIR = PROCESSED_DIR / "chroma"
MPL_CONFIG_DIR = CACHE_DIR / "matplotlib"

NTA_GEOJSON_PATH = RAW_DIR / "nyc_nta_2020.geojson"
NTA_DEMOGRAPHICS_PATH = RAW_DIR / "nta_demographics.csv"
SCHOOL_DISTRICTS_GEOJSON_PATH = RAW_DIR / "school_districts.geojson"
SCHOOL_LOCATIONS_PATH = RAW_DIR / "school_locations.csv"
SCHOOL_POINTS_PATH = RAW_DIR / "school_points.geojson"
TEST_RESULTS_PATH = RAW_DIR / "test_results_school.xlsx"
ATTENDANCE_PATH = RAW_DIR / "attendance_school.xlsx"
SCHOOL_QUALITY_PATH = RAW_DIR / "school_quality_elementary_middle.xlsx"
DEMOGRAPHICS_PATH = RAW_DIR / "demographic_snapshot_school.xlsx"
CLASS_SIZE_PATH = RAW_DIR / "class_size_school.xlsx"
DISTRICT_SUMMARY_INDEX_PATH = RAW_DIR / "district_data_summaries.html"
POLICY_CORPUS_PATH = POLICY_DIR / "policy_documents.jsonl"
POLICY_CHUNKS_PATH = POLICY_DIR / "policy_chunks.jsonl"
SOURCE_MANIFEST_PATH = EVALUATIONS_DIR / "source_manifest.json"

SCHOOL_MASTER_PATH = PROCESSED_DIR / "school_master.csv"
DISTRICT_CONTEXT_PATH = PROCESSED_DIR / "district_context.csv"
AREA_GRADE_PATH = PROCESSED_DIR / "area_grade_table.csv"
POLICY_EVALUATION_PATH = EVALUATIONS_DIR / "policy_retrieval_samples.json"
RECOMMENDATION_OUTPUT_PATH = TABLES_DIR / "sample_recommendations.csv"
AREA_SCORE_DISTRIBUTION_PATH = FIGURES_DIR / "ranking_distribution.png"
AFFORDABILITY_QUALITY_PATH = FIGURES_DIR / "affordability_vs_quality.png"
SCHOOL_DISTRIBUTION_PATH = FIGURES_DIR / "school_distribution_by_borough.png"
SUPPORT_INDICATORS_PATH = FIGURES_DIR / "support_indicators.png"

GRADE_ORDER = ["K", "1", "2", "3", "4", "5"]
BEDROOM_OPTIONS = ["1 BR", "2 BR", "3+ BR"]
DEFAULT_TOP_N = 5
DEFAULT_COMMUTE_MINUTES = 25
PROXY_MINUTES_PER_MILE = 12.0
ACCESS_RADIUS_MILES = 2.5
TOP_NEAREST_SCHOOLS = 3
TOP_EXAMPLE_SCHOOLS = 3
FRESHNESS_WARNING_DAYS = 21
FRESHNESS_STALE_DAYS = 45
RAG_TOPIC_TOP_K = 1
RAG_EXPLANATION_CONTEXT_LIMIT = 4
RAG_COMPARISON_CONTEXT_LIMIT = 4
RAG_PROMPT_CHARS = 650
RAG_COMPARISON_PROMPT_CHARS = 500

BASE_WEIGHTS = {
    "affordability_score": 0.28,
    "quality_score": 0.22,
    "class_size_score": 0.12,
    "school_density_score": 0.12,
    "commute_score": 0.10,
    "ell_support_score": 0.07,
    "special_ed_support_score": 0.07,
    "charter_access_score": 0.02,
}

PREFERENCE_MULTIPLIERS = {
    "prioritize_school_quality": {"quality_score": 1.5},
    "prioritize_small_class_size": {"class_size_score": 1.5},
    "needs_ell_support": {"ell_support_score": 2.0},
    "needs_special_education_support": {"special_ed_support_score": 2.0},
    "wants_charter_options": {"charter_access_score": 3.0},
    "avoids_charter_options": {"charter_access_score": 0.25},
}

BOROUGH_FIPS = {
    "Bronx": "005",
    "Brooklyn": "047",
    "Manhattan": "061",
    "Queens": "081",
    "Staten Island": "085",
}

COUNTY_TO_BOROUGH = {
    "Bronx County": "Bronx",
    "Kings County": "Brooklyn",
    "New York County": "Manhattan",
    "Queens County": "Queens",
    "Richmond County": "Staten Island",
}

SOURCES = {
    "nta_geojson_url": "https://data.cityofnewyork.us/api/geospatial/9nt8-h7nd?method=export&format=GeoJSON",
    "nta_demographics_url": "https://data.cityofnewyork.us/resource/rnsn-acs2.csv?$limit=50000",
    "school_districts_url": "https://data.cityofnewyork.us/api/geospatial/8ugf-3d8u?method=export&format=GeoJSON",
    "school_locations_url": "https://data.cityofnewyork.us/resource/wg9x-4ke6.csv?$limit=1000000",
    "school_points_url": "https://data.cityofnewyork.us/resource/a3nt-yts4.geojson?$limit=1000000",
    "test_results_page": "https://infohub.nyced.org/reports-and-policies/citywide-information-and-data/test-results",
    "attendance_page": "https://infohub.nyced.org/reports/students-and-schools/school-quality/information-and-data-overview/end-of-year-attendance-and-chronic-absenteeism-data",
    "school_quality_page": "https://infohub.nyced.org/reports/students-and-schools/school-quality/school-quality-reports-and-resources/school-quality-reports-citywide-results",
    "demographic_snapshot_page": "https://infohub.nyced.org/reports-and-policies/citywide-information-and-data/information-and-data-overview",
    "demographic_snapshot_excel_url": "https://infohub.nyced.org/docs/default-source/default-document-library/demographic-snapshot-2020-21-to-2024-25-public.xlsx",
    "class_size_excel_url": "https://infohub.nyced.org/docs/default-source/default-document-library/february2019_avg_classsize_school.xlsx",
    "district_summaries_page": "https://www.schools.nyc.gov/school-life/space-and-facilities/district-planning/2025-2026-data-summaries",
    "census_b25031_url": "https://api.census.gov/data/2023/acs/acs5?get=NAME,group(B25031)&for=county:*&in=state:36",
    "census_b25064_url": "https://api.census.gov/data/2023/acs/acs5?get=NAME,B25064_001E&for=county:*&in=state:36",
}

POLICY_DOCUMENTS = [
    {
        "title": "District Data Summaries",
        "topic": "district_summaries",
        "document_type": "html",
        "url": "https://www.schools.nyc.gov/school-life/space-and-facilities/district-planning/2025-2026-data-summaries",
    },
    {
        "title": "School Quality Reports and Resources",
        "topic": "school_quality",
        "document_type": "html",
        "url": "https://infohub.nyced.org/reports/students-and-schools/school-quality/school-quality-reports-and-resources",
    },
    {
        "title": "School Quality Reports Citywide Results",
        "topic": "school_quality",
        "document_type": "html",
        "url": "https://infohub.nyced.org/reports/students-and-schools/school-quality/school-quality-reports-and-resources/school-quality-reports-citywide-results",
    },
    {
        "title": "Diversity in Admissions",
        "topic": "diversity_in_admissions",
        "document_type": "html",
        "url": "https://www.schools.nyc.gov/enrollment/enrollment-help/meeting-student-needs/diversity-in-admissions",
    },
    {
        "title": "Learn About Charter Schools",
        "topic": "charter",
        "document_type": "html",
        "url": "https://www.schools.nyc.gov/enrollment/enroll-in-charter-schools/learn-about-charter-schools",
    },
    {
        "title": "How to Enroll in Charter Schools",
        "topic": "charter",
        "document_type": "html",
        "url": "https://www.schools.nyc.gov/enrollment/enroll-in-charter-schools/how-to-enroll-in-charter-schools",
    },
    {
        "title": "English Language Learners",
        "topic": "ell",
        "document_type": "html",
        "url": "https://www.schools.nyc.gov/learning/multilingual-learners/english-language-learners",
    },
    {
        "title": "Language Access Policy",
        "topic": "ell",
        "document_type": "html",
        "url": "https://www.schools.nyc.gov/about-us/policies/language-access-policy",
    },
    {
        "title": "Special Education School Settings",
        "topic": "special_education",
        "document_type": "html",
        "url": "https://www.schools.nyc.gov/learning/special-education/school-settings",
    },
    {
        "title": "Specialized Programs and Supports",
        "topic": "special_education",
        "document_type": "html",
        "url": "https://www.schools.nyc.gov/learning/special-education/school-settings/specialized-programs",
    },
]

DISCLAIMER = (
    "This tool recommends NTAs as analysis proxies. It does not guarantee zoning, "
    "admissions, charter lottery outcomes, services, or school placement. Families "
    "should verify address-specific enrollment and support details with NYC Public Schools."
)


def ensure_directories() -> None:
    for path in (
        RAW_DIR,
        PROCESSED_DIR,
        POLICY_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        EVALUATIONS_DIR,
        CACHE_DIR,
        CHROMA_DIR,
        MPL_CONFIG_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def get_openai_api_key() -> str | None:
    value = _config_value("OPENAI_API_KEY")
    return str(value).strip() if value is not None and str(value).strip() else None


def _env_bool(name: str, default: bool = False) -> bool:
    value = _config_value(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _streamlit_secret(name: str) -> str | None:
    try:
        import streamlit as st

        if name in st.secrets:
            value = st.secrets[name]
            return str(value)
    except Exception:
        return None
    return None


def _config_value(name: str, default: str | None = None) -> str | None:
    env_value = os.getenv(name)
    if env_value is not None:
        return env_value
    secret_value = _streamlit_secret(name)
    if secret_value is not None:
        return secret_value
    return default


def get_embedding_provider() -> str:
    return str(_config_value("EMBEDDING_PROVIDER", "local")).strip().lower()


def get_reasoning_provider() -> str:
    return str(_config_value("REASONING_PROVIDER", "deterministic")).strip().lower()


def get_local_embedding_model() -> str:
    return str(_config_value("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")).strip()


def get_local_embedding_cache_dir() -> Path:
    model_slug = get_local_embedding_model().replace("/", "_")
    return CACHE_DIR / "onnx_models" / model_slug


def get_reasoning_model() -> str:
    return str(_config_value("OPENAI_REASONING_MODEL", "gpt-4.1-mini"))


def get_embedding_model() -> str:
    return str(_config_value("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))


def get_ollama_reasoning_model() -> str:
    return str(_config_value("OLLAMA_REASONING_MODEL", "gemma3:4b")).strip()


def get_ollama_base_url() -> str:
    base_url = str(_config_value("OLLAMA_BASE_URL", "http://localhost:11434/api")).strip().rstrip("/")
    if not base_url.endswith("/api"):
        base_url = f"{base_url}/api"
    return base_url


def allow_pipeline_on_startup() -> bool:
    return _env_bool("ALLOW_PIPELINE_ON_STARTUP", False)


def get_ollama_connect_timeout_seconds() -> float:
    try:
        return float(str(_config_value("OLLAMA_CONNECT_TIMEOUT_SECONDS", "2.0")))
    except ValueError:
        return 2.0


def get_ollama_timeout_seconds() -> float:
    try:
        return float(str(_config_value("OLLAMA_TIMEOUT_SECONDS", "18.0")))
    except ValueError:
        return 18.0


def get_active_embedding_model() -> str:
    if get_embedding_provider() == "local":
        return get_local_embedding_model()
    return get_embedding_model()


def get_active_reasoning_model() -> str:
    if get_reasoning_provider() == "ollama":
        return get_ollama_reasoning_model()
    if get_reasoning_provider() == "openai":
        return get_reasoning_model()
    return "deterministic"


def semantic_retrieval_enabled() -> bool:
    provider = get_embedding_provider()
    if provider == "none":
        return False
    if provider == "openai":
        return bool(get_openai_api_key())
    return provider == "local"


def openai_reasoning_enabled() -> bool:
    provider = get_reasoning_provider()
    return provider == "openai" and _env_bool("ENABLE_OPENAI", False) and bool(get_openai_api_key())
