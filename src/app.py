from __future__ import annotations

from copy import deepcopy
from html import escape
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

try:
    from . import config
    from .explain import compare_grounded_recommendations, generate_grounded_explanation
    from .recommend import generate_recommendations
    from .scoring import score_area_rows
    from .utils import UserPreferences, age_in_days, load_project_env, read_json_file
except ImportError:  # pragma: no cover
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    import src.config as config
    from src.explain import compare_grounded_recommendations, generate_grounded_explanation
    from src.recommend import generate_recommendations
    from src.scoring import score_area_rows
    from src.utils import UserPreferences, age_in_days, load_project_env, read_json_file


load_project_env()
st.set_page_config(
    page_title="NYC School Access Guide",
    layout="wide",
    page_icon="🏙️",
)

FIT_COLORS = {
    "Excellent fit": [19, 40, 65, 180],
    "Strong fit": [63, 115, 150, 172],
    "Balanced fit": [134, 175, 189, 165],
    "Stretch fit": [246, 191, 151, 158],
    "Low fit": [119, 117, 119, 130],
}

FIT_TEXT_COLORS = {
    "Excellent fit": "#132841",
    "Strong fit": "#3f7396",
    "Balanced fit": "#5c8795",
    "Stretch fit": "#c27d54",
    "Low fit": "#777577",
}

COMPONENT_DISPLAY = {
    "affordability_score": "Budget fit",
    "quality_score": "School quality",
    "class_size_score": "Class size",
    "school_density_score": "Nearby options",
    "commute_score": "School access",
    "ell_support_score": "ELL context",
    "special_ed_support_score": "Special education context",
    "charter_access_score": "Charter access",
}


def _run_pipeline_local() -> None:
    try:
        from .pipeline import run_all
    except ImportError:  # pragma: no cover
        from src.pipeline import run_all
    run_all(refresh=False)


@st.cache_resource(show_spinner=False)
def _ensure_pipeline_artifacts() -> str:
    required = [
        config.AREA_GRADE_PATH,
        config.SCHOOL_MASTER_PATH,
        config.DISTRICT_CONTEXT_PATH,
        config.NTA_GEOJSON_PATH,
        config.SCHOOL_DISTRICTS_GEOJSON_PATH,
        config.SOURCE_MANIFEST_PATH,
    ]
    if all(path.exists() for path in required):
        return "ready"
    if config.allow_pipeline_on_startup():
        _run_pipeline_local()
        return "generated"
    missing = [path.name for path in required if not path.exists()]
    raise FileNotFoundError(
        "Required artifacts are missing: "
        + ", ".join(missing)
        + ". Run `python -m src.pipeline` locally and commit the deployment artifacts, "
        + "or set `ALLOW_PIPELINE_ON_STARTUP=true` for local-only convenience."
    )


@st.cache_data(show_spinner=False)
def _load_area_table() -> pd.DataFrame:
    return pd.read_csv(config.AREA_GRADE_PATH, dtype={"nta_id": str})


@st.cache_data(show_spinner=False)
def _load_school_master() -> pd.DataFrame:
    return pd.read_csv(config.SCHOOL_MASTER_PATH, dtype={"dbn": str, "nta_id": str})


@st.cache_data(show_spinner=False)
def _load_nta_geojson() -> dict[str, Any]:
    return json.loads(config.NTA_GEOJSON_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _load_district_geojson() -> dict[str, Any]:
    return json.loads(config.SCHOOL_DISTRICTS_GEOJSON_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _load_source_manifest() -> dict[str, Any]:
    return read_json_file(config.SOURCE_MANIFEST_PATH)


@st.cache_data(show_spinner=False, ttl=30)
def _runtime_health(source_manifest: dict[str, Any]) -> dict[str, Any]:
    required = [
        config.AREA_GRADE_PATH,
        config.SCHOOL_MASTER_PATH,
        config.DISTRICT_CONTEXT_PATH,
        config.NTA_GEOJSON_PATH,
        config.SCHOOL_DISTRICTS_GEOJSON_PATH,
        config.SOURCE_MANIFEST_PATH,
    ]
    missing_required = [path.name for path in required if not path.exists()]
    policy_chunks_ready = config.POLICY_CHUNKS_PATH.exists()
    runtime: dict[str, Any] = {
        "artifacts_ready": not missing_required,
        "missing_required": missing_required,
        "policy_chunks_ready": policy_chunks_ready,
        "pipeline_on_startup_allowed": config.allow_pipeline_on_startup(),
        "embedding_provider": config.get_embedding_provider(),
        "reasoning_provider": config.get_reasoning_provider(),
        "vector_store_declared_ready": bool(source_manifest.get("vector_store_ready")),
        "vector_store_path_exists": config.CHROMA_DIR.exists(),
        "ollama_reachable": False,
    }
    if runtime["reasoning_provider"] == "ollama":
        try:
            response = requests.get(
                f"{config.get_ollama_base_url()}/tags",
                timeout=(config.get_ollama_connect_timeout_seconds(), 2.5),
            )
            runtime["ollama_reachable"] = response.ok
        except Exception:
            runtime["ollama_reachable"] = False
    return runtime


def _default_preferences() -> UserPreferences:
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


def _preferences_signature(preferences: UserPreferences) -> str:
    return json.dumps(preferences.as_dict(), sort_keys=True)


def _explanation_cache_key(preferences: UserPreferences, nta_id: str) -> str:
    return f"{_preferences_signature(preferences)}::{nta_id}"


def _comparison_cache_key(preferences: UserPreferences, left_nta_id: str, right_nta_id: str) -> str:
    return f"{_preferences_signature(preferences)}::{left_nta_id}::{right_nta_id}"


def _set_selected_nta(nta_id: str) -> None:
    st.session_state["selected_nta_id"] = nta_id


def _style() -> None:
    st.markdown(
        """
        <style>
        :root {
            --nyc-navy: #132841;
            --nyc-denim: #3f7396;
            --nyc-sky: #bfdde3;
            --nyc-peach: #f6bf97;
            --nyc-gray: #777577;
            --nyc-paper: #f7f3ec;
            --nyc-cream: #fcfaf6;
            --nyc-mist: #edf4f6;
            --nyc-slate: #304b63;
            --nyc-ink: #18212b;
            --nyc-line: rgba(19, 40, 65, 0.12);
            --primary-color: #3f7396;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(191, 221, 227, 0.6), transparent 28%),
                radial-gradient(circle at top right, rgba(246, 191, 151, 0.48), transparent 34%),
                linear-gradient(180deg, #f7f3ec 0%, #fcfaf6 48%, #edf4f6 100%);
            color: var(--nyc-ink);
        }
        html, body, [class*="css"]  {
            font-family: "Avenir Next", "Trebuchet MS", sans-serif;
        }
        h1, h2, h3, h4 {
            font-family: "Baskerville", "Iowan Old Style", "Georgia", serif;
            letter-spacing: -0.02em;
        }
        .guide-hero {
            padding: 1.4rem 1.4rem 1.2rem 1.4rem;
            border-radius: 26px;
            background:
                linear-gradient(118deg, rgba(191,221,227,0.95) 0%, rgba(252,250,246,0.96) 50%, rgba(246,191,151,0.92) 100%);
            border: 1px solid rgba(19, 40, 65, 0.12);
            box-shadow: 0 18px 38px rgba(19, 40, 65, 0.09);
            margin-bottom: 1rem;
            position: relative;
            overflow: hidden;
        }
        .guide-hero::after {
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            bottom: 0;
            height: 7px;
            background: linear-gradient(90deg, var(--nyc-navy) 0%, var(--nyc-denim) 45%, var(--nyc-peach) 100%);
        }
        .hero-kicker {
            text-transform: uppercase;
            letter-spacing: 0.14em;
            font-size: 0.74rem;
            color: var(--nyc-denim);
            margin-bottom: 0.55rem;
            font-weight: 800;
        }
        .hero-copy {
            font-size: 1rem;
            color: #4b5f73;
            max-width: 52rem;
        }
        .guide-hero h1 {
            color: var(--nyc-navy);
        }
        .panel {
            background: rgba(255,255,255,0.88);
            border: 1px solid var(--nyc-line);
            border-radius: 22px;
            padding: 1rem 1rem 0.9rem 1rem;
            box-shadow: 0 14px 28px rgba(15, 39, 65, 0.08);
        }
        .search-chip {
            display: inline-block;
            padding: 0.38rem 0.7rem;
            margin: 0 0.45rem 0.45rem 0;
            border-radius: 999px;
            background: rgba(191, 221, 227, 0.32);
            border: 1px solid rgba(63, 115, 150, 0.18);
            font-size: 0.88rem;
            color: var(--nyc-slate);
        }
        .status-card {
            background: rgba(255,255,255,0.9);
            border: 1px solid var(--nyc-line);
            border-radius: 20px;
            padding: 0.95rem 1rem 0.8rem 1rem;
            box-shadow: 0 10px 24px rgba(19, 40, 65, 0.05);
            margin: 0.15rem 0 1rem 0;
        }
        .status-title {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #486581;
            font-weight: 800;
            margin-bottom: 0.55rem;
        }
        .status-note {
            padding: 0.7rem 0.8rem;
            border-radius: 14px;
            margin-bottom: 0.55rem;
            font-size: 0.92rem;
            line-height: 1.4;
        }
        .status-note.info {
            background: rgba(191, 221, 227, 0.2);
            border: 1px solid rgba(63, 115, 150, 0.18);
            color: #334e68;
        }
        .status-note.warning {
            background: rgba(246, 191, 151, 0.2);
            border: 1px solid rgba(194, 125, 84, 0.22);
            color: #8f3d2d;
        }
        .band-pill, .confidence-pill {
            display: inline-block;
            padding: 0.34rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            margin-right: 0.4rem;
        }
        .confidence-pill {
            background: rgba(191, 221, 227, 0.22);
            color: var(--nyc-slate);
            border: 1px solid rgba(63, 115, 150, 0.12);
        }
        .fit-kicker {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #486581;
            margin-bottom: 0.4rem;
            font-weight: 800;
        }
        .fit-title {
            font-size: 1.45rem;
            font-family: "Baskerville", "Iowan Old Style", "Georgia", serif;
            margin-bottom: 0.35rem;
            color: var(--nyc-ink);
        }
        .fit-subtitle {
            color: #334e68;
            margin-bottom: 0.8rem;
        }
        .fit-card-head {
            border-radius: 24px;
            padding: 1rem 1rem 0.95rem 1rem;
            border: 1px solid var(--nyc-line);
            box-shadow: 0 16px 30px rgba(19, 40, 65, 0.07);
            margin-bottom: 0.8rem;
        }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.65rem;
            margin: 0.8rem 0 0.95rem 0;
        }
        .metric-card {
            background: linear-gradient(180deg, rgba(247, 248, 252, 0.98) 0%, rgba(241, 245, 249, 0.98) 100%);
            border-radius: 18px;
            padding: 0.75rem 0.8rem;
            border: 1px solid rgba(15, 39, 65, 0.08);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.7);
        }
        .metric-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #627d98;
            margin-bottom: 0.18rem;
            font-weight: 700;
        }
        .metric-value {
            font-size: 0.95rem;
            color: var(--nyc-navy);
            line-height: 1.3;
        }
        .fit-section {
            background: rgba(255,255,255,0.88);
            border: 1px solid var(--nyc-line);
            border-radius: 18px;
            padding: 0.9rem 0.95rem;
            margin-bottom: 0.8rem;
        }
        .fit-section-title {
            margin: 0 0 0.55rem 0;
            font-size: 0.86rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #486581;
            font-weight: 800;
        }
        .fit-list {
            margin: 0;
            padding-left: 1.1rem;
            color: var(--nyc-ink);
        }
        .fit-list li {
            margin-bottom: 0.35rem;
            line-height: 1.45;
        }
        .school-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.7rem;
            margin-top: 0.4rem;
        }
        .school-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.96) 0%, rgba(237,244,246,0.86) 100%);
            border: 1px solid rgba(63, 115, 150, 0.16);
            border-radius: 18px;
            padding: 0.8rem 0.85rem;
        }
        .school-name {
            color: var(--nyc-navy);
            font-weight: 700;
            margin-bottom: 0.28rem;
            line-height: 1.25;
        }
        .school-meta {
            color: #486581;
            font-size: 0.9rem;
            line-height: 1.35;
        }
        .map-note {
            color: #486581;
            font-size: 0.88rem;
            margin-top: 0.55rem;
        }
        .map-legend {
            background: rgba(255,255,255,0.9);
            border: 1px solid var(--nyc-line);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            margin: 0.3rem 0 0.85rem 0;
            box-shadow: 0 10px 22px rgba(19, 40, 65, 0.05);
        }
        .map-legend-title {
            font-size: 0.84rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #486581;
            font-weight: 800;
            margin-bottom: 0.55rem;
        }
        .map-legend-copy {
            color: #486581;
            font-size: 0.92rem;
            line-height: 1.4;
            margin-bottom: 0.7rem;
        }
        .map-legend-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 0.55rem 0.9rem;
        }
        .map-legend-item {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            color: var(--nyc-ink);
            font-size: 0.9rem;
        }
        .map-swatch {
            width: 15px;
            height: 15px;
            border-radius: 4px;
            border: 1px solid rgba(19, 40, 65, 0.16);
            flex-shrink: 0;
        }
        .map-line {
            width: 18px;
            height: 0;
            border-top: 3px solid var(--nyc-denim);
            flex-shrink: 0;
        }
        .map-line.selected {
            border-top: 4px solid var(--nyc-navy);
        }
        .map-line.district {
            border-top: 2px solid #0c4a6e;
        }
        .map-dot {
            width: 14px;
            height: 14px;
            border-radius: 999px;
            background: var(--nyc-navy);
            flex-shrink: 0;
        }
        .ai-note {
            padding: 0.8rem 0.95rem;
            border-radius: 16px;
            background: rgba(191, 221, 227, 0.22);
            border: 1px solid rgba(63, 115, 150, 0.16);
            color: #334e68;
            margin: 0.6rem 0 0.85rem 0;
        }
        .compare-panel {
            background: rgba(255,255,255,0.9);
            border: 1px solid var(--nyc-line);
            border-radius: 22px;
            padding: 1rem;
            margin: 0.9rem 0 1rem 0;
            box-shadow: 0 12px 24px rgba(19, 40, 65, 0.05);
        }
        .focus-pill {
            background: rgba(19, 40, 65, 0.11);
            color: var(--nyc-navy);
            border: 1px solid rgba(19, 40, 65, 0.16);
        }
        .caveat {
            padding: 0.65rem 0.78rem;
            border-radius: 14px;
            background: rgba(246, 191, 151, 0.16);
            border: 1px solid rgba(194, 125, 84, 0.32);
            margin-bottom: 0.5rem;
            color: #8f3d2d;
        }
        .section-label {
            margin: 0.9rem 0 0.35rem 0;
            font-size: 0.86rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #486581;
            font-weight: 700;
        }
        .method-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.8rem;
            margin: 0.8rem 0 1rem 0;
        }
        .method-card {
            background: rgba(255,255,255,0.88);
            border: 1px solid var(--nyc-line);
            border-radius: 18px;
            padding: 0.9rem;
        }
        div[data-testid="stForm"] {
            background: transparent;
        }
        div[data-testid="stForm"] button[kind="primary"],
        div[data-testid="stForm"] button[data-testid="stBaseButton-primary"],
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(90deg, var(--nyc-navy) 0%, var(--nyc-denim) 56%, #6e8fa6 100%);
            color: white !important;
            border: 1px solid rgba(19, 40, 65, 0.14) !important;
            border-radius: 999px;
            min-height: 3rem;
            font-weight: 800;
            box-shadow: 0 10px 18px rgba(63, 115, 150, 0.18);
        }
        div[data-testid="stForm"] button[kind="primary"]:hover,
        div[data-testid="stForm"] button[data-testid="stBaseButton-primary"]:hover,
        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover {
            filter: brightness(1.03);
            border-color: rgba(19, 40, 65, 0.18) !important;
        }
        [data-testid="stCheckbox"] label p,
        [data-testid="stSelectbox"] label p,
        [data-testid="stMultiSelect"] label p,
        [data-testid="stSlider"] label p,
        [data-testid="stNumberInput"] label p {
            color: var(--nyc-slate);
            font-weight: 600;
        }
        [data-baseweb="tag"] {
            background: var(--nyc-denim) !important;
            border-radius: 999px !important;
            border: none !important;
        }
        [data-baseweb="tag"] span,
        [data-baseweb="tag"] svg {
            color: white !important;
            fill: white !important;
        }
        [data-baseweb="select"] > div {
            border-color: rgba(63, 115, 150, 0.16) !important;
            box-shadow: none !important;
        }
        [data-baseweb="select"] > div:focus-within {
            border-color: var(--nyc-denim) !important;
            box-shadow: 0 0 0 1px rgba(63, 115, 150, 0.32) !important;
        }
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input {
            border-color: rgba(63, 115, 150, 0.16) !important;
        }
        [data-testid="stNumberInput"] input:focus,
        [data-testid="stTextInput"] input:focus {
            border-color: var(--nyc-denim) !important;
            box-shadow: 0 0 0 1px rgba(63, 115, 150, 0.32) !important;
        }
        .stSlider [data-baseweb="slider"] [role="slider"] {
            background-color: var(--nyc-denim) !important;
            box-shadow: 0 0 0 2px rgba(63, 115, 150, 0.16) !important;
        }
        .stSlider [data-baseweb="slider"] > div > div:first-child {
            background: rgba(63, 115, 150, 0.18) !important;
        }
        .stSlider [data-baseweb="slider"] > div > div:nth-child(2) {
            background: linear-gradient(90deg, var(--nyc-navy) 0%, var(--nyc-denim) 100%) !important;
        }
        [data-testid="stCheckbox"] input[type="checkbox"] {
            accent-color: var(--nyc-denim);
        }
        .st-emotion-cache-13ln4jf {
            padding-top: 1.5rem;
        }
        @media (max-width: 768px) {
            .guide-hero {
                padding: 1.1rem 1rem;
                border-radius: 22px;
            }
            .fit-title {
                font-size: 1.25rem;
            }
            .metric-grid {
                grid-template-columns: 1fr;
            }
            .school-grid {
                grid-template-columns: 1fr;
            }
            .search-chip {
                width: 100%;
                margin-right: 0;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero() -> None:
    st.markdown(
        """
        <div class="guide-hero">
            <div class="hero-kicker">NYC Family Decision Guide</div>
            <h1 style="margin:0 0 0.45rem 0;">Find neighborhoods that balance school access, budget, and family needs.</h1>
            <div class="hero-copy">
                This guide ranks NYC neighborhood proxies using structured public data, then explains the tradeoffs in plain language.
                It does <strong>not</strong> guarantee placement, zoning, charter admission, or services. It helps you narrow where to look next.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_form(defaults: UserPreferences) -> tuple[UserPreferences, bool]:
    with st.form("family_search_form", border=False):
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Tell us what matters")
        row1 = st.columns(2)
        with row1[0]:
            monthly_budget = st.number_input("Monthly budget", min_value=1200, max_value=12000, value=int(defaults.monthly_budget), step=100)
        with row1[1]:
            desired_bedrooms = st.selectbox("Desired bedrooms", options=config.BEDROOM_OPTIONS, index=config.BEDROOM_OPTIONS.index(defaults.desired_bedrooms))

        row2 = st.columns(2)
        with row2[0]:
            preferred_boroughs = st.multiselect(
                "Preferred boroughs",
                options=["All boroughs", "Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"],
                default=defaults.preferred_boroughs,
            )
        with row2[1]:
            grade_level = st.selectbox("Grade level", options=config.GRADE_ORDER, index=config.GRADE_ORDER.index(defaults.grade_level))

        max_commute_tolerance = st.slider(
            "Max school-access tolerance (proxy minutes)",
            min_value=10,
            max_value=60,
            value=int(defaults.max_commute_tolerance),
            step=5,
        )

        st.markdown('<div class="section-label">Priority toggles</div>', unsafe_allow_html=True)
        row3 = st.columns(2)
        with row3[0]:
            prioritize_school_quality = st.checkbox("Prioritize school quality", value=defaults.prioritize_school_quality)
            needs_ell_support = st.checkbox("Needs ELL support", value=defaults.needs_ell_support)
            wants_charter_options = st.checkbox("Wants charter options", value=defaults.wants_charter_options)
        with row3[1]:
            prioritize_small_class_size = st.checkbox("Prioritize smaller classes", value=defaults.prioritize_small_class_size)
            needs_special_education_support = st.checkbox(
                "Needs special education support",
                value=defaults.needs_special_education_support,
            )

        submitted = st.form_submit_button("Find best-fit areas", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    preferences = UserPreferences(
        monthly_budget=float(monthly_budget),
        desired_bedrooms=desired_bedrooms,
        preferred_boroughs=preferred_boroughs or ["All boroughs"],
        max_commute_tolerance=int(max_commute_tolerance),
        grade_level=grade_level,
        prioritize_school_quality=prioritize_school_quality,
        prioritize_small_class_size=prioritize_small_class_size,
        needs_ell_support=needs_ell_support,
        needs_special_education_support=needs_special_education_support,
        wants_charter_options=wants_charter_options,
    )
    return preferences, submitted


def _search_summary(preferences: UserPreferences) -> None:
    borough_text = ", ".join(preferences.cleaned_boroughs())
    st.markdown(
        f"""
        <div class="panel" style="margin: 0.4rem 0 1rem 0;">
            <div class="search-chip">Budget: ${preferences.monthly_budget:,.0f}</div>
            <div class="search-chip">Bedrooms: {preferences.desired_bedrooms}</div>
            <div class="search-chip">Boroughs: {borough_text}</div>
            <div class="search-chip">Grade: {preferences.grade_level}</div>
            <div class="search-chip">Access tolerance: {preferences.max_commute_tolerance} min proxy</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _status_notes(source_manifest: dict[str, Any], runtime_health: dict[str, Any]) -> list[tuple[str, str]]:
    notes: list[tuple[str, str]] = []
    if not source_manifest:
        notes.append(("warning", "Source manifest is missing. Run the pipeline to generate freshness and provenance metadata before relying on the results."))
        return notes

    generated_at = source_manifest.get("generated_at")
    generated_age = age_in_days(generated_at)
    policy_accessed = source_manifest.get("policy_corpus", {}).get("latest_accessed_date")
    policy_age = age_in_days(policy_accessed)
    embedding_provider = str(source_manifest.get("embedding_provider") or config.get_embedding_provider())
    reasoning_provider = str(source_manifest.get("reasoning_provider") or config.get_reasoning_provider())
    openai_reasoning_enabled_now = config.openai_reasoning_enabled()
    if not runtime_health.get("artifacts_ready", False):
        missing = runtime_health.get("missing_required", [])
        notes.append(("warning", f"Required app artifacts are missing locally: {', '.join(missing[:6])}. For deployment, prebuild them with `python -m src.pipeline` and commit the required files."))
    if runtime_health.get("pipeline_on_startup_allowed"):
        notes.append(("warning", "Automatic pipeline generation on app startup is enabled. That is acceptable for local development, but not recommended for a hosted portfolio deployment."))
    else:
        notes.append(("info", "App startup is artifact-driven. This is the recommended mode for GitHub + Streamlit deployment."))
    if generated_at:
        notes.append(("info", f"Local data pipeline last refreshed on {generated_at}. This reflects your local fetch time, not necessarily the original source publication date."))
    if generated_age is not None and generated_age >= config.FRESHNESS_STALE_DAYS:
        notes.append(("warning", "The local data refresh is stale. Refresh the pipeline before using this tool for high-stakes decisions."))
    elif generated_age is not None and generated_age >= config.FRESHNESS_WARNING_DAYS:
        notes.append(("warning", "The local data refresh is getting old. A new pipeline run is recommended before sharing results."))
    if policy_accessed and policy_age is not None and policy_age >= config.FRESHNESS_WARNING_DAYS:
        notes.append(("warning", f"Policy corpus was last refreshed on {policy_accessed}. Refresh the corpus before relying on policy notes."))

    if source_manifest.get("vector_store_ready"):
        if embedding_provider == "local":
            notes.append(("info", f"Semantic policy retrieval is using local {source_manifest.get('embedding_model', 'all-MiniLM-L6-v2')} embeddings. Rankings remain deterministic."))
        elif embedding_provider == "openai":
            notes.append(("info", "Semantic policy retrieval is using OpenAI embeddings. Rankings remain deterministic."))
        else:
            notes.append(("info", "Semantic retrieval artifacts are available for policy lookups. Rankings remain deterministic."))
    else:
        retrieval_error = str(source_manifest.get("semantic_retrieval_error", "")).strip()
        if retrieval_error:
            notes.append(("warning", f"Semantic retrieval is not ready. Retrieval will fall back to lexical matching. Detail: {retrieval_error}"))
        else:
            notes.append(("warning", "Semantic retrieval is not ready, so policy lookups will fall back to lexical matching."))

    if reasoning_provider == "openai" and openai_reasoning_enabled_now:
        notes.append(("info", "Grounded policy notes can use OpenAI on demand. Explanations never change the structured ranking."))
    elif reasoning_provider == "openai" and not openai_reasoning_enabled_now:
        notes.append(("warning", "OpenAI reasoning is configured but not currently active. Policy notes will stay in deterministic mode until OpenAI is explicitly enabled and a key is available."))
    elif reasoning_provider == "ollama":
        if runtime_health.get("ollama_reachable"):
            notes.append(("info", "Grounded policy notes can use a local Ollama model on demand. Explanations never change the structured ranking."))
        else:
            notes.append(("warning", "Ollama is configured but not reachable right now. The app will fall back to deterministic policy notes until the local Ollama server is running."))
    else:
        notes.append(("info", "Policy notes are running in deterministic local mode. OpenAI is disabled unless you explicitly opt in."))

    missing_sources = [row["name"] for row in source_manifest.get("structured_sources", []) if not row.get("exists")]
    if missing_sources:
        notes.append(("warning", f"Some raw source files are missing locally: {', '.join(missing_sources[:4])}. The next refresh should rebuild them before production use."))
    if not runtime_health.get("policy_chunks_ready"):
        notes.append(("warning", "Policy chunk artifacts are missing. Grounded retrieval cannot run until `data/policy_corpus/policy_chunks.jsonl` is present."))
    return notes


def _render_status_panel(source_manifest: dict[str, Any]) -> None:
    runtime_health = _runtime_health(source_manifest)
    notes = _status_notes(source_manifest, runtime_health)
    notes_html = "".join(
        f"<div class='status-note {level}'>{escape(text)}</div>"
        for level, text in notes
    )
    st.markdown(
        f"<div class='status-card'><div class='status-title'>System status</div>{notes_html}</div>",
        unsafe_allow_html=True,
    )


def _render_methodology() -> None:
    st.markdown("### How to read the results")
    st.markdown(
        """
        <div class="method-grid">
            <div class="method-card"><strong>Fit bands</strong><br/>Results are shown as relative fit within your search, not as guarantees. A strong fit means the area performs well against the other matching areas.</div>
            <div class="method-card"><strong>Confidence</strong><br/>Confidence reflects how much direct structured evidence was available for this area. Lower confidence means more of the result relies on proxies or partial data.</div>
            <div class="method-card"><strong>Neighborhood proxy</strong><br/>Area names come from NYC Planning NTA labels. They are useful reference points, but they are not exact attendance zones or guaranteed district assignments.</div>
            <div class="method-card"><strong>School access</strong><br/>Commute is a centroid-based proxy from the area to nearby eligible schools, not a door-to-door travel estimate.</div>
            <div class="method-card"><strong>AI policy notes</strong><br/>Policy interpretation is generated on demand from retrieved official sources. It never changes the ranking or the fit score.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _school_points_for_map(recommendations: list, school_master: pd.DataFrame, selected_nta_id: str | None = None) -> pd.DataFrame:
    if not recommendations:
        return pd.DataFrame()
    school_lookup = school_master.set_index("dbn")
    rows: list[dict[str, Any]] = []
    for rank, recommendation in enumerate(recommendations, start=1):
        if rank > 3 and recommendation.nta_id != selected_nta_id:
            continue
        for school in recommendation.example_schools:
            dbn = school.get("dbn")
            if not dbn or dbn not in school_lookup.index:
                continue
            school_row = school_lookup.loc[dbn]
            is_selected = recommendation.nta_id == selected_nta_id
            rows.append(
                {
                    "school_name": school["school_name"],
                    "dbn": dbn,
                    "rank": rank,
                    "nta_id": recommendation.nta_id,
                    "lat": float(school_row["latitude"]),
                    "lon": float(school_row["longitude"]),
                    "fill_color": [19, 40, 65, 235] if is_selected else [63, 115, 150, 185],
                    "radius": 230 if is_selected else 160,
                }
            )
    if not rows:
        return pd.DataFrame()
    school_points = pd.DataFrame(rows)
    school_points["selected_priority"] = (school_points["nta_id"] == selected_nta_id).astype(int)
    school_points = school_points.sort_values(["selected_priority", "rank"], ascending=[False, True]).drop_duplicates(subset=["dbn"])
    return school_points.drop(columns=["selected_priority"])


def _colored_nta_geojson(
    scored_df: pd.DataFrame,
    recommendations: list,
    nta_geojson: dict[str, Any],
    selected_nta_id: str | None = None,
) -> dict[str, Any]:
    top_lookup = {recommendation.nta_id: index + 1 for index, recommendation in enumerate(recommendations)}
    scored_lookup = (
        scored_df.drop_duplicates("nta_id")
        .set_index("nta_id")[
            [
                "nta_name",
                "borough",
                "primary_district",
                "fit_score",
                "fit_band",
                "fit_percentile",
                "commute_proxy_minutes",
                "accessible_school_count",
            ]
        ]
        .to_dict("index")
    )
    output = {"type": "FeatureCollection", "features": []}
    for feature in nta_geojson["features"]:
        nta_id = str(feature["properties"].get("nta2020", ""))
        if nta_id not in scored_lookup:
            continue
        row = scored_lookup[nta_id]
        rank = top_lookup.get(nta_id)
        fit_band = row["fit_band"]
        base_color = FIT_COLORS.get(fit_band, [120, 113, 108, 100])
        is_selected = nta_id == selected_nta_id
        if is_selected:
            fill_color = [base_color[0], base_color[1], base_color[2], 225]
            line_color = [19, 40, 65, 255]
            line_width = 6
        elif rank:
            fill_color = [base_color[0], base_color[1], base_color[2], 170]
            line_color = [63, 115, 150, 205]
            line_width = 3
        else:
            fill_color = [base_color[0], base_color[1], base_color[2], 72]
            line_color = [140, 150, 165, 60]
            line_width = 1
        output["features"].append(
            {
                "type": "Feature",
                "geometry": feature["geometry"],
                "properties": {
                    "nta_id": nta_id,
                    "nta_name": row["nta_name"],
                    "borough": row["borough"],
                    "district": str(row["primary_district"]),
                    "fit_score": round(float(row["fit_score"]), 1),
                    "fit_band": fit_band,
                    "fit_percentile": round(float(row["fit_percentile"]), 1),
                    "accessible_school_count": int(row["accessible_school_count"]),
                    "commute_proxy_minutes": round(float(row["commute_proxy_minutes"]), 1),
                    "fill_color": fill_color,
                    "line_color": line_color,
                    "line_width": line_width,
                    "rank_label": f"#{rank}" if rank else "",
                    "selection_label": "Selected recommendation" if is_selected else ("Top recommendation" if rank else "Matching area"),
                },
            }
        )
    return output


def _collect_geometry_points(coordinates: Any, output: list[tuple[float, float]]) -> None:
    if not isinstance(coordinates, list) or not coordinates:
        return
    first = coordinates[0]
    if isinstance(first, (int, float)) and len(coordinates) >= 2:
        output.append((float(coordinates[0]), float(coordinates[1])))
        return
    for item in coordinates:
        _collect_geometry_points(item, output)


def _feature_center(feature: dict[str, Any]) -> tuple[float, float] | None:
    geometry = feature.get("geometry", {})
    coordinates = geometry.get("coordinates")
    points: list[tuple[float, float]] = []
    _collect_geometry_points(coordinates, points)
    if not points:
        return None
    longitudes = [point[0] for point in points]
    latitudes = [point[1] for point in points]
    return ((min(latitudes) + max(latitudes)) / 2.0, (min(longitudes) + max(longitudes)) / 2.0)


def _recommendation_lookup(recommendations: list, nta_id: str | None):
    if not nta_id:
        return None
    for recommendation in recommendations:
        if recommendation.nta_id == nta_id:
            return recommendation
    return None


def _map_view_state(nta_geojson: dict[str, Any], school_points: pd.DataFrame, selected_nta_id: str | None) -> pdk.ViewState:
    if selected_nta_id and not school_points.empty:
        selected_points = school_points[school_points["nta_id"] == selected_nta_id].copy()
        if not selected_points.empty:
            return pdk.ViewState(
                latitude=float(selected_points["lat"].mean()),
                longitude=float(selected_points["lon"].mean()),
                zoom=11.2,
                pitch=0,
            )
    if selected_nta_id:
        for feature in nta_geojson["features"]:
            if feature["properties"].get("nta_id") != selected_nta_id:
                continue
            center = _feature_center(feature)
            if center:
                return pdk.ViewState(
                    latitude=center[0],
                    longitude=center[1],
                    zoom=11.0,
                    pitch=0,
                )
    if not school_points.empty:
        return pdk.ViewState(
            latitude=float(school_points["lat"].mean()),
            longitude=float(school_points["lon"].mean()),
            zoom=10.2,
            pitch=0,
        )
    return pdk.ViewState(latitude=40.72, longitude=-73.94, zoom=10.2, pitch=0)


def _district_overlay_geojson(recommendations: list, district_geojson: dict[str, Any]) -> dict[str, Any]:
    relevant_districts = set()
    for recommendation in recommendations:
        relevant_districts.update(str(district) for district in recommendation.district_list)
    features = []
    for feature in district_geojson["features"]:
        district_code = str(feature["properties"].get("schooldist", "")).zfill(2)
        if district_code not in relevant_districts:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": feature["geometry"],
                "properties": {
                    "district": district_code,
                    "line_color": [12, 74, 110, 200],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _map_legend_html(selected_recommendation) -> str:
    fit_items = []
    for label in ["Excellent fit", "Strong fit", "Balanced fit", "Stretch fit", "Low fit"]:
        color = FIT_COLORS[label]
        fit_items.append(
            "<div class='map-legend-item'>"
            f"<span class='map-swatch' style='background: rgba({color[0]}, {color[1]}, {color[2]}, 0.85);'></span>"
            f"<span>{escape(label)}</span>"
            "</div>"
        )
    symbol_items = [
        "<div class='map-legend-item'><span class='map-line selected'></span><span>Selected recommendation</span></div>",
        "<div class='map-legend-item'><span class='map-line'></span><span>Other top recommendations</span></div>",
        "<div class='map-legend-item'><span class='map-line district'></span><span>District boundary</span></div>",
        "<div class='map-legend-item'><span class='map-dot'></span><span>Example school</span></div>",
    ]
    selected_name = selected_recommendation.nta_name if selected_recommendation else "Top recommendation"
    return (
        "<div class='map-legend'>"
        "<div class='map-legend-title'>Map legend</div>"
        "<div class='map-legend-copy'>Filled NTA shapes show fit bands within the current matching set. "
        f"The map is currently centered on <strong>{escape(selected_name)}</strong>. Use the recommendation cards below to move the focus.</div>"
        f"<div class='map-legend-grid'>{''.join(fit_items + symbol_items)}</div>"
        "</div>"
    )


def _render_map(
    scored_df: pd.DataFrame,
    recommendations: list,
    school_master: pd.DataFrame,
    selected_nta_id: str | None,
) -> None:
    nta_geojson = _colored_nta_geojson(scored_df, recommendations, _load_nta_geojson(), selected_nta_id=selected_nta_id)
    district_geojson = _district_overlay_geojson(recommendations, _load_district_geojson())
    school_points = _school_points_for_map(recommendations, school_master, selected_nta_id=selected_nta_id)
    selected_recommendation = _recommendation_lookup(recommendations, selected_nta_id)

    geo_layer = pdk.Layer(
        "GeoJsonLayer",
        data=nta_geojson,
        pickable=True,
        filled=True,
        stroked=True,
        get_fill_color="properties.fill_color",
        get_line_color="properties.line_color",
        get_line_width="properties.line_width",
        line_width_min_pixels=1,
    )
    district_layer = pdk.Layer(
        "GeoJsonLayer",
        data=district_geojson,
        pickable=True,
        filled=False,
        stroked=True,
        get_line_color="properties.line_color",
        get_line_width=2,
        line_width_min_pixels=2,
    )
    layers = [geo_layer, district_layer]

    if not school_points.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=school_points,
                get_position="[lon, lat]",
                get_radius="radius",
                get_fill_color="fill_color",
                pickable=True,
            )
        )

    view_state = _map_view_state(nta_geojson, school_points, selected_nta_id)
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        tooltip={
            "html": "<b>{rank_label} {nta_name}</b><br/>{selection_label}<br/>{fit_band}<br/>District {district}<br/>{accessible_school_count} accessible schools<br/>{commute_proxy_minutes} min proxy",
            "style": {"backgroundColor": "#0f2741", "color": "white"},
        },
        map_style=pdk.map_styles.ROAD,
    )
    st.markdown("### Map view")
    st.markdown(_map_legend_html(selected_recommendation), unsafe_allow_html=True)
    st.pydeck_chart(deck, use_container_width=True)
    st.markdown(
        '<div class="map-note">Neighborhood shapes are NYC Planning NTAs. Fill color shows fit band, thick outlines show the active map focus, district outlines show community school districts, and points show example schools from the top recommendations.</div>',
        unsafe_allow_html=True,
    )


def _render_component_grid(recommendation) -> None:
    blocks = []
    for key, label in COMPONENT_DISPLAY.items():
        value = recommendation.component_labels.get(key, "moderate")
        blocks.append(
            "<div class='metric-card'>"
            f"<div class='metric-label'>{escape(label)}</div>"
            f"<div class='metric-value'>{escape(str(value))}</div>"
            "</div>"
        )
    grid_html = "<div class='metric-grid'>" + "".join(blocks) + "</div>"
    st.markdown(grid_html, unsafe_allow_html=True)


def _bullet_section_html(title: str, items: list[str]) -> str:
    safe_items = items or ["No major tradeoff surfaced from the current matching set."]
    item_html = "".join(f"<li>{escape(item)}</li>" for item in safe_items)
    return (
        "<div class='fit-section'>"
        f"<div class='fit-section-title'>{escape(title)}</div>"
        f"<ul class='fit-list'>{item_html}</ul>"
        "</div>"
    )


def _school_grid_html(recommendation) -> str:
    if not recommendation.example_schools:
        return (
            "<div class='fit-section'>"
            "<div class='fit-section-title'>Example schools nearby</div>"
            "<div class='school-meta'>No nearby example schools surfaced for this area in the current run.</div>"
            "</div>"
        )
    cards = []
    for school in recommendation.example_schools:
        details = [
            escape(str(school["school_type"])),
            f"District {escape(str(school['district']))}",
            f"About {escape(str(school['distance_miles']))} miles away",
        ]
        if school.get("average_class_size") is not None:
            details.append(f"Avg. class size {school['average_class_size']:.1f}")
        cards.append(
            "<div class='school-card'>"
            f"<div class='school-name'>{escape(str(school['school_name']))}</div>"
            f"<div class='school-meta'>{'<br/>'.join(details)}</div>"
            "</div>"
        )
    return (
        "<div class='fit-section'>"
        "<div class='fit-section-title'>Example schools nearby</div>"
        f"<div class='school-grid'>{''.join(cards)}</div>"
        "</div>"
    )


def _percentile_copy(percentile: float) -> str:
    if percentile >= 99.5:
        return "Among the strongest matches in your search"
    if percentile >= 99.0:
        return "Better than 99% of matching areas"
    display = max(1, min(98, int(round(percentile))))
    return f"Better than {display}% of matching areas"


def _band_pill_html(recommendation, is_selected: bool = False) -> str:
    color = FIT_TEXT_COLORS.get(recommendation.fit_band, "#344054")
    bg = f"color-mix(in srgb, {color} 14%, white)"
    html = (
        f"<span class='band-pill' style='background:{bg}; color:{color};'>{recommendation.fit_band}</span>"
        f"<span class='confidence-pill'>{recommendation.confidence_label}</span>"
        f"<span class='confidence-pill'>{_percentile_copy(float(recommendation.fit_percentile))}</span>"
    )
    if is_selected:
        html += "<span class='confidence-pill focus-pill'>Map focus</span>"
    return html


def _fit_card_style(recommendation, is_selected: bool = False) -> str:
    accent = FIT_TEXT_COLORS.get(recommendation.fit_band, "#344054")
    style = (
        "border-top: 5px solid "
        f"{accent}; background: linear-gradient(135deg, rgba(255,255,255,0.96) 0%, rgba(237,244,246,0.88) 52%, rgba(246,191,151,0.18) 100%);"
    )
    if is_selected:
        style += " box-shadow: 0 18px 34px rgba(19, 40, 65, 0.14);"
    return style


def _render_comparison_panel(preferences: UserPreferences, recommendations: list) -> None:
    if len(recommendations) < 2:
        return
    option_labels = [f"{recommendation.nta_name} ({recommendation.borough})" for recommendation in recommendations]
    label_lookup = {label: recommendation for label, recommendation in zip(option_labels, recommendations)}
    st.markdown("### Compare top areas")
    st.markdown(
        '<div class="ai-note">Use this to compare two top-ranked areas with the current family profile. The comparison uses the structured scores and official policy context, but it still does not change the ranking.</div>',
        unsafe_allow_html=True,
    )
    left_col, right_col = st.columns(2)
    with left_col:
        left_label = st.selectbox("First area", options=option_labels, index=0, key="compare_left")
    with right_col:
        right_default = 1 if len(option_labels) > 1 else 0
        right_label = st.selectbox("Second area", options=option_labels, index=right_default, key="compare_right")
    compare_key = _comparison_cache_key(preferences, label_lookup[left_label].nta_id, label_lookup[right_label].nta_id)
    if st.button("Compare selected areas", use_container_width=True):
        if left_label == right_label:
            st.warning("Choose two different areas to compare.")
        else:
            with st.spinner("Building grounded comparison..."):
                comparison = compare_grounded_recommendations(
                    preferences,
                    deepcopy(label_lookup[left_label]),
                    deepcopy(label_lookup[right_label]),
                )
                st.session_state.setdefault("comparison_cache", {})[compare_key] = comparison
    comparison = st.session_state.get("comparison_cache", {}).get(compare_key)
    if not comparison:
        return
    st.markdown(
        (
            "<div class='fit-section'>"
            "<div class='fit-section-title'>Grounded comparison</div>"
            f"<div class='metric-value'>{escape(comparison.summary)}</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    left_strengths_col, right_strengths_col = st.columns(2)
    with left_strengths_col:
        st.markdown(_bullet_section_html(f"{comparison.left_nta_name} is stronger when", comparison.left_strengths), unsafe_allow_html=True)
    with right_strengths_col:
        st.markdown(_bullet_section_html(f"{comparison.right_nta_name} is stronger when", comparison.right_strengths), unsafe_allow_html=True)
    if comparison.policy_watchouts:
        st.markdown(_bullet_section_html("Policy watchouts", comparison.policy_watchouts), unsafe_allow_html=True)
    with st.expander("Comparison citations and retrieved context"):
        if comparison.citations:
            for citation in comparison.citations:
                st.markdown(f"- [{citation['title']}]({citation['source_url']}) (`{citation['chunk_id']}`)")
                if citation.get("snippet"):
                    st.caption(citation["snippet"])
        else:
            st.markdown("- No retrieved policy chunks were attached for this comparison.")
        for chunk in comparison.retrieved_context:
            st.markdown(f"**{chunk['title']}** · `{chunk['chunk_id']}`")
            st.markdown(chunk["text"][:900] + ("..." if len(chunk["text"]) > 900 else ""))


def _render_recommendation_cards(preferences: UserPreferences, recommendations: list, selected_nta_id: str | None) -> None:
    st.markdown("### Best-fit areas")
    for index, recommendation in enumerate(recommendations, start=1):
        cache_key = _explanation_cache_key(preferences, recommendation.nta_id)
        cached = st.session_state.get("explanation_cache", {}).get(cache_key)
        display_recommendation = cached or recommendation
        is_selected = recommendation.nta_id == selected_nta_id
        with st.container():
            st.markdown(
                (
                    f"<div class='fit-card-head' style=\"{_fit_card_style(display_recommendation, is_selected=is_selected)}\">"
                    f"<div class='fit-kicker'>Recommendation {index}</div>"
                    f"<div class='fit-title'>{escape(display_recommendation.nta_name)}</div>"
                    f"<div class='fit-subtitle'>Neighborhood proxy: {escape(display_recommendation.neighborhood_label)} · {escape(display_recommendation.borough)} · District context: {escape(', '.join(display_recommendation.district_list))}</div>"
                    f"{_band_pill_html(display_recommendation, is_selected=is_selected)}"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
            focus_col, explain_col = st.columns(2)
            with focus_col:
                st.button(
                    "Focused on map" if is_selected else "Focus on map",
                    key=f"focus_{recommendation.nta_id}",
                    use_container_width=True,
                    disabled=is_selected,
                    on_click=None if is_selected else _set_selected_nta,
                    args=() if is_selected else (recommendation.nta_id,),
                )
            with explain_col:
                button_label = "Refresh grounded policy notes" if cached else "Add grounded policy notes"
                if st.button(button_label, key=f"explain_{recommendation.nta_id}", use_container_width=True):
                    with st.spinner(f"Retrieving policy context for {recommendation.nta_name}..."):
                        enriched = generate_grounded_explanation(preferences, deepcopy(recommendation))
                        st.session_state.setdefault("explanation_cache", {})[cache_key] = enriched
                        display_recommendation = enriched
            st.markdown(
                '<div class="ai-note">Use <strong>Focus on map</strong> to move the geographic highlight. The ranking itself stays deterministic, and <strong>Add grounded policy notes</strong> only adds official-source interpretation and citations.</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="fit-section-title">At a glance</div>', unsafe_allow_html=True)
            _render_component_grid(display_recommendation)

            reason_col, tradeoff_col = st.columns(2)
            with reason_col:
                st.markdown(_bullet_section_html("Why it stands out", display_recommendation.top_reasons), unsafe_allow_html=True)
            with tradeoff_col:
                st.markdown(_bullet_section_html("Tradeoffs to watch", display_recommendation.tradeoffs), unsafe_allow_html=True)

            st.markdown(_school_grid_html(display_recommendation), unsafe_allow_html=True)

            if display_recommendation.grounded_summary:
                st.markdown(
                    (
                        "<div class='fit-section'>"
                        "<div class='fit-section-title'>Grounded policy read</div>"
                        f"<div class='metric-value'>{escape(display_recommendation.grounded_summary)}</div>"
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )
            if display_recommendation.policy_notes:
                st.markdown(_bullet_section_html("Policy notes", display_recommendation.policy_notes), unsafe_allow_html=True)

            for caveat in display_recommendation.caveats:
                st.markdown(f"<div class='caveat'>{escape(caveat)}</div>", unsafe_allow_html=True)

            with st.expander("Sources and retrieved context"):
                if display_recommendation.citations:
                    for citation in display_recommendation.citations:
                        st.markdown(f"- [{citation['title']}]({citation['source_url']}) (`{citation['chunk_id']}`)")
                        if citation.get("snippet"):
                            st.caption(citation["snippet"])
                elif display_recommendation.retrieved_context:
                    st.markdown("- Retrieved context is attached, but no explicit citations were returned.")
                else:
                    st.markdown("- Click `Add grounded policy notes` to retrieve official sources for this area.")
                for chunk in display_recommendation.retrieved_context:
                    st.markdown(f"**{chunk['title']}** · `{chunk['chunk_id']}`")
                    st.markdown(chunk["text"][:900] + ("..." if len(chunk["text"]) > 900 else ""))


def main() -> None:
    _style()
    _render_hero()
    with st.spinner("Loading local data..."):
        _ensure_pipeline_artifacts()
        area_table = _load_area_table()
        school_master = _load_school_master()
        source_manifest = _load_source_manifest()

    defaults = st.session_state.get("current_preferences", _default_preferences())
    preferences, submitted = _render_form(defaults)
    if submitted or "current_preferences" not in st.session_state:
        st.session_state["current_preferences"] = preferences
    else:
        preferences = st.session_state["current_preferences"]

    _search_summary(preferences)
    _render_status_panel(source_manifest)
    _render_methodology()

    scored_df = score_area_rows(area_table, preferences)
    if scored_df.empty:
        st.warning("No areas matched that search. Try `All boroughs` or a broader access tolerance.")
        return

    recommendations = generate_recommendations(
        preferences,
        ranked_df=scored_df,
        top_n=config.DEFAULT_TOP_N,
    )
    recommendation_ids = [recommendation.nta_id for recommendation in recommendations]
    if recommendation_ids and st.session_state.get("selected_nta_id") not in recommendation_ids:
        st.session_state["selected_nta_id"] = recommendation_ids[0]
    selected_nta_id = st.session_state.get("selected_nta_id")

    _render_map(scored_df, recommendations, school_master, selected_nta_id)
    _render_comparison_panel(preferences, recommendations)
    _render_recommendation_cards(preferences, recommendations, selected_nta_id)


if __name__ == "__main__":
    main()
