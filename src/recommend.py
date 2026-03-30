from __future__ import annotations

import json
from typing import Any

import pandas as pd

from . import config
from .scoring import score_area_rows, top_components
from .utils import RecommendationRecord, UserPreferences, safe_json_loads


REASON_LABELS = {
    "affordability_score": "rent proxy fits the stated monthly budget",
    "quality_score": "school-quality signals are stronger than most alternatives",
    "class_size_score": "class-size conditions look comparatively favorable",
    "school_density_score": "the area offers a dense set of elementary school options",
    "commute_score": "the nearest school options are relatively accessible from the area",
    "ell_support_score": "ELL and language-access indicators are comparatively stronger here",
    "special_ed_support_score": "special-education and accessibility indicators are comparatively stronger here",
    "charter_access_score": "the area has meaningful charter availability for this grade",
}

TRADEOFF_LABELS = {
    "affordability_score": "rent proxy is stretched relative to the stated budget",
    "quality_score": "school-quality indicators are weaker than the strongest nearby alternatives",
    "class_size_score": "class-size conditions are not especially strong in this area",
    "school_density_score": "the area has fewer accessible elementary options than top-ranked NTAs",
    "commute_score": "school access proxy minutes are longer than the preferred commute tolerance",
    "ell_support_score": "ELL indicators are present but not among the strongest options",
    "special_ed_support_score": "special-education indicators are present but not among the strongest options",
    "charter_access_score": "charter availability is limited here if charter options matter",
}

PERCENTILE_LABELS = [
    (90, "very strong"),
    (72, "strong"),
    (45, "moderate"),
    (25, "limited"),
    (0, "weak"),
]


def _load_area_grade_table() -> pd.DataFrame:
    if not config.AREA_GRADE_PATH.exists():
        raise FileNotFoundError("Area grade table is missing. Run the pipeline first.")
    return pd.read_csv(config.AREA_GRADE_PATH)


def _build_structured_reasons(row: pd.Series) -> tuple[list[str], list[str]]:
    components = top_components(row)
    top_reasons = [REASON_LABELS[column] for column, _ in components[:3] if column in REASON_LABELS]
    tradeoffs: list[str] = []
    for column, value in components[::-1]:
        if column == "commute_score" and bool(row.get("commute_over_limit")):
            tradeoffs.append(TRADEOFF_LABELS[column])
            continue
        if float(row.get(f"{column}_percentile", 50.0)) <= 25 and column in TRADEOFF_LABELS:
            tradeoffs.append(TRADEOFF_LABELS[column])
        if len(tradeoffs) == 3:
            break
    return top_reasons, tradeoffs


def _example_schools(row: pd.Series) -> list[dict[str, Any]]:
    return safe_json_loads(row.get("example_schools"), [])


def _caveats(row: pd.Series) -> list[str]:
    caveats = [
        "NTA recommendations are area-level proxies, not exact attendance-zone assignments.",
        "Charter availability is not the same as charter admission or lottery success.",
    ]
    if row.get("multi_district_flag"):
        caveats.append("This NTA spans multiple districts; families should verify address-specific district and zoning details.")
    if str(row.get("rent_proxy_confidence", "")).lower() != "medium":
        caveats.append("Bedroom-specific affordability is based on an official rent proxy rather than current listings.")
    if bool(row.get("commute_over_limit")):
        caveats.append("The school access proxy exceeds the preferred commute tolerance and is shown as a tradeoff.")
    return caveats


def _percentile_phrase(percentile: float) -> str:
    for threshold, label in PERCENTILE_LABELS:
        if percentile >= threshold:
            return label
    return "weak"


def _component_labels(row: pd.Series) -> dict[str, str]:
    labels: dict[str, str] = {}

    affordability_score = float(row.get("affordability_score", 50.0))
    rent_proxy = row.get("selected_rent_proxy")
    if pd.notna(rent_proxy):
        if affordability_score >= 90:
            labels["affordability_score"] = f"within budget (about ${float(rent_proxy):,.0f})"
        elif affordability_score >= 60:
            labels["affordability_score"] = f"near budget (about ${float(rent_proxy):,.0f})"
        else:
            labels["affordability_score"] = f"budget stretch (about ${float(rent_proxy):,.0f})"
    else:
        labels["affordability_score"] = "limited rent evidence"

    for component in [
        "quality_score",
        "school_density_score",
        "ell_support_score",
        "special_ed_support_score",
        "charter_access_score",
    ]:
        percentile = float(row.get(f"{component}_percentile", 50.0))
        labels[component] = _percentile_phrase(percentile)

    commute_minutes = row.get("commute_proxy_minutes")
    commute_percentile = float(row.get("commute_score_percentile", 50.0))
    if pd.notna(commute_minutes):
        labels["commute_score"] = f"{_percentile_phrase(commute_percentile)} (~{float(commute_minutes):.0f} min proxy)"
    else:
        labels["commute_score"] = "limited commute evidence"

    class_low = row.get("class_size_range_low")
    class_high = row.get("class_size_range_high")
    class_percentile = float(row.get("class_size_score_percentile", 50.0))
    if pd.notna(class_low) and pd.notna(class_high):
        labels["class_size_score"] = f"{_percentile_phrase(class_percentile)} ({int(round(float(class_low)))}-{int(round(float(class_high)))} students)"
    else:
        labels["class_size_score"] = "limited class-size data"

    return labels


def generate_recommendations(
    preferences: UserPreferences,
    top_n: int = config.DEFAULT_TOP_N,
    area_grade_table: pd.DataFrame | None = None,
    ranked_df: pd.DataFrame | None = None,
) -> list[RecommendationRecord]:
    if ranked_df is not None:
        ranked = ranked_df.head(top_n).copy()
    else:
        source_df = area_grade_table.copy() if area_grade_table is not None else _load_area_grade_table()
        ranked = score_area_rows(source_df, preferences=preferences).head(top_n).copy()
    recommendations: list[RecommendationRecord] = []
    for _, row in ranked.iterrows():
        reasons, tradeoffs = _build_structured_reasons(row)
        recommendations.append(
            RecommendationRecord(
                nta_id=str(row["nta_id"]),
                nta_name=str(row["nta_name"]),
                neighborhood_label=f"{row['nta_name']} (NYC neighborhood proxy)",
                borough=str(row["borough"]),
                primary_district=str(row.get("primary_district", "")),
                district_list=safe_json_loads(row.get("district_list_json"), []),
                fit_score=round(float(row["fit_score"]), 1),
                fit_band=str(row.get("fit_band", "Balanced fit")),
                fit_percentile=round(float(row.get("fit_percentile", 50.0)), 1),
                confidence_label=str(row.get("confidence_label", "Moderate confidence")),
                component_scores={
                    "affordability_score": round(float(row["affordability_score"]), 1),
                    "quality_score": round(float(row["quality_score"]), 1),
                    "class_size_score": round(float(row["class_size_score"]), 1),
                    "school_density_score": round(float(row["school_density_score"]), 1),
                    "commute_score": round(float(row["commute_score"]), 1),
                    "ell_support_score": round(float(row["ell_support_score"]), 1),
                    "special_ed_support_score": round(float(row["special_ed_support_score"]), 1),
                    "charter_access_score": round(float(row["charter_access_score"]), 1),
                },
                component_labels=_component_labels(row),
                class_size_range={
                    "low": round(float(row["class_size_range_low"]), 1) if pd.notna(row.get("class_size_range_low")) else None,
                    "high": round(float(row["class_size_range_high"]), 1) if pd.notna(row.get("class_size_range_high")) else None,
                },
                top_reasons=reasons,
                tradeoffs=tradeoffs,
                example_schools=_example_schools(row),
                caveats=_caveats(row),
                disclaimer=config.DISCLAIMER,
            )
        )
    return recommendations


def recommendations_to_frame(recommendations: list[RecommendationRecord]) -> pd.DataFrame:
    if not recommendations:
        return pd.DataFrame()
    return pd.DataFrame([recommendation.as_dict() for recommendation in recommendations])
