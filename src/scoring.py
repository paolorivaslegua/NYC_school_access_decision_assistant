from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import config
from .utils import UserPreferences, bounded_score


BEDROOM_COLUMN_MAP = {
    "1 BR": "rent_proxy_1_br",
    "2 BR": "rent_proxy_2_br",
    "3+ BR": "rent_proxy_3_plus_br",
}

COMPONENT_COLUMNS = [
    "affordability_score",
    "quality_score",
    "class_size_score",
    "school_density_score",
    "commute_score",
    "ell_support_score",
    "special_ed_support_score",
    "charter_access_score",
]


def get_bedroom_column(desired_bedrooms: str) -> str:
    return BEDROOM_COLUMN_MAP.get(desired_bedrooms, "rent_proxy_2_br")


def compute_affordability_score(monthly_budget: float, rent_proxy: float | int | None) -> float:
    if rent_proxy is None or pd.isna(rent_proxy):
        return 30.0
    rent_value = float(rent_proxy)
    budget = max(float(monthly_budget), 1.0)
    strong_buffer = budget * 0.8
    if rent_value <= strong_buffer:
        return 100.0
    if rent_value <= budget:
        score = 100.0 - ((rent_value - strong_buffer) / max(budget - strong_buffer, 1.0)) * 15.0
        return bounded_score(score)
    moderate_cutoff = budget * 1.2
    if rent_value <= moderate_cutoff:
        score = 85.0 - ((rent_value - budget) / max(moderate_cutoff - budget, 1.0)) * 50.0
        return bounded_score(score)
    cutoff = budget * 1.5
    if rent_value >= cutoff:
        return 0.0
    score = 35.0 * (1.0 - ((rent_value - moderate_cutoff) / max(cutoff - moderate_cutoff, 1.0)))
    return bounded_score(score)


def compute_commute_score(base_commute_score: float, commute_proxy_minutes: float | int | None, tolerance_minutes: int) -> tuple[float, bool]:
    if commute_proxy_minutes is None or pd.isna(commute_proxy_minutes):
        return 40.0, True
    score = float(base_commute_score)
    threshold = max(int(tolerance_minutes), 1)
    over_limit = float(commute_proxy_minutes) > threshold
    if over_limit:
        penalty = min(45.0, (float(commute_proxy_minutes) - threshold) * 1.5)
        score -= penalty
    return bounded_score(score), over_limit


def adjusted_weights(preferences: UserPreferences) -> dict[str, float]:
    weights = config.BASE_WEIGHTS.copy()
    toggles = {
        "prioritize_school_quality": preferences.prioritize_school_quality,
        "prioritize_small_class_size": preferences.prioritize_small_class_size,
        "needs_ell_support": preferences.needs_ell_support,
        "needs_special_education_support": preferences.needs_special_education_support,
        "wants_charter_options": preferences.wants_charter_options,
        "avoids_charter_options": not preferences.wants_charter_options,
    }
    for toggle_name, active in toggles.items():
        if not active:
            continue
        for score_name, multiplier in config.PREFERENCE_MULTIPLIERS[toggle_name].items():
            weights[score_name] = weights[score_name] * multiplier
    total = sum(weights.values()) or 1.0
    return {key: value / total for key, value in weights.items()}


def fit_band_from_percentile(percentile: float) -> str:
    if percentile >= 96:
        return "Excellent fit"
    if percentile >= 82:
        return "Strong fit"
    if percentile >= 55:
        return "Balanced fit"
    if percentile >= 28:
        return "Stretch fit"
    return "Low fit"


def confidence_label(row: pd.Series) -> str:
    evidence_count = sum(
        [
            pd.notna(row.get("quality_raw")),
            pd.notna(row.get("class_size_raw")),
            pd.notna(row.get("ell_support_raw")),
            pd.notna(row.get("special_ed_support_raw")),
            pd.notna(row.get("selected_rent_proxy")),
            (row.get("accessible_school_count", 0) or 0) >= 5,
        ]
    )
    if str(row.get("data_confidence", "")).lower() == "high" and evidence_count >= 5:
        return "High confidence"
    if evidence_count >= 3:
        return "Moderate confidence"
    return "Limited confidence"


def add_relative_metrics(df: pd.DataFrame) -> pd.DataFrame:
    ranked = df.copy()
    percentile_columns = COMPONENT_COLUMNS + ["fit_score"]
    for column in percentile_columns:
        ranked[f"{column}_percentile"] = ranked[column].rank(pct=True, method="average") * 100.0
    ranked["fit_percentile"] = ranked["fit_score_percentile"]
    ranked["fit_band"] = ranked["fit_percentile"].apply(fit_band_from_percentile)
    ranked["confidence_label"] = ranked.apply(confidence_label, axis=1)
    return ranked


def score_area_rows(area_grade_df: pd.DataFrame, preferences: UserPreferences) -> pd.DataFrame:
    filtered = area_grade_df.copy()
    if "All boroughs" not in preferences.cleaned_boroughs():
        filtered = filtered[filtered["borough"].isin(preferences.cleaned_boroughs())].copy()
    filtered = filtered[filtered["grade_level"] == preferences.grade_level].copy()
    bedroom_column = get_bedroom_column(preferences.desired_bedrooms)
    filtered["selected_rent_proxy"] = filtered[bedroom_column]
    filtered["affordability_score"] = filtered["selected_rent_proxy"].apply(
        lambda rent_proxy: compute_affordability_score(preferences.monthly_budget, rent_proxy)
    )
    commute_results = filtered.apply(
        lambda row: compute_commute_score(
            row.get("commute_score_base", 50.0),
            row.get("commute_proxy_minutes"),
            preferences.max_commute_tolerance,
        ),
        axis=1,
        result_type="expand",
    )
    commute_results.columns = ["commute_score", "commute_over_limit"]
    filtered = pd.concat([filtered, commute_results], axis=1)
    if preferences.grade_level in {"K", "1", "2"}:
        filtered["quality_score"] = filtered["quality_score_k2"].fillna(filtered["quality_score"])
    else:
        filtered["quality_score"] = filtered["quality_score_3_5"].fillna(filtered["quality_score"])
    weights = adjusted_weights(preferences)
    filtered["fit_score"] = 0.0
    for score_name, weight in weights.items():
        filtered["fit_score"] += filtered[score_name].fillna(50.0) * weight
    filtered["fit_score"] = filtered["fit_score"].clip(0.0, 100.0)
    filtered["weights_json"] = filtered.apply(lambda _: str(weights), axis=1)
    filtered = add_relative_metrics(filtered)
    filtered = filtered.sort_values(["fit_score", "quality_score", "affordability_score"], ascending=[False, False, False])
    return filtered.reset_index(drop=True)


def top_components(row: pd.Series) -> list[tuple[str, float]]:
    pairs = [(column, float(row.get(column, np.nan))) for column in COMPONENT_COLUMNS]
    pairs = [(column, value) for column, value in pairs if not pd.isna(value)]
    return sorted(pairs, key=lambda item: item[1], reverse=True)
