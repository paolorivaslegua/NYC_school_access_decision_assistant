from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from dotenv import load_dotenv


@dataclass
class CitationRecord:
    chunk_id: str
    title: str
    source_url: str
    topic: str
    snippet: str = ""


@dataclass
class UserPreferences:
    monthly_budget: float
    desired_bedrooms: str
    preferred_boroughs: list[str]
    max_commute_tolerance: int
    grade_level: str
    prioritize_school_quality: bool = False
    prioritize_small_class_size: bool = False
    needs_ell_support: bool = False
    needs_special_education_support: bool = False
    wants_charter_options: bool = False

    def cleaned_boroughs(self) -> list[str]:
        boroughs = [borough.strip() for borough in self.preferred_boroughs if borough.strip()]
        if not boroughs:
            return ["All boroughs"]
        return boroughs

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RecommendationRecord:
    nta_id: str
    nta_name: str
    neighborhood_label: str
    borough: str
    primary_district: str
    district_list: list[str]
    fit_score: float
    fit_band: str
    fit_percentile: float
    confidence_label: str
    component_scores: dict[str, float]
    component_labels: dict[str, str]
    class_size_range: dict[str, Any]
    top_reasons: list[str]
    tradeoffs: list[str]
    example_schools: list[dict[str, Any]]
    grounded_summary: str = ""
    policy_notes: list[str] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    retrieved_context: list[dict[str, Any]] = field(default_factory=list)
    disclaimer: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["district_list"] = json.dumps(self.district_list)
        payload["component_scores"] = json.dumps(self.component_scores)
        payload["top_reasons"] = json.dumps(self.top_reasons)
        payload["tradeoffs"] = json.dumps(self.tradeoffs)
        payload["example_schools"] = json.dumps(self.example_schools)
        payload["grounded_summary"] = self.grounded_summary
        payload["policy_notes"] = json.dumps(self.policy_notes)
        payload["citations"] = json.dumps(self.citations)
        payload["caveats"] = json.dumps(self.caveats)
        payload["retrieved_context"] = json.dumps(self.retrieved_context)
        return payload


@dataclass
class ComparisonRecord:
    left_nta_id: str
    right_nta_id: str
    left_nta_name: str
    right_nta_name: str
    summary: str
    left_strengths: list[str]
    right_strengths: list[str]
    policy_watchouts: list[str] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    retrieved_context: list[dict[str, Any]] = field(default_factory=list)
    disclaimer: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["left_strengths"] = json.dumps(self.left_strengths)
        payload["right_strengths"] = json.dumps(self.right_strengths)
        payload["policy_watchouts"] = json.dumps(self.policy_watchouts)
        payload["citations"] = json.dumps(self.citations)
        payload["retrieved_context"] = json.dumps(self.retrieved_context)
        return payload


def load_project_env() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)


def current_iso_timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def slugify(text: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in text)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")


def safe_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True)


def safe_json_loads(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return default


def ensure_columns(df: pd.DataFrame, required_columns: Iterable[str], table_name: str) -> None:
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    normalized_columns: list[str] = []
    seen: dict[str, int] = {}
    for column in df.columns:
        base = slugify(str(column)).replace("_pct_", "_percent_").replace("__", "_")
        if not base:
            base = "column"
        occurrence = seen.get(base, 0)
        normalized = base if occurrence == 0 else f"{base}_{occurrence + 1}"
        seen[base] = occurrence + 1
        normalized_columns.append(normalized)
    normalized_df = df.copy()
    normalized_df.columns = normalized_columns
    return normalized_df


def pick_column(columns: Iterable[str], candidates: Iterable[str], contains: Iterable[str] | None = None) -> str | None:
    lowered = {str(column).lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    if contains:
        for column in columns:
            lowered_column = str(column).lower()
            if all(fragment.lower() in lowered_column for fragment in contains):
                return str(column)
    return None


def find_columns_by_keywords(columns: Iterable[str], include_keywords: Iterable[str], exclude_keywords: Iterable[str] | None = None) -> list[str]:
    include = [keyword.lower() for keyword in include_keywords]
    exclude = [keyword.lower() for keyword in (exclude_keywords or [])]
    matches: list[str] = []
    for column in columns:
        lowered = str(column).lower()
        if include and not any(keyword in lowered for keyword in include):
            continue
        if exclude and any(keyword in lowered for keyword in exclude):
            continue
        matches.append(str(column))
    return matches


def to_numeric_series(series: pd.Series) -> pd.Series:
    if series.dtype.kind in {"i", "u", "f"}:
        return series.astype(float)
    cleaned = (
        series.astype(str)
        .str.replace(r"^[A-Za-z]*<\s*(\d+)$", lambda match: str(max(int(match.group(1)) - 1, 0)), regex=True)
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "N/A": np.nan, "s": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def min_max_scale(series: pd.Series, invert: bool = False) -> pd.Series:
    numeric = to_numeric_series(series).replace([np.inf, -np.inf], np.nan)
    valid = numeric.dropna()
    if valid.empty:
        return pd.Series(np.full(len(series), 50.0), index=series.index)
    min_value = valid.min()
    max_value = valid.max()
    if math.isclose(min_value, max_value):
        scaled = pd.Series(np.full(len(series), 100.0 if not invert else 0.0), index=series.index)
    else:
        scaled = (numeric - min_value) / (max_value - min_value) * 100.0
    scaled = scaled.fillna(valid.mean() if not valid.empty else 50.0)
    if invert:
        scaled = 100.0 - scaled
    return scaled.clip(0.0, 100.0)


def bounded_score(value: float, floor: float = 0.0, ceiling: float = 100.0) -> float:
    return float(max(floor, min(ceiling, value)))


def mean_of_available(values: Iterable[float | int | None]) -> float | None:
    cleaned = [float(value) for value in values if value is not None and not pd.isna(value)]
    if not cleaned:
        return None
    return float(sum(cleaned) / len(cleaned))


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 3958.8
    lat1_rad, lon1_rad = math.radians(lat1), math.radians(lon1)
    lat2_rad, lon2_rad = math.radians(lat2), math.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def write_json_lines(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def read_json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)


def read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    return loaded if isinstance(loaded, dict) else {}


def parse_iso_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def age_in_days(value: Any) -> float | None:
    parsed = parse_iso_timestamp(value)
    if parsed is None:
        return None
    return (datetime.now(UTC) - parsed.astimezone(UTC)).total_seconds() / 86400.0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "exists": False,
            "path": str(path),
            "size_bytes": None,
            "modified_at": None,
            "sha256": None,
        }
    stat = path.stat()
    modified_at = datetime.fromtimestamp(stat.st_mtime, tz=UTC).replace(microsecond=0).isoformat()
    return {
        "exists": True,
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "modified_at": modified_at,
        "sha256": file_sha256(path),
    }


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def to_grade_numeric(grade: str) -> int:
    grade = str(grade).strip().upper()
    if grade in {"K", "0", "KG", "KINDERGARTEN"}:
        return 0
    try:
        return int(grade)
    except ValueError:
        return -1


def serves_grade(grade_min: Any, grade_max: Any, grade: str) -> bool:
    target = to_grade_numeric(grade)
    lower = to_grade_numeric(grade_min)
    upper = to_grade_numeric(grade_max)
    if lower == -1 or upper == -1:
        return False
    return lower <= target <= upper


def expand_district_list(raw_value: Any) -> list[str]:
    parsed = safe_json_loads(raw_value, [])
    if isinstance(parsed, list):
        return [str(item) for item in parsed if str(item).strip()]
    return []


def env_or_default(name: str, default: str) -> str:
    return os.getenv(name, default)
