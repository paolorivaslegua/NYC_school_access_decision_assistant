from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from shapely.geometry import Point

from . import config
from .utils import (
    current_iso_timestamp,
    find_columns_by_keywords,
    haversine_miles,
    mean_of_available,
    min_max_scale,
    normalize_column_names,
    pick_column,
    safe_json_dumps,
    serves_grade,
    to_numeric_series,
)


REQUEST_HEADERS = {
    "User-Agent": "nyc-school-access-decision-assistant/1.0",
}

QUALITY_RATING_MAP = {
    "Excellent": 100.0,
    "Good": 80.0,
    "Fair": 60.0,
    "Needs Improvement": 35.0,
    "Poor": 20.0,
}


@dataclass
class StructuredArtifacts:
    school_master: pd.DataFrame
    district_context: pd.DataFrame
    area_grade_table: pd.DataFrame


def _download_to_path(url: str, path: str | Any, refresh: bool = False, timeout: int = 60) -> None:
    target = config.BASE_DIR / path if isinstance(path, str) else path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not refresh:
        return
    response = requests.get(url, timeout=timeout, headers=REQUEST_HEADERS)
    response.raise_for_status()
    target.write_bytes(response.content)


def _read_html(url: str, timeout: int = 60) -> str:
    response = requests.get(url, timeout=timeout, headers=REQUEST_HEADERS)
    response.raise_for_status()
    return response.text


def _scrape_download_link(
    page_url: str,
    required_keywords: list[str],
    suffixes: tuple[str, ...] = (".xlsx", ".xls", ".csv"),
    fallback_url: str | None = None,
) -> str:
    html = _read_html(page_url)
    soup = BeautifulSoup(html, "lxml")
    candidates: list[str] = []
    for anchor in soup.select("a[href]"):
        href = urljoin(page_url, anchor.get("href", ""))
        anchor_text = f"{anchor.get_text(' ', strip=True)} {href}".lower()
        if not href.lower().endswith(suffixes):
            continue
        if all(keyword.lower() in anchor_text for keyword in required_keywords):
            candidates.append(href)
    if candidates:
        return candidates[0]
    if fallback_url:
        return fallback_url
    raise RuntimeError(f"Could not find a download link on {page_url} matching {required_keywords}.")


def _download_excel_from_page(
    page_url: str,
    target_path: Any,
    required_keywords: list[str],
    refresh: bool = False,
    fallback_url: str | None = None,
) -> None:
    if target_path.exists() and not refresh:
        return
    url = _scrape_download_link(page_url, required_keywords=required_keywords, fallback_url=fallback_url)
    _download_to_path(url, target_path, refresh=True)


def _load_gdf(path: Any) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf.to_crs("EPSG:4326")


def _load_csv(path: Any) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def _load_excel(path: Any) -> pd.DataFrame:
    return pd.read_excel(path)


def _load_excel_sheet(path: Any, sheet_name: str, skiprows: int = 0) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name, skiprows=skiprows)


def _standardize_borough(value: Any) -> str:
    raw = str(value).strip()
    mapping = {
        "K": "Brooklyn",
        "R": "Staten Island",
        "Q": "Queens",
        "X": "Bronx",
        "M": "Manhattan",
        "brooklyn": "Brooklyn",
        "queens": "Queens",
        "bronx": "Bronx",
        "manhattan": "Manhattan",
        "staten island": "Staten Island",
        "richmond": "Staten Island",
    }
    return mapping.get(raw.lower(), raw.title() if raw else "")


def _normalize_grade_label(value: Any) -> str:
    raw = str(value).strip().upper()
    grade_map = {
        "0K": "K",
        "K": "K",
        "KG": "K",
        "KINDERGARTEN": "K",
        "01": "1",
        "02": "2",
        "03": "3",
        "04": "4",
        "05": "5",
        "06": "6",
        "07": "7",
        "08": "8",
        "09": "9",
        "10": "10",
        "11": "11",
        "12": "12",
        "PK": "PK",
        "3K": "3K",
    }
    if raw in grade_map:
        return grade_map[raw]
    if raw.isdigit():
        return str(int(raw))
    return raw


def _infer_school_type(row: pd.Series) -> tuple[str, bool]:
    values = " | ".join(str(value) for value in row.values if value is not None).lower()
    if "charter" in values:
        return "charter", True
    return "district_public", False


def _infer_data_confidence(row: pd.Series) -> str:
    observed = row.notna().sum()
    total = len(row)
    ratio = observed / total if total else 0.0
    if ratio >= 0.75:
        return "high"
    if ratio >= 0.45:
        return "medium"
    return "low"


def _find_dbn_column(df: pd.DataFrame) -> str | None:
    return pick_column(df.columns, ["dbn", "ats_system_code", "system_code"], contains=["dbn"])


def _aggregate_numeric_block(
    df: pd.DataFrame,
    dbn_column: str | None,
    include_keywords: list[str],
    summary_column: str,
    feature_column: str,
    exclude_keywords: list[str] | None = None,
) -> pd.DataFrame:
    if df.empty or not dbn_column:
        return pd.DataFrame(columns=["dbn", summary_column, feature_column])
    numeric_columns = []
    for column in find_columns_by_keywords(df.columns, include_keywords, exclude_keywords):
        converted = to_numeric_series(df[column])
        if converted.notna().sum() == 0:
            continue
        df[column] = converted
        numeric_columns.append(column)
    if not numeric_columns:
        return pd.DataFrame(columns=["dbn", summary_column, feature_column])
    grouped = df[[dbn_column, *numeric_columns]].copy()
    grouped[dbn_column] = grouped[dbn_column].astype(str).str.strip()
    grouped = grouped.groupby(dbn_column, as_index=False).mean(numeric_only=True)
    grouped[summary_column] = grouped[numeric_columns].mean(axis=1, skipna=True)
    grouped[feature_column] = grouped[numeric_columns].apply(
        lambda row: safe_json_dumps(
            {
                column: float(row[column])
                for column in numeric_columns
                if pd.notna(row[column])
            }
        ),
        axis=1,
    )
    grouped = grouped.rename(columns={dbn_column: "dbn"})
    return grouped[["dbn", summary_column, feature_column]]


def _candidate_downloads(refresh: bool = False) -> None:
    _download_to_path(config.SOURCES["nta_geojson_url"], config.NTA_GEOJSON_PATH, refresh=refresh)
    _download_to_path(config.SOURCES["nta_demographics_url"], config.NTA_DEMOGRAPHICS_PATH, refresh=refresh)
    _download_to_path(config.SOURCES["school_districts_url"], config.SCHOOL_DISTRICTS_GEOJSON_PATH, refresh=refresh)
    _download_to_path(config.SOURCES["school_locations_url"], config.SCHOOL_LOCATIONS_PATH, refresh=refresh)
    _download_to_path(config.SOURCES["school_points_url"], config.SCHOOL_POINTS_PATH, refresh=refresh)
    _download_excel_from_page(
        config.SOURCES["test_results_page"],
        config.TEST_RESULTS_PATH,
        required_keywords=["school"],
        refresh=refresh,
    )
    _download_excel_from_page(
        config.SOURCES["attendance_page"],
        config.ATTENDANCE_PATH,
        required_keywords=["school"],
        refresh=refresh,
    )
    _download_excel_from_page(
        config.SOURCES["school_quality_page"],
        config.SCHOOL_QUALITY_PATH,
        required_keywords=["elementary"],
        refresh=refresh,
    )
    _download_excel_from_page(
        config.SOURCES["demographic_snapshot_page"],
        config.DEMOGRAPHICS_PATH,
        required_keywords=["demographic"],
        refresh=refresh,
        fallback_url=config.SOURCES["demographic_snapshot_excel_url"],
    )
    _download_to_path(config.SOURCES["class_size_excel_url"], config.CLASS_SIZE_PATH, refresh=refresh)
    if not config.DISTRICT_SUMMARY_INDEX_PATH.exists() or refresh:
        html = _read_html(config.SOURCES["district_summaries_page"])
        config.DISTRICT_SUMMARY_INDEX_PATH.write_text(html, encoding="utf-8")


def _nta_geography() -> gpd.GeoDataFrame:
    nta_gdf = _load_gdf(config.NTA_GEOJSON_PATH)
    nta_gdf = normalize_column_names(nta_gdf)
    nta_id_col = pick_column(nta_gdf.columns, ["ntacode", "nta2020", "ntaid"], contains=["nta"])
    nta_name_col = pick_column(nta_gdf.columns, ["ntaname", "nta_name", "name"], contains=["name"])
    borough_col = pick_column(nta_gdf.columns, ["boroname", "borough"], contains=["boro"])
    if not nta_id_col or not nta_name_col:
        raise ValueError("NTA geography is missing NTA identifier columns.")
    nta_gdf["nta_id"] = nta_gdf[nta_id_col].astype(str)
    nta_gdf["nta_name"] = nta_gdf[nta_name_col].astype(str)
    nta_gdf["borough"] = nta_gdf[borough_col].apply(_standardize_borough) if borough_col else ""
    return nta_gdf[["nta_id", "nta_name", "borough", "geometry"]].drop_duplicates("nta_id")


def _district_geography() -> gpd.GeoDataFrame:
    district_gdf = _load_gdf(config.SCHOOL_DISTRICTS_GEOJSON_PATH)
    district_gdf = normalize_column_names(district_gdf)
    district_col = pick_column(district_gdf.columns, ["schooldist", "district", "dist"], contains=["district"])
    if not district_col:
        raise ValueError("District geography is missing district code columns.")
    district_gdf["district"] = (
        district_gdf[district_col]
        .astype(str)
        .str.extract(r"(\d+)", expand=False)
        .fillna(district_gdf[district_col].astype(str))
        .str.zfill(2)
    )
    return district_gdf[["district", "geometry"]].drop_duplicates("district")


def _school_base_table() -> pd.DataFrame:
    locations = normalize_column_names(_load_csv(config.SCHOOL_LOCATIONS_PATH))
    points = normalize_column_names(_load_gdf(config.SCHOOL_POINTS_PATH))
    dbn_col = _find_dbn_column(locations)
    points_dbn_col = _find_dbn_column(points)
    if dbn_col is None:
        raise ValueError("School locations data is missing a DBN column.")
    if points_dbn_col:
        points["dbn"] = points[points_dbn_col].astype(str)
        points["longitude_point"] = points.geometry.x
        points["latitude_point"] = points.geometry.y
        point_fields = points[["dbn", "longitude_point", "latitude_point"]].drop_duplicates("dbn")
        locations["dbn"] = locations[dbn_col].astype(str)
        locations = locations.merge(point_fields, on="dbn", how="left")
    else:
        locations["dbn"] = locations[dbn_col].astype(str)
    name_col = pick_column(locations.columns, ["school_name", "location_name", "name"], contains=["name"])
    district_col = pick_column(
        locations.columns,
        ["geographic_district_code", "district", "school_district", "schooldist"],
        contains=["district"],
    )
    borough_col = pick_column(locations.columns, ["borough", "boro"], contains=["borough"])
    grade_min_col = pick_column(
        locations.columns,
        ["grade_range_low", "grade_low", "lowest_grade", "gradespanmin"],
        contains=["grade", "low"],
    )
    grade_max_col = pick_column(
        locations.columns,
        ["grade_range_high", "grade_high", "highest_grade", "gradespanmax"],
        contains=["grade", "high"],
    )
    grades_served_col = pick_column(locations.columns, ["grades_served", "grades"], contains=["grade"])
    lat_col = pick_column(locations.columns, ["latitude"], contains=["lat"])
    lon_col = pick_column(locations.columns, ["longitude"], contains=["lon"])
    accessibility_col = pick_column(
        locations.columns,
        ["wheelchair_accessible", "accessibility", "building_accessibility"],
        contains=["access"],
    )
    school_type_col = pick_column(
        locations.columns,
        ["school_type", "managed_by_name", "managed_by", "subtype"],
        contains=["type"],
    )

    raw_district = (
        locations[district_col].astype(str).str.extract(r"(\d+)", expand=False)
        if district_col
        else pd.Series(index=locations.index, dtype="object")
    )
    district_numeric = pd.to_numeric(raw_district, errors="coerce")
    normalized_district = pd.Series(np.where(
        district_numeric.between(1, 32, inclusive="both"),
        district_numeric.astype("Int64").astype(str).str.zfill(2),
        np.nan,
    ))

    base = pd.DataFrame(
        {
            "dbn": locations["dbn"].astype(str),
            "school_name": locations[name_col].astype(str) if name_col else locations["dbn"].astype(str),
            "district": normalized_district,
            "borough": locations[borough_col].apply(_standardize_borough) if borough_col else "",
            "grade_min": locations[grade_min_col].apply(_normalize_grade_label) if grade_min_col else "",
            "grade_max": locations[grade_max_col].apply(_normalize_grade_label) if grade_max_col else "",
            "grades_served": locations[grades_served_col].astype(str) if grades_served_col else "",
            "latitude": to_numeric_series(locations[lat_col]) if lat_col else np.nan,
            "longitude": to_numeric_series(locations[lon_col]) if lon_col else np.nan,
            "accessibility": locations[accessibility_col].astype(str) if accessibility_col else "",
            "school_type_source": locations[school_type_col].astype(str) if school_type_col else "",
        }
    )
    if "latitude_point" in locations.columns:
        base["latitude"] = base["latitude"].fillna(to_numeric_series(locations["latitude_point"]))
        base["longitude"] = base["longitude"].fillna(to_numeric_series(locations["longitude_point"]))

    school_type_flags = base.apply(_infer_school_type, axis=1, result_type="expand")
    school_type_flags.columns = ["school_type", "charter_flag"]
    base = pd.concat([base, school_type_flags], axis=1)
    base = base.drop_duplicates("dbn")
    base = base[base["latitude"].notna() & base["longitude"].notna()].copy()
    base["geometry"] = [Point(lon, lat) for lon, lat in zip(base["longitude"], base["latitude"], strict=True)]
    school_gdf = gpd.GeoDataFrame(base, geometry="geometry", crs="EPSG:4326")
    return school_gdf


def _supporting_datasets() -> dict[str, pd.DataFrame]:
    datasets: dict[str, pd.DataFrame] = {}

    try:
        test_frames = []
        for sheet_name in ["ELA - All", "Math - All"]:
            test_frames.append(_load_excel_sheet(config.TEST_RESULTS_PATH, sheet_name=sheet_name))
        datasets["test_results"] = normalize_column_names(pd.concat(test_frames, ignore_index=True))
    except Exception:
        datasets["test_results"] = pd.DataFrame()

    try:
        datasets["attendance"] = normalize_column_names(
            _load_excel_sheet(config.ATTENDANCE_PATH, sheet_name="All Students")
        )
    except Exception:
        datasets["attendance"] = pd.DataFrame()

    try:
        quality_df = _load_excel_sheet(config.SCHOOL_QUALITY_PATH, sheet_name="Summary", skiprows=3)
        quality_df = quality_df.dropna(how="all")
        quality_df = quality_df[quality_df["DBN"].notna()].copy()
        rating_columns = [
            column
            for column in quality_df.columns
            if "Rating" in str(column)
        ]
        for column in rating_columns:
            quality_df[column] = quality_df[column].replace(QUALITY_RATING_MAP)
        datasets["school_quality"] = normalize_column_names(quality_df)
    except Exception:
        datasets["school_quality"] = pd.DataFrame()

    try:
        demographics_df = _load_excel_sheet(config.DEMOGRAPHICS_PATH, sheet_name="School")
        demographics_df = demographics_df.dropna(how="all")
        demographics_df = demographics_df[demographics_df["DBN"].notna()].copy()
        datasets["demographics"] = normalize_column_names(demographics_df)
    except Exception:
        datasets["demographics"] = pd.DataFrame()

    try:
        class_df = _load_excel_sheet(config.CLASS_SIZE_PATH, sheet_name="K-8 Avg", skiprows=7)
        class_df = class_df.dropna(how="all")
        class_df = class_df[class_df["DBN"].notna()].copy()
        datasets["class_size"] = normalize_column_names(class_df)
    except Exception:
        datasets["class_size"] = pd.DataFrame()

    return datasets


def _school_feature_blocks(datasets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    feature_blocks: dict[str, pd.DataFrame] = {}
    test_dbn = _find_dbn_column(datasets["test_results"])
    quality_dbn = _find_dbn_column(datasets["school_quality"])
    attendance_dbn = _find_dbn_column(datasets["attendance"])
    demographics_dbn = _find_dbn_column(datasets["demographics"])
    class_dbn = _find_dbn_column(datasets["class_size"])

    quality_blocks = [
        _aggregate_numeric_block(
            datasets["school_quality"].copy(),
            quality_dbn,
            include_keywords=["impact", "performance", "survey", "leadership", "instruction", "environment", "family", "school_percent_positive", "student"],
            summary_column="quality_index_school_quality",
            feature_column="quality_features_school_quality",
            exclude_keywords=["district", "citywide"],
        ),
        _aggregate_numeric_block(
            datasets["attendance"].copy(),
            attendance_dbn,
            include_keywords=["attendance", "absentee", "present"],
            summary_column="attendance_index",
            feature_column="attendance_features",
        ),
        _aggregate_numeric_block(
            datasets["test_results"].copy(),
            test_dbn,
            include_keywords=["ela", "math", "level", "proficient", "performance"],
            summary_column="test_results_index",
            feature_column="test_features",
            exclude_keywords=["district", "all students"],
        ),
    ]
    quality = None
    for block in quality_blocks:
        if block.empty:
            continue
        if quality is None:
            quality = block
        else:
            quality = quality.merge(block, on="dbn", how="outer")
    if quality is None:
        quality = pd.DataFrame(columns=["dbn"])
    quality["quality_index"] = quality[
        [column for column in quality.columns if column.endswith("_index")]
    ].mean(axis=1, skipna=True)
    quality["quality_features"] = quality.apply(
        lambda row: safe_json_dumps(
            {
                "school_quality": row.get("quality_index_school_quality"),
                "attendance": row.get("attendance_index"),
                "achievement": row.get("test_results_index"),
            }
        ),
        axis=1,
    )
    feature_blocks["quality"] = quality[["dbn", "quality_index", "quality_features"]]

    class_size = _aggregate_numeric_block(
        datasets["class_size"].copy(),
        class_dbn,
        include_keywords=["average_class_size", "minimum_class_size", "maximum_class_size"],
        summary_column="median_class_size",
        feature_column="class_size_features",
    )
    feature_blocks["class_size"] = class_size

    demographics = datasets["demographics"].copy()
    ell = _aggregate_numeric_block(
        demographics.copy(),
        demographics_dbn,
        include_keywords=["ell", "english_language_learner", "english_language_learners", "multilingual"],
        summary_column="ell_support_raw",
        feature_column="ell_features",
    )
    special_ed = _aggregate_numeric_block(
        demographics.copy(),
        demographics_dbn,
        include_keywords=["disabil", "special education", "swd"],
        summary_column="special_ed_support_raw",
        feature_column="special_ed_features",
    )
    feature_blocks["ell"] = ell
    feature_blocks["special_ed"] = special_ed
    return feature_blocks


def _spatially_enrich_school_master(school_gdf: gpd.GeoDataFrame, nta_gdf: gpd.GeoDataFrame, district_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    school_nta = gpd.sjoin(
        school_gdf,
        nta_gdf[["nta_id", "nta_name", "borough", "geometry"]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")
    school_district = gpd.sjoin(
        school_nta,
        district_gdf[["district", "geometry"]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")
    district_candidates = [column for column in ["district_right", "district_left", "district"] if column in school_district.columns]
    borough_candidates = [column for column in ["borough_right", "borough_left", "borough"] if column in school_district.columns]
    if district_candidates:
        school_district["district"] = school_district[district_candidates].bfill(axis=1).iloc[:, 0].astype(str).str.zfill(2)
    else:
        school_district["district"] = ""
    if borough_candidates:
        school_district["borough"] = school_district[borough_candidates].bfill(axis=1).iloc[:, 0]
    else:
        school_district["borough"] = ""
    return school_district


def _district_summary_links() -> dict[str, str]:
    if not config.DISTRICT_SUMMARY_INDEX_PATH.exists():
        return {}
    soup = BeautifulSoup(config.DISTRICT_SUMMARY_INDEX_PATH.read_text(encoding="utf-8"), "lxml")
    links: dict[str, str] = {}
    for anchor in soup.select("a[href]"):
        href = urljoin(config.SOURCES["district_summaries_page"], anchor.get("href", ""))
        text = anchor.get_text(" ", strip=True)
        match = re.search(r"district\s+(\d{1,2})", f"{text} {href}", re.IGNORECASE)
        if match:
            links[match.group(1).zfill(2)] = href
    return links


def _district_context(school_master: pd.DataFrame) -> pd.DataFrame:
    district_links = _district_summary_links()
    grouped = (
        school_master.groupby("district", as_index=False)
        .agg(
            district_school_count=("dbn", "nunique"),
            district_charter_count=("charter_flag", "sum"),
            district_quality_index=("quality_index", "mean"),
            district_class_size=("median_class_size", "mean"),
            district_ell_support=("ell_support_raw", "mean"),
            district_special_ed_support=("special_ed_support_raw", "mean"),
        )
    )
    grouped["district_summary_url"] = grouped["district"].map(district_links).fillna(config.SOURCES["district_summaries_page"])
    grouped["district_quality_score"] = min_max_scale(grouped["district_quality_index"])
    grouped["district_class_size_score"] = min_max_scale(grouped["district_class_size"], invert=True)
    grouped["district_ell_score"] = min_max_scale(grouped["district_ell_support"])
    grouped["district_special_ed_score"] = min_max_scale(grouped["district_special_ed_support"])
    grouped["data_as_of"] = current_iso_timestamp()
    return grouped


def _nta_affordability_proxy(nta_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    demographics = normalize_column_names(_load_csv(config.NTA_DEMOGRAPHICS_PATH))
    nta_id_col = pick_column(demographics.columns, ["ntacode", "nta_code", "nta2020"], contains=["nta"])
    nta_name_col = pick_column(demographics.columns, ["ntaname", "nta_name", "name"], contains=["name"])
    borough_col = pick_column(demographics.columns, ["boroname", "borough"], contains=["boro"])
    rent_col = pick_column(
        demographics.columns,
        ["median_gross_rent", "med_gross_rent", "medgrossrent"],
        contains=["rent"],
    )
    affordability = pd.DataFrame(
        {
            "nta_id": demographics[nta_id_col].astype(str) if nta_id_col else "",
            "nta_name_demo": demographics[nta_name_col].astype(str) if nta_name_col else "",
            "borough": demographics[borough_col].apply(_standardize_borough) if borough_col else "",
            "overall_median_gross_rent": to_numeric_series(demographics[rent_col]) if rent_col else np.nan,
        }
    )
    affordability = affordability.drop_duplicates("nta_id")
    nta_lookup = nta_gdf[["nta_id", "nta_name", "borough"]].drop_duplicates("nta_id")
    affordability = nta_lookup.merge(affordability, on=["nta_id", "borough"], how="left")

    b25031 = requests.get(config.SOURCES["census_b25031_url"], timeout=60, headers=REQUEST_HEADERS)
    b25064 = requests.get(config.SOURCES["census_b25064_url"], timeout=60, headers=REQUEST_HEADERS)
    b25031.raise_for_status()
    b25064.raise_for_status()
    b25031_rows = pd.DataFrame(b25031.json()[1:], columns=b25031.json()[0])
    b25064_rows = pd.DataFrame(b25064.json()[1:], columns=b25064.json()[0])
    b25031_rows = b25031_rows.loc[:, ~b25031_rows.columns.duplicated()].copy()
    b25064_rows = b25064_rows.loc[:, ~b25064_rows.columns.duplicated()].copy()
    bedroom_cols = {
        "rent_proxy_1_br": "B25031_003E",
        "rent_proxy_2_br": "B25031_004E",
        "rent_proxy_3_plus_br": "B25031_005E",
    }
    ratios = b25031_rows.merge(b25064_rows, on=["NAME", "state", "county"], how="left")
    ratios["borough"] = ratios["NAME"].astype(str).str.replace(", New York", "", regex=False).map(config.COUNTY_TO_BOROUGH)
    ratios["overall"] = to_numeric_series(ratios["B25064_001E"]).replace(0, np.nan)
    ratio_lookup = {}
    for output_col, census_col in bedroom_cols.items():
        ratios[output_col] = to_numeric_series(ratios[census_col]) / ratios["overall"]
        ratio_lookup[output_col] = ratios.set_index("borough")[output_col].to_dict()
    borough_overall_lookup = ratios.set_index("borough")["overall"].to_dict()
    citywide_defaults = {
        output_col: mean_of_available(ratio_lookup[output_col].values()) or 1.0
        for output_col in bedroom_cols
    }
    affordability["overall_median_gross_rent"] = affordability["overall_median_gross_rent"].fillna(
        affordability["borough"].map(borough_overall_lookup)
    )
    affordability["rent_proxy_confidence"] = np.where(
        affordability["overall_median_gross_rent"].notna(),
        np.where(affordability["nta_name_demo"].notna(), "medium", "low"),
        "low",
    )
    for output_col in bedroom_cols:
        affordability[output_col] = affordability["overall_median_gross_rent"] * affordability["borough"].map(ratio_lookup[output_col])
        affordability[output_col] = affordability[output_col].fillna(
            affordability["overall_median_gross_rent"] * citywide_defaults[output_col]
        )
    return affordability


def _nta_district_overlap(nta_gdf: gpd.GeoDataFrame, district_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    projected_nta = nta_gdf.to_crs("EPSG:2263")
    projected_district = district_gdf.to_crs("EPSG:2263")
    overlap = gpd.overlay(
        projected_nta[["nta_id", "nta_name", "borough", "geometry"]],
        projected_district[["district", "geometry"]],
        how="intersection",
    )
    overlap["area"] = overlap.geometry.area
    overlap = overlap.sort_values(["nta_id", "area"], ascending=[True, False])
    grouped = overlap.groupby("nta_id", as_index=False).agg(
        district_list=("district", lambda values: list(dict.fromkeys(str(value).zfill(2) for value in values))),
        primary_district=("district", lambda values: str(next(iter(values), "")).zfill(2)),
    )
    grouped["multi_district_flag"] = grouped["district_list"].apply(lambda values: len(values) > 1)
    grouped["district_list_json"] = grouped["district_list"].apply(safe_json_dumps)
    return grouped


def _school_master(refresh: bool = False) -> pd.DataFrame:
    _candidate_downloads(refresh=refresh)
    nta_gdf = _nta_geography()
    district_gdf = _district_geography()
    school_gdf = _school_base_table()
    school_gdf = _spatially_enrich_school_master(school_gdf, nta_gdf, district_gdf)
    supporting = _supporting_datasets()
    feature_blocks = _school_feature_blocks(supporting)
    school_master = pd.DataFrame(school_gdf.drop(columns="geometry"))
    for block in feature_blocks.values():
        school_master = school_master.merge(block, on="dbn", how="left")
    for column in ["quality_index", "median_class_size", "ell_support_raw", "special_ed_support_raw"]:
        school_master[column] = to_numeric_series(school_master[column])
    school_master["grade_min"] = school_master["grade_min"].replace({"": np.nan}).fillna("K")
    school_master["grade_max"] = school_master["grade_max"].replace({"": np.nan}).fillna("5")
    school_master = school_master[
        school_master.apply(
            lambda row: any(serves_grade(row["grade_min"], row["grade_max"], grade) for grade in config.GRADE_ORDER),
            axis=1,
        )
    ].copy()
    school_master["quality_index"] = school_master["quality_index"].fillna(school_master["quality_index"].median())
    school_master["median_class_size"] = school_master["median_class_size"].fillna(school_master["median_class_size"].median())
    school_master["ell_support_raw"] = school_master["ell_support_raw"].fillna(school_master["ell_support_raw"].median())
    school_master["special_ed_support_raw"] = school_master["special_ed_support_raw"].fillna(school_master["special_ed_support_raw"].median())
    school_master["data_confidence"] = school_master.apply(_infer_data_confidence, axis=1)
    school_master["source_timestamp"] = current_iso_timestamp()
    required = [
        "dbn",
        "school_name",
        "school_type",
        "charter_flag",
        "borough",
        "district",
        "grade_min",
        "grade_max",
        "grades_served",
        "latitude",
        "longitude",
        "nta_id",
        "nta_name",
        "accessibility",
        "quality_features",
        "class_size_features",
        "ell_features",
        "special_ed_features",
        "data_confidence",
    ]
    for column in required:
        if column not in school_master.columns:
            school_master[column] = "" if column.endswith("features") or column in {"accessibility", "nta_id", "nta_name"} else np.nan
    school_master.to_csv(config.SCHOOL_MASTER_PATH, index=False)
    return school_master


def _select_example_schools(accessible_schools: pd.DataFrame) -> list[dict[str, Any]]:
    if accessible_schools.empty:
        return []
    ranked = accessible_schools.copy()
    ranked["example_rank_score"] = (
        ranked["quality_index"].fillna(0) * 0.45
        + min_max_scale(ranked["median_class_size"], invert=True) * 0.2
        + min_max_scale(ranked["ell_support_raw"]) * 0.15
        + min_max_scale(ranked["special_ed_support_raw"]) * 0.15
        + min_max_scale(ranked["distance_miles"], invert=True) * 0.05
    )
    ranked = ranked.sort_values("example_rank_score", ascending=False).head(config.TOP_EXAMPLE_SCHOOLS)
    return [
        {
            "dbn": row["dbn"],
            "school_name": row["school_name"],
            "district": row["district"],
            "school_type": row["school_type"],
            "distance_miles": round(float(row["distance_miles"]), 2),
            "quality_index": round(float(row["quality_index"]), 1),
            "average_class_size": round(float(row["median_class_size"]), 1) if pd.notna(row["median_class_size"]) else None,
        }
        for _, row in ranked.iterrows()
    ]


def _area_grade_table(
    school_master: pd.DataFrame,
    district_context: pd.DataFrame,
) -> pd.DataFrame:
    nta_gdf = _nta_geography()
    district_gdf = _district_geography()
    affordability = _nta_affordability_proxy(nta_gdf)
    overlap = _nta_district_overlap(nta_gdf, district_gdf)
    nta_meta = nta_gdf.merge(overlap, on="nta_id", how="left").merge(affordability, on=["nta_id", "nta_name", "borough"], how="left")
    centroids = nta_meta.copy()
    projected = nta_meta.to_crs("EPSG:2263")
    projected_centroids = gpd.GeoSeries(projected.geometry.centroid, crs="EPSG:2263").to_crs("EPSG:4326")
    centroids["centroid_latitude"] = projected_centroids.y
    centroids["centroid_longitude"] = projected_centroids.x

    rows: list[dict[str, Any]] = []
    for _, nta_row in centroids.iterrows():
        district_list = nta_row.get("district_list") or []
        for grade in config.GRADE_ORDER:
            eligible = school_master[
                school_master.apply(
                    lambda row: serves_grade(row["grade_min"], row["grade_max"], grade),
                    axis=1,
                )
            ].copy()
            eligible["distance_miles"] = eligible.apply(
                lambda row: haversine_miles(
                    float(nta_row["centroid_latitude"]),
                    float(nta_row["centroid_longitude"]),
                    float(row["latitude"]),
                    float(row["longitude"]),
                ),
                axis=1,
            )
            accessible = eligible[
                (eligible["distance_miles"] <= config.ACCESS_RADIUS_MILES)
                | (eligible["nta_id"] == nta_row["nta_id"])
                | (eligible["district"].isin(district_list))
            ].copy()
            if accessible.empty:
                accessible = eligible.nsmallest(10, "distance_miles").copy()
            nearest = accessible.nsmallest(config.TOP_NEAREST_SCHOOLS, "distance_miles")
            local_focus = accessible.nsmallest(max(5, config.TOP_NEAREST_SCHOOLS), "distance_miles")
            matching_district_context = district_context[district_context["district"].isin(district_list)].copy()
            district_quality = matching_district_context["district_quality_score"].mean()
            district_ell = matching_district_context["district_ell_score"].mean()
            district_special_ed = matching_district_context["district_special_ed_score"].mean()
            district_class_size = matching_district_context["district_class_size_score"].mean()
            quality_raw = mean_of_available([local_focus["quality_index"].mean(), district_quality])
            class_size_raw = mean_of_available([local_focus["median_class_size"].mean(), district_class_size])
            ell_raw = mean_of_available([local_focus["ell_support_raw"].mean(), district_ell])
            special_ed_raw = mean_of_available([local_focus["special_ed_support_raw"].mean(), district_special_ed])
            rows.append(
                {
                    "nta_id": nta_row["nta_id"],
                    "nta_name": nta_row["nta_name"],
                    "borough": nta_row["borough"],
                    "primary_district": nta_row["primary_district"],
                    "district_list": district_list,
                    "district_list_json": nta_row["district_list_json"],
                    "multi_district_flag": bool(nta_row.get("multi_district_flag", False)),
                    "grade_level": grade,
                    "overall_median_gross_rent": nta_row.get("overall_median_gross_rent"),
                    "rent_proxy_1_br": nta_row.get("rent_proxy_1_br"),
                    "rent_proxy_2_br": nta_row.get("rent_proxy_2_br"),
                    "rent_proxy_3_plus_br": nta_row.get("rent_proxy_3_plus_br"),
                    "rent_proxy_confidence": nta_row.get("rent_proxy_confidence", "low"),
                    "accessible_school_count": int(accessible["dbn"].nunique()),
                    "accessible_charter_count": int(accessible["charter_flag"].sum()),
                    "quality_raw": quality_raw,
                    "class_size_raw": class_size_raw,
                    "class_size_range_low": float(local_focus["median_class_size"].dropna().quantile(0.25))
                    if not local_focus["median_class_size"].dropna().empty
                    else np.nan,
                    "class_size_range_high": float(local_focus["median_class_size"].dropna().quantile(0.75))
                    if not local_focus["median_class_size"].dropna().empty
                    else np.nan,
                    "ell_support_raw": ell_raw,
                    "special_ed_support_raw": special_ed_raw,
                    "commute_proxy_minutes": float(nearest["distance_miles"].median() * config.PROXY_MINUTES_PER_MILE) if not nearest.empty else np.nan,
                    "example_schools": safe_json_dumps(_select_example_schools(accessible)),
                    "district_context_urls": safe_json_dumps(
                        matching_district_context["district_summary_url"].dropna().astype(str).unique().tolist()
                    ),
                    "data_confidence": "high"
                    if local_focus["quality_index"].notna().sum() >= 3
                    else "medium",
                }
            )
    area_grade = pd.DataFrame(rows)
    area_grade["quality_score"] = min_max_scale(area_grade["quality_raw"])
    area_grade["class_size_score"] = min_max_scale(area_grade["class_size_raw"], invert=True)
    area_grade["school_density_score"] = min_max_scale(area_grade["accessible_school_count"])
    area_grade["commute_score_base"] = min_max_scale(area_grade["commute_proxy_minutes"], invert=True)
    area_grade["ell_support_score"] = min_max_scale(area_grade["ell_support_raw"])
    area_grade["special_ed_support_score"] = min_max_scale(area_grade["special_ed_support_raw"])
    area_grade["charter_access_score"] = min_max_scale(area_grade["accessible_charter_count"])
    area_grade["quality_score_k2"] = np.where(
        area_grade["grade_level"].isin(["K", "1", "2"]),
        area_grade["quality_score"],
        area_grade["quality_score"],
    )
    area_grade["quality_score_3_5"] = np.where(
        area_grade["grade_level"].isin(["3", "4", "5"]),
        area_grade["quality_score"],
        area_grade["quality_score"] * 0.95,
    )
    area_grade["source_timestamp"] = current_iso_timestamp()
    area_grade.to_csv(config.AREA_GRADE_PATH, index=False)
    return area_grade


def build_structured_artifacts(refresh: bool = False) -> StructuredArtifacts:
    config.ensure_directories()
    school_master = _school_master(refresh=refresh)
    district_context = _district_context(school_master)
    district_context.to_csv(config.DISTRICT_CONTEXT_PATH, index=False)
    area_grade_table = _area_grade_table(school_master=school_master, district_context=district_context)
    return StructuredArtifacts(
        school_master=school_master,
        district_context=district_context,
        area_grade_table=area_grade_table,
    )
