"""Equal-budget facility attacks and multi-scale resilience analysis.

This module keeps only the formal comparison required for overlapping,
independent and random facility attacks.

Core rules
----------
1. Only facilities with positive baseline OD flow are retained as attack targets
   and demand-reallocation candidates.
2. Facility upper demand is defined within each function and level group:
   high-level facilities use P90 and low-level facilities use P60.  To keep the
   observed baseline feasible, each facility's upper demand is
   ``max(observed_load, group_quantile)``.
3. All three attack scenarios use the same cumulative number of deleted
   facilities at every checkpoint.  The horizontal axis is
   ``q = deleted facilities / all active facilities``.
4. Demand is reassigned first to surviving facilities in the walking isochrone,
   then to additional facilities in the driving isochrone, using a simplified
   Huff weight with an observed-OD prior.
5. The default command writes the precheck outputs only.  Add ``--run-attacks``
   after reviewing the precheck files.

The module intentionally contains no counterfactual-network generation and no
full-attack experiment.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover
    linear_sum_assignment = None

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover
    gpd = None


FUNCTIONS = ["dining", "lifeservice", "medical", "recreation", "schooling", "shoping"]
ALIASES = {"livingservice": "lifeservice", "shopping": "shoping"}
EPS = 1e-10
HIGH_LEVEL_QUANTILE = 0.90
LOW_LEVEL_QUANTILE = 0.60
MATCH_FEATURES = ["source_degree", "original_load", "upper_demand"]

DEFAULT_HIGH_LEVEL_LABELS = [
    "high",
    "higher",
    "high_level",
    "high-level",
    "core",
    "1",
    "一级",
    "高级",
    "高等级",
]
DEFAULT_LOW_LEVEL_LABELS = [
    "low",
    "lower",
    "low_level",
    "low-level",
    "basic",
    "2",
    "二级",
    "低级",
    "低等级",
]

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = (
    PROJECT_DIR
    / "博后二胎"
    / "数据"
    / "输出"
    / "功能网络敏感性_清洗POI_dwell_gt15_all30_cumulative_noexpansion"
)
DEFAULT_BASE = DEFAULT_DATA_ROOT / "03_OCDDP_results"
DEFAULT_OD = DEFAULT_DATA_ROOT / "01_cumulative_purpose_OD" / "by_function"
DEFAULT_OCDDP = DEFAULT_BASE / "ocddp_output"
DEFAULT_FUNCTION_DIR = DEFAULT_BASE / "function_nodes"
DEFAULT_RESIDENCE_NODES = DEFAULT_BASE / "residence_nodes.csv"
DEFAULT_ADMIN_COMMUNITY = PROJECT_DIR / "shp" / "深圳社区.shp"
DEFAULT_FOOT_ISOCHRONE = (
    PROJECT_DIR
    / "等时圈"
    / "等时圈wgs84拆分"
    / "等时圈wgs84拆分"
    / "foot等时圈.shp"
)
DEFAULT_CAR_ISOCHRONE = (
    PROJECT_DIR
    / "等时圈"
    / "等时圈wgs84拆分"
    / "等时圈wgs84拆分"
    / "car等时圈.shp"
)
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "overlap_equal_budget_attack_P90_P60"
DEFAULT_ACCESS_CACHE = PROJECT_DIR / "outputs" / "overlap_equal_budget_access_cache"


def _code_key(value: object) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _norm_function(value: object) -> str:
    text = str(value).strip().lower()
    return ALIASES.get(text, text)


def _normalize_label(value: object) -> str:
    return str(value).strip().lower().replace(" ", "_")


def _bool_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.astype("string").str.strip().str.lower().isin({"1", "true", "yes", "y"})


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    values = np.asarray([lon1, lat1, lon2, lat2], dtype=float)
    if not np.isfinite(values).all():
        return float("nan")
    lon1, lat1, lon2, lat2 = np.radians(values)
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return float(6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def _distance_vector(
    origin_lon: float,
    origin_lat: float,
    lons: np.ndarray,
    lats: np.ndarray,
) -> np.ndarray:
    if not np.isfinite([origin_lon, origin_lat]).all():
        return np.full(lons.shape, np.nan, dtype=float)
    lon1, lat1 = np.radians([origin_lon, origin_lat])
    lon2 = np.radians(lons)
    lat2 = np.radians(lats)
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _read_od(path: Path) -> pd.DataFrame:
    if path.is_dir():
        files = [path / f"{function}.csv" for function in FUNCTIONS if (path / f"{function}.csv").exists()]
        if not files:
            raise FileNotFoundError(f"No function OD CSV files found in {path}")
        frame = pd.concat([_read_od(file) for file in files], ignore_index=True)
        return frame.groupby(
            ["origin", "destination", "function"],
            as_index=False,
            sort=False,
        )["flow"].sum()

    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    aliases = {
        "origin": ["origin_grid", "start_tid", "origin_tid"],
        "destination": ["destination_grid", "end_tid", "destination_tid"],
        "function": ["function_type", "purpose", "inferred_purpose"],
        "flow": ["od_flow", "count", "flow", "weight", "trips"],
    }
    selected: dict[str, str] = {}
    for logical, candidates in aliases.items():
        selected_column = next((column for column in candidates if column in header), None)
        if selected_column is None:
            raise ValueError(f"OD table {path} lacks a column for {logical}: {candidates}")
        selected[logical] = selected_column

    frame = pd.read_csv(
        path,
        usecols=list(selected.values()),
        encoding="utf-8-sig",
    ).rename(columns={value: key for key, value in selected.items()})
    frame["origin"] = pd.to_numeric(frame["origin"], errors="raise").astype(np.int64)
    frame["destination"] = pd.to_numeric(frame["destination"], errors="raise").astype(np.int64)
    frame["function"] = frame["function"].map(_norm_function)
    frame["flow"] = pd.to_numeric(frame["flow"], errors="coerce").fillna(0.0).astype(float)
    frame = frame[frame["flow"] > EPS].copy()
    frame = frame.groupby(
        ["origin", "destination", "function"],
        as_index=False,
        sort=False,
    )["flow"].sum()
    unknown = sorted(set(frame["function"]).difference(FUNCTIONS))
    if unknown:
        raise ValueError(f"OD contains unsupported functions: {unknown}")
    return frame


def _read_origin_coordinates(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns.tolist()
    origin = next((column for column in ["start_tid", "origin_grid", "Tid_start", "origin_tid"] if column in header), None)
    lon = next((column for column in ["x_start", "start_lon", "origin_lon", "lon"] if column in header), None)
    lat = next((column for column in ["y_start", "start_lat", "origin_lat", "lat"] if column in header), None)
    if not origin or not lon or not lat:
        raise ValueError(f"Residence coordinate table {path} needs origin/lon/lat columns")
    frame = pd.read_csv(path, usecols=[origin, lon, lat], encoding="utf-8-sig").rename(
        columns={origin: "origin", lon: "lon", lat: "lat"}
    )
    frame["origin"] = pd.to_numeric(frame["origin"], errors="raise").astype(np.int64)
    frame["lon"] = pd.to_numeric(frame["lon"], errors="coerce")
    frame["lat"] = pd.to_numeric(frame["lat"], errors="coerce")
    return frame.dropna(subset=["lon", "lat"]).drop_duplicates("origin")


def _read_nodes(
    ocddp_dir: Path,
    function_dir: Path,
    od: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Read only the facility-node outputs needed by the attack experiment."""
    combined_path = ocddp_dir / "function_nodes.csv"
    combined = pd.read_csv(combined_path, encoding="utf-8-sig") if combined_path.exists() else None
    outputs: dict[str, pd.DataFrame] = {}

    for function in FUNCTIONS:
        if combined is not None:
            if "function_type" not in combined.columns:
                raise ValueError(f"Combined function_nodes lacks function_type: {combined_path}")
            nodes = combined[combined["function_type"].map(_norm_function).eq(function)].copy()
        else:
            path = ocddp_dir / function / "function_nodes.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            nodes = pd.read_csv(path, encoding="utf-8-sig")

        if nodes.empty:
            raise ValueError(f"No facility nodes found for function {function}")
        if "end_tid" not in nodes.columns:
            raise ValueError(f"function_nodes for {function} lacks end_tid")
        if "effective_circle_count" not in nodes.columns:
            raise ValueError(
                f"function_nodes for {function} lacks effective_circle_count; "
                "the simplified attack script does not reload full membership tables"
            )

        nodes["function"] = function
        nodes["destination"] = pd.to_numeric(nodes["end_tid"], errors="raise").astype(np.int64)
        for column in [
            "lon",
            "lat",
            "source_degree",
            "effective_circle_count",
            "effective_probability_sum",
        ]:
            if column in nodes.columns:
                nodes[column] = pd.to_numeric(nodes[column], errors="coerce")
        for column, default in [
            ("lon", np.nan),
            ("lat", np.nan),
            ("source_degree", 0.0),
            ("effective_circle_count", 0.0),
            ("effective_probability_sum", 0.0),
        ]:
            if column not in nodes.columns:
                nodes[column] = default
            nodes[column] = nodes[column].fillna(default)

        nodes["level"] = (
            nodes["level"].fillna("unknown").astype(str).str.strip().str.lower()
            if "level" in nodes.columns
            else "unknown"
        )
        nodes["is_overlap"] = nodes["effective_circle_count"].ge(2)

        loads = od.loc[od["function"].eq(function)].groupby("destination")["flow"].sum()
        nodes["original_load"] = nodes["destination"].map(loads).fillna(0.0).astype(float)
        nodes["active"] = nodes["original_load"] > EPS

        catalog_path = function_dir / f"{function}.csv"
        if catalog_path.exists():
            catalog = pd.read_csv(catalog_path, encoding="utf-8-sig")
            if "end_tid" in catalog.columns:
                keep = [column for column in ["end_tid", "lon", "lat", "poi_count"] if column in catalog.columns]
                catalog = catalog[keep].rename(columns={"end_tid": "destination"})
                catalog["destination"] = pd.to_numeric(catalog["destination"], errors="coerce").astype(np.int64)
                nodes = nodes.merge(
                    catalog,
                    on="destination",
                    how="left",
                    suffixes=("", "_catalog"),
                    validate="one_to_one",
                )
                for column in ["lon", "lat", "poi_count"]:
                    catalog_column = f"{column}_catalog"
                    if catalog_column in nodes.columns:
                        if column not in nodes.columns:
                            nodes[column] = nodes[catalog_column]
                        else:
                            nodes[column] = nodes[column].where(nodes[column].notna(), nodes[catalog_column])
                        nodes = nodes.drop(columns=[catalog_column])

        outputs[function] = nodes
    return outputs


def _active_facility_nodes(nodes: pd.DataFrame) -> pd.DataFrame:
    if "active" not in nodes.columns:
        raise ValueError("Facility node table lacks active")
    active = nodes.loc[nodes["active"].astype(bool)].copy()
    if active.empty:
        function = str(nodes["function"].iloc[0]) if len(nodes) else "unknown"
        raise ValueError(f"No positive-OD facilities found for function {function}")
    return active


def _assign_level_groups(
    nodes: pd.DataFrame,
    high_labels: Iterable[str],
    low_labels: Iterable[str],
) -> pd.DataFrame:
    high = {_normalize_label(value) for value in high_labels}
    low = {_normalize_label(value) for value in low_labels}
    overlap = high.intersection(low)
    if overlap:
        raise ValueError(f"High- and low-level label sets overlap: {sorted(overlap)}")

    frame = nodes.copy()
    normalized = frame["level"].map(_normalize_label)
    frame["level_group"] = np.select(
        [normalized.isin(high), normalized.isin(low)],
        ["high", "low"],
        default="unknown",
    )
    unknown = sorted(frame.loc[frame["level_group"].eq("unknown"), "level"].astype(str).unique().tolist())
    if unknown:
        raise ValueError(
            "Unrecognized facility level labels: "
            f"{unknown}. Add them to --high-level-labels or --low-level-labels."
        )
    return frame


def _capacity_table(nodes: pd.DataFrame) -> pd.DataFrame:
    """Set high-level P90 and low-level P60 upper demand by function."""
    if not bool((nodes["original_load"] > EPS).all()):
        raise ValueError("Capacity table received facilities without positive OD load")

    rows: list[pd.DataFrame] = []
    for level_group, group in nodes.groupby("level_group", sort=True):
        quantile = HIGH_LEVEL_QUANTILE if level_group == "high" else LOW_LEVEL_QUANTILE
        positive = group["original_load"].to_numpy(float)
        reference = float(np.quantile(positive, quantile))
        part = group[["function", "destination", "level", "level_group", "original_load"]].copy()
        part["capacity_quantile"] = quantile
        part["capacity_reference"] = reference
        part["upper_demand"] = np.maximum(part["original_load"].to_numpy(float), reference)
        part["spare_demand"] = (part["upper_demand"] - part["original_load"]).clip(lower=0.0)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def _access_cache_key(
    admin_path: Path,
    foot_path: Path,
    car_path: Path,
    origin_xy: dict[int, tuple[float, float]],
    nodes_by_function: dict[str, pd.DataFrame],
) -> str:
    digest = hashlib.sha256(b"equal-budget-access-v2\0")
    for label, path in [("admin", admin_path), ("foot", foot_path), ("car", car_path)]:
        files = sorted(path.parent.glob(f"{path.stem}.*")) if path.suffix.lower() == ".shp" else [path]
        for file in files:
            stat = file.stat()
            digest.update(f"{label}|{file.resolve()}|{stat.st_size}|{stat.st_mtime_ns}\n".encode("utf-8"))
    for origin, coordinates in sorted(origin_xy.items()):
        digest.update(
            f"origin|{origin}|{coordinates[0]:.12g}|{coordinates[1]:.12g}\n".encode("utf-8")
        )
    for function in sorted(nodes_by_function):
        frame = nodes_by_function[function][["destination", "lon", "lat"]].copy()
        frame = frame.sort_values("destination", kind="mergesort").reset_index(drop=True)
        digest.update(f"function|{function}|{len(frame)}\n".encode("utf-8"))
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy(np.uint64).tobytes())
    return digest.hexdigest()


def _load_access_maps(
    admin_path: Path,
    foot_path: Path,
    car_path: Path,
    origin_xy: dict[int, tuple[float, float]],
    nodes_by_function: dict[str, pd.DataFrame],
    cache_dir: Path | None,
) -> tuple[dict[int, str], dict[str, dict[str, dict[str, set[int]]]], dict[str, object]]:
    """Map origins to administrative communities and active facilities to isochrones."""
    for path, label in [
        (admin_path, "administrative community"),
        (foot_path, "walking isochrone"),
        (car_path, "driving isochrone"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    cache_path: Path | None = None
    if cache_dir is not None:
        key = _access_cache_key(admin_path, foot_path, car_path, origin_xy, nodes_by_function)
        cache_path = cache_dir / f"access_maps_{key}.pkl.gz"
        if cache_path.exists():
            try:
                with gzip.open(cache_path, "rb") as handle:
                    payload = pickle.load(handle)
                if payload.get("version") == 2:
                    diagnostics = dict(payload["diagnostics"])
                    diagnostics["candidate_counts"] = pd.DataFrame(diagnostics.get("candidate_counts", []))
                    diagnostics["access_cache_file"] = str(cache_path.resolve())
                    diagnostics["access_cache_hit"] = True
                    return payload["origin_admin"], payload["access"], diagnostics
            except (EOFError, OSError, pickle.PickleError, KeyError, TypeError, ValueError):
                pass

    if gpd is None:
        raise ImportError("geopandas is required for community and isochrone mapping")

    admin = gpd.read_file(admin_path)
    if admin.crs is None:
        raise ValueError(f"Administrative community layer has no CRS: {admin_path}")
    admin = admin.to_crs(4326)
    code_column = "SQCODE" if "SQCODE" in admin.columns else next(
        (column for column in admin.columns if column.lower() in {"code", "community", "community_code"}),
        None,
    )
    if code_column is None:
        raise ValueError(f"Administrative community layer lacks SQCODE: {admin_path}")
    admin = admin[[code_column, "geometry"]].rename(columns={code_column: "community"})
    admin["community"] = admin["community"].map(_code_key)
    admin = admin[admin["community"].ne("")].drop_duplicates("community")

    origin_frame = pd.DataFrame(
        [
            {"origin": int(origin), "lon": float(coordinates[0]), "lat": float(coordinates[1])}
            for origin, coordinates in origin_xy.items()
        ]
    )
    origin_points = gpd.GeoDataFrame(
        origin_frame,
        geometry=gpd.points_from_xy(origin_frame["lon"], origin_frame["lat"]),
        crs=4326,
    )
    joined = gpd.sjoin(origin_points, admin, how="left", predicate="within")
    origin_admin: dict[int, str] = {}
    for row in joined.sort_values(["origin", "index_right"], na_position="last").itertuples(index=False):
        if int(row.origin) not in origin_admin and isinstance(row.community, str) and row.community:
            origin_admin[int(row.origin)] = row.community

    missing = sorted(set(origin_xy).difference(origin_admin))
    if missing:
        nearest = gpd.sjoin_nearest(
            origin_points[origin_points["origin"].isin(missing)],
            admin,
            how="left",
            distance_col="admin_distance",
        )
        for row in nearest.itertuples(index=False):
            if isinstance(row.community, str) and row.community:
                origin_admin[int(row.origin)] = row.community

    def load_isochrone(path: Path) -> gpd.GeoDataFrame:
        layer = gpd.read_file(path)
        if layer.crs is None:
            raise ValueError(f"Isochrone layer has no CRS: {path}")
        layer = layer.to_crs(4326)
        code = "num" if "num" in layer.columns else next(
            (column for column in layer.columns if column.lower() in {"sqcode", "code", "community"}),
            None,
        )
        if code is None:
            raise ValueError(f"Isochrone layer lacks community code: {path}")
        layer = layer[[code, "geometry"]].rename(columns={code: "community"})
        layer["community"] = layer["community"].map(_code_key)
        return layer[layer["community"].ne("")].copy()

    foot = load_isochrone(foot_path)
    car = load_isochrone(car_path)
    access: dict[str, dict[str, dict[str, set[int]]]] = {}
    candidate_counts: list[dict[str, object]] = []

    for function, nodes in nodes_by_function.items():
        point_frame = nodes[["destination", "lon", "lat"]].copy().dropna(subset=["lon", "lat"])
        points = gpd.GeoDataFrame(
            point_frame,
            geometry=gpd.points_from_xy(point_frame["lon"], point_frame["lat"]),
            crs=4326,
        )

        def candidate_map(layer: gpd.GeoDataFrame) -> dict[str, set[int]]:
            result: dict[str, set[int]] = defaultdict(set)
            spatial_join = gpd.sjoin(points, layer, how="inner", predicate="intersects")
            for row in spatial_join.itertuples(index=False):
                if isinstance(row.community, str) and row.community:
                    result[row.community].add(int(row.destination))
            return dict(result)

        foot_map = candidate_map(foot)
        car_map = candidate_map(car)
        access[function] = {"foot": foot_map, "car": car_map}
        for community in sorted(set(origin_admin.values())):
            candidate_counts.append(
                {
                    "function": function,
                    "community": community,
                    "n_foot_candidates": len(foot_map.get(community, set())),
                    "n_car_candidates": len(car_map.get(community, set())),
                }
            )

    diagnostics: dict[str, object] = {
        "n_admin_communities": int(admin["community"].nunique()),
        "n_origin_points": int(len(origin_xy)),
        "n_origin_admin_matched": int(len(origin_admin)),
        "n_origin_admin_unmatched": int(len(set(origin_xy).difference(origin_admin))),
        "n_foot_isochrones": int(foot["community"].nunique()),
        "n_car_isochrones": int(car["community"].nunique()),
        "missing_foot_isochrones": sorted(set(admin["community"]) - set(foot["community"])),
        "missing_car_isochrones": sorted(set(admin["community"]) - set(car["community"])),
        "candidate_counts": pd.DataFrame(candidate_counts),
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        diagnostics["access_cache_file"] = str(cache_path.resolve())
        diagnostics["access_cache_hit"] = False
        serializable_diagnostics = dict(diagnostics)
        serializable_diagnostics["candidate_counts"] = diagnostics["candidate_counts"].to_dict("records")
        payload = {
            "version": 2,
            "origin_admin": origin_admin,
            "access": access,
            "diagnostics": serializable_diagnostics,
        }
        temporary = cache_path.with_name(f"{cache_path.name}.tmp_{os.getpid()}")
        try:
            with gzip.open(temporary, "wb", compresslevel=1) as handle:
                pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(cache_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    return origin_admin, access, diagnostics


def _matching_matrix(frame: pd.DataFrame) -> np.ndarray:
    values = np.log1p(frame[MATCH_FEATURES].astype(float).clip(lower=0.0)).to_numpy()
    center = np.nanmedian(values, axis=0)
    scale = np.nanpercentile(values, 75, axis=0) - np.nanpercentile(values, 25, axis=0)
    scale[~np.isfinite(scale) | (scale < 1e-9)] = 1.0
    invalid = ~np.isfinite(values)
    if invalid.any():
        values[invalid] = np.take(center, np.where(invalid)[1])
    return (values - center) / scale


def build_matched_pairs(nodes: pd.DataFrame) -> pd.DataFrame:
    """Match overlap and independent facilities within the same level group."""
    pairs: list[dict[str, object]] = []
    pair_id = 1
    for (function, level_group), group in nodes.groupby(["function", "level_group"], sort=True):
        overlap = group[group["is_overlap"]].copy().reset_index(drop=True)
        independent = group[~group["is_overlap"]].copy().reset_index(drop=True)
        if overlap.empty or independent.empty:
            continue
        pooled = pd.concat([overlap, independent], ignore_index=True)
        standardized = _matching_matrix(pooled)
        overlap_z = standardized[: len(overlap)]
        independent_z = standardized[len(overlap) :]
        costs = np.sqrt(((overlap_z[:, None, :] - independent_z[None, :, :]) ** 2).sum(axis=2))

        if linear_sum_assignment is not None:
            overlap_idx, independent_idx = linear_sum_assignment(costs)
        else:  # deterministic greedy fallback
            used: set[int] = set()
            selected_overlap: list[int] = []
            selected_independent: list[int] = []
            for i in np.argsort(costs.min(axis=1)):
                available = [int(j) for j in np.argsort(costs[i]) if int(j) not in used]
                if available:
                    j = available[0]
                    selected_overlap.append(int(i))
                    selected_independent.append(j)
                    used.add(j)
            overlap_idx = np.asarray(selected_overlap)
            independent_idx = np.asarray(selected_independent)

        for treated_index, control_index in zip(overlap_idx, independent_idx):
            treated = overlap.iloc[int(treated_index)]
            control = independent.iloc[int(control_index)]
            record: dict[str, object] = {
                "pair_id": pair_id,
                "function": function,
                "level_group": level_group,
                "overlap_destination": int(treated.destination),
                "independent_destination": int(control.destination),
                "match_cost": float(costs[int(treated_index), int(control_index)]),
                "coordinate_distance_km": haversine_km(
                    float(treated.lon),
                    float(treated.lat),
                    float(control.lon),
                    float(control.lat),
                ),
            }
            for feature in MATCH_FEATURES:
                record[f"overlap_{feature}"] = float(treated[feature])
                record[f"independent_{feature}"] = float(control[feature])
                record[f"difference_{feature}"] = float(treated[feature] - control[feature])
            pairs.append(record)
            pair_id += 1
    return pd.DataFrame(pairs)


def _smd(treated: np.ndarray, control: np.ndarray) -> float:
    if treated.size == 0 or control.size == 0:
        return np.nan
    variance = (np.var(treated, ddof=1) + np.var(control, ddof=1)) / 2.0
    if not np.isfinite(variance) or variance <= 1e-15:
        return 0.0 if np.isclose(treated.mean(), control.mean()) else np.inf
    return float((treated.mean() - control.mean()) / np.sqrt(variance))


def matching_balance(nodes: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for function, group in nodes.groupby("function", sort=True):
        function_pairs = pairs[pairs["function"].eq(function)] if not pairs.empty else pd.DataFrame()
        for feature in MATCH_FEATURES:
            before_overlap = group.loc[group["is_overlap"], feature].to_numpy(float)
            before_independent = group.loc[~group["is_overlap"], feature].to_numpy(float)
            after_overlap = (
                function_pairs[f"overlap_{feature}"].to_numpy(float)
                if not function_pairs.empty
                else np.asarray([])
            )
            after_independent = (
                function_pairs[f"independent_{feature}"].to_numpy(float)
                if not function_pairs.empty
                else np.asarray([])
            )
            before = _smd(before_overlap, before_independent)
            after = _smd(after_overlap, after_independent)
            rows.append(
                {
                    "function": function,
                    "feature": feature,
                    "n_overlap_before": int(len(before_overlap)),
                    "n_independent_before": int(len(before_independent)),
                    "n_matched": int(len(after_overlap)),
                    "smd_before": before,
                    "absolute_smd_before": abs(before) if np.isfinite(before) else before,
                    "smd_after": after,
                    "absolute_smd_after": abs(after) if np.isfinite(after) else after,
                    "balanced_after_smd_0_10": bool(np.isfinite(after) and abs(after) <= 0.10),
                }
            )
    return pd.DataFrame(rows)


@dataclass
class AllocationResult:
    failed: float
    recovered: float
    local: float
    spillover: float
    unmet: float
    by_community: pd.DataFrame


class AttackAllocator:
    def __init__(
        self,
        edges: pd.DataFrame,
        nodes: pd.DataFrame,
        capacity: pd.DataFrame,
        origin_xy: dict[int, tuple[float, float]],
        origin_admin: dict[int, str],
        access_maps: dict[str, dict[str, set[int]]],
        huff_beta: float,
        od_prior_strength: float,
    ) -> None:
        self.nodes = nodes.set_index("destination", drop=False)
        self.capacity = capacity.set_index("destination", drop=False)
        active_ids = set(self.nodes.index.astype(int))
        self.edges = edges[edges["destination"].isin(active_ids)].copy()
        self.origin_xy = origin_xy
        self.origin_admin = origin_admin
        self.access_maps = access_maps
        self.huff_beta = float(huff_beta)
        self.od_prior_strength = float(od_prior_strength)
        self.destination_xy = {
            int(row.destination): (float(row.lon), float(row.lat))
            for row in nodes.itertuples(index=False)
            if np.isfinite(float(row.lon)) and np.isfinite(float(row.lat))
        }
        self.origin_destination_flow: dict[int, dict[int, float]] = defaultdict(dict)
        self.edge_rows_by_destination: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for row in self.edges.itertuples(index=False):
            origin = int(row.origin)
            destination = int(row.destination)
            flow = float(row.flow)
            self.origin_destination_flow[origin][destination] = flow
            self.edge_rows_by_destination[destination].append((origin, flow))
        self.baseline_spare = {
            int(destination): float(value)
            for destination, value in self.capacity["spare_demand"].items()
        }
        self.option_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        self.community_baseline = self._build_community_baseline()

    def _build_community_baseline(self) -> pd.DataFrame:
        rows = [
            {
                "origin": int(origin),
                "community_id": self.origin_admin.get(int(origin), ""),
                "original_demand": float(sum(destinations.values())),
            }
            for origin, destinations in self.origin_destination_flow.items()
        ]
        if not rows:
            return pd.DataFrame(columns=["community_id", "original_demand"])
        frame = pd.DataFrame(rows)
        return frame.groupby("community_id", as_index=False, sort=False)["original_demand"].sum()

    def _options(self, origin: int, tier: str) -> tuple[np.ndarray, np.ndarray]:
        key = (int(origin), tier)
        if key in self.option_cache:
            return self.option_cache[key]

        community = self.origin_admin.get(int(origin), "")
        foot = self.access_maps.get("foot", {}).get(community, set())
        car = self.access_maps.get("car", {}).get(community, set())
        raw_candidates = foot if tier == "foot" else car.difference(foot)
        candidates = sorted(
            int(destination)
            for destination in raw_candidates
            if int(destination) in self.destination_xy and int(destination) in self.nodes.index
        )
        if not candidates:
            result = (np.asarray([], dtype=np.int64), np.asarray([], dtype=float))
            self.option_cache[key] = result
            return result

        candidate_array = np.asarray(candidates, dtype=np.int64)
        origin_coordinates = self.origin_xy.get(int(origin))
        if origin_coordinates is None:
            distances = np.ones(len(candidate_array), dtype=float)
        else:
            lons = np.asarray([self.destination_xy[int(destination)][0] for destination in candidate_array])
            lats = np.asarray([self.destination_xy[int(destination)][1] for destination in candidate_array])
            distances = _distance_vector(
                origin_coordinates[0],
                origin_coordinates[1],
                lons,
                lats,
            )
            if np.isfinite(distances).any():
                distances[~np.isfinite(distances)] = float(np.nanmax(distances[np.isfinite(distances)]))
            else:
                distances[:] = 1.0

        baseline_flow = np.asarray(
            [
                self.origin_destination_flow.get(int(origin), {}).get(int(destination), 0.0)
                for destination in candidate_array
            ],
            dtype=float,
        )
        weights = (
            1.0 + self.od_prior_strength * np.log1p(np.maximum(baseline_flow, 0.0))
        ) * np.exp(-self.huff_beta * distances)
        weights[~np.isfinite(weights) | (weights <= 0)] = EPS
        result = (candidate_array, weights)
        self.option_cache[key] = result
        return result

    @staticmethod
    def _weighted_allocate(
        demand: float,
        destinations: np.ndarray,
        weights: np.ndarray,
        attacked: set[int],
        spare: dict[int, float],
    ) -> float:
        remaining = float(demand)
        if remaining <= EPS or len(destinations) == 0:
            return 0.0
        keep = np.asarray(
            [
                int(destination) not in attacked and float(spare.get(int(destination), 0.0)) > EPS
                for destination in destinations
            ],
            dtype=bool,
        )
        while remaining > EPS and keep.any():
            ids = destinations[keep]
            active_weights = weights[keep]
            available = np.asarray(
                [max(float(spare.get(int(destination), 0.0)), 0.0) for destination in ids],
                dtype=float,
            )
            if available.sum() <= EPS:
                break
            proposed = remaining * active_weights / max(float(active_weights.sum()), EPS)
            accepted = np.minimum(proposed, available)
            moved = float(accepted.sum())
            if moved <= EPS:
                break
            for destination, value in zip(ids, accepted):
                spare[int(destination)] = max(
                    float(spare.get(int(destination), 0.0)) - float(value),
                    0.0,
                )
            remaining -= moved
            keep_indices = np.flatnonzero(keep)
            keep[keep_indices[available <= accepted + EPS]] = False
        return float(demand - remaining)

    def allocate_failed_by_origin(
        self,
        failed_by_origin: dict[int, float],
        attacked: set[int],
        collect_community: bool,
    ) -> AllocationResult:
        if not failed_by_origin:
            empty = pd.DataFrame() if not collect_community else self.community_baseline.assign(
                failed_demand=0.0,
                local_reallocated=0.0,
                spillover_reallocated=0.0,
                unmet_demand=0.0,
            )
            return AllocationResult(0.0, 0.0, 0.0, 0.0, 0.0, empty)

        attacked = {int(value) for value in attacked}
        spare = self.baseline_spare.copy()
        community_rows: dict[str, dict[str, float]] = defaultdict(
            lambda: {
                "failed_demand": 0.0,
                "local_reallocated": 0.0,
                "spillover_reallocated": 0.0,
                "unmet_demand": 0.0,
            }
        )
        total_failed = 0.0
        total_recovered = 0.0
        total_local = 0.0
        total_spillover = 0.0

        for origin, demand in sorted(
            failed_by_origin.items(),
            key=lambda item: (-float(item[1]), int(item[0])),
        ):
            origin = int(origin)
            remaining = float(demand)
            community = self.origin_admin.get(origin, "")
            if collect_community:
                community_rows[community]["failed_demand"] += remaining
            total_failed += remaining

            for tier, mode in [("foot", "local"), ("car", "spillover")]:
                destinations, weights = self._options(origin, tier)
                moved = self._weighted_allocate(
                    remaining,
                    destinations,
                    weights,
                    attacked,
                    spare,
                )
                remaining -= moved
                total_recovered += moved
                if mode == "local":
                    total_local += moved
                    if collect_community:
                        community_rows[community]["local_reallocated"] += moved
                else:
                    total_spillover += moved
                    if collect_community:
                        community_rows[community]["spillover_reallocated"] += moved
                if remaining <= EPS:
                    break

            if collect_community:
                community_rows[community]["unmet_demand"] += max(remaining, 0.0)

        if collect_community:
            movement = pd.DataFrame(
                [
                    {"community_id": community, **values}
                    for community, values in community_rows.items()
                ]
            )
        else:
            movement = pd.DataFrame()

        return AllocationResult(
            failed=total_failed,
            recovered=total_recovered,
            local=total_local,
            spillover=total_spillover,
            unmet=total_failed - total_recovered,
            by_community=movement,
        )

    def allocate(self, attacked: set[int], collect_community: bool = False) -> AllocationResult:
        failed_by_origin: dict[int, float] = defaultdict(float)
        for destination in attacked:
            for origin, flow in self.edge_rows_by_destination.get(int(destination), []):
                failed_by_origin[int(origin)] += float(flow)
        return self.allocate_failed_by_origin(failed_by_origin, attacked, collect_community)


def _equal_budget_steps(
    n_total: int,
    n_overlap: int,
    n_independent: int,
    n_points: int,
) -> tuple[float, list[int]]:
    maximum_count = min(int(n_overlap), int(n_independent))
    q_max = float(maximum_count / n_total) if n_total else 0.0
    if maximum_count <= 0:
        return q_max, [0]
    counts = np.rint(np.linspace(0, maximum_count, max(2, int(n_points)))).astype(int)
    return q_max, np.unique(np.r_[0, counts, maximum_count]).astype(int).tolist()


def _checkpoint_steps(maximum_count: int, n_points: int) -> list[int]:
    if maximum_count <= 0:
        return [0]
    counts = np.rint(np.linspace(0, maximum_count, max(2, int(n_points)))).astype(int)
    return np.unique(np.r_[0, counts, maximum_count]).astype(int).tolist()


def _attack_order(
    nodes: pd.DataFrame,
    scenario: str,
    rng: np.random.Generator,
) -> list[int]:
    if scenario == "random":
        values = nodes["destination"].astype(int).to_numpy(copy=True)
    elif scenario == "overlapping":
        values = nodes.loc[nodes["is_overlap"], "destination"].astype(int).to_numpy(copy=True)
    elif scenario == "independent":
        values = nodes.loc[~nodes["is_overlap"], "destination"].astype(int).to_numpy(copy=True)
    else:
        raise ValueError(f"Unknown attack scenario: {scenario}")
    rng.shuffle(values)
    return values.tolist()


def _curve_auc(
    frame: pd.DataFrame,
    x: str = "q",
    y: str = "resilience",
) -> tuple[float, float]:
    frame = frame.sort_values(x)
    if len(frame) < 2:
        return np.nan, np.nan
    trapezoid = getattr(np, "trapezoid", np.trapz)
    x_values = frame[x].to_numpy(float)
    y_values = frame[y].to_numpy(float)
    raw = float(trapezoid(y_values, x_values))
    width = float(x_values.max() - x_values.min())
    normalized = raw / width if width > 0 else np.nan
    return raw, normalized


def _community_resilience_rows(
    allocation: AllocationResult,
    baseline: pd.DataFrame,
) -> pd.DataFrame:
    result = baseline.copy()
    movement_columns = [
        "failed_demand",
        "local_reallocated",
        "spillover_reallocated",
        "unmet_demand",
    ]
    movement = allocation.by_community.copy()
    if not movement.empty:
        movement = movement.groupby("community_id", as_index=False, sort=False)[movement_columns].sum()
        result = result.merge(movement, on="community_id", how="left")
    for column in movement_columns:
        if column not in result.columns:
            result[column] = 0.0
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)
    result["reallocated_demand"] = result["local_reallocated"] + result["spillover_reallocated"]
    result["satisfied_demand"] = (result["original_demand"] - result["unmet_demand"]).clip(lower=0.0)
    result["resilience"] = np.where(
        result["original_demand"] > EPS,
        result["satisfied_demand"] / result["original_demand"],
        np.nan,
    )
    return result


def run_attack_curve(
    function: str,
    allocator: AttackAllocator,
    nodes: pd.DataFrame,
    order: list[int],
    scenario: str,
    run: int,
    attack_counts: list[int],
    q_max: float,
    collect_community: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    total_demand = float(allocator.edges["flow"].sum())
    network_rows: list[dict[str, object]] = []
    community_rows: list[pd.DataFrame] = []
    attacked: set[int] = set()
    failed_by_origin: dict[int, float] = defaultdict(float)
    previous_count = 0

    for requested_count in sorted(set(int(value) for value in attack_counts)):
        n_attacked = min(max(requested_count, 0), len(order))
        for destination in order[previous_count:n_attacked]:
            destination = int(destination)
            if destination in attacked:
                continue
            attacked.add(destination)
            for origin, flow in allocator.edge_rows_by_destination.get(destination, []):
                failed_by_origin[int(origin)] += float(flow)
        previous_count = n_attacked

        allocation = allocator.allocate_failed_by_origin(
            failed_by_origin,
            attacked,
            collect_community,
        )
        satisfied = total_demand - allocation.unmet
        q = float(n_attacked / len(nodes)) if len(nodes) else 0.0
        network_rows.append(
            {
                "function": function,
                "scenario": scenario,
                "run": int(run),
                "q": q,
                "q_max": q_max,
                "n_attacked": int(n_attacked),
                "N_facilities": int(len(nodes)),
                "n_overlap": int(nodes["is_overlap"].sum()),
                "n_independent": int((~nodes["is_overlap"]).sum()),
                "original_total_demand": total_demand,
                "failed_demand": allocation.failed,
                "reallocated_demand": allocation.recovered,
                "local_reallocated": allocation.local,
                "spillover_reallocated": allocation.spillover,
                "unmet_demand": allocation.unmet,
                "satisfied_demand": satisfied,
                "resilience": satisfied / total_demand if total_demand > EPS else np.nan,
            }
        )

        if collect_community:
            community = _community_resilience_rows(allocation, allocator.community_baseline)
            community.insert(0, "function", function)
            community.insert(1, "scenario", scenario)
            community.insert(2, "run", int(run))
            community["q"] = q
            community["q_max"] = q_max
            community["n_attacked"] = int(n_attacked)
            community["N_facilities"] = int(len(nodes))
            community_rows.append(community)

    network = pd.DataFrame(network_rows)
    raw_auc, normalized_auc = _curve_auc(network)
    network["AUC_raw"] = raw_auc
    network["AUC_normalized"] = normalized_auc
    communities = pd.concat(community_rows, ignore_index=True) if community_rows else pd.DataFrame()
    return network, communities


def run_matched_attack_curves(
    function: str,
    allocator: AttackAllocator,
    nodes: pd.DataFrame,
    pairs: pd.DataFrame,
    run: int,
    n_points: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if pairs.empty:
        return pd.DataFrame(), pd.DataFrame()

    n_pairs = int(len(pairs))
    counts = _checkpoint_steps(n_pairs, n_points)
    rng = np.random.default_rng(seed)
    pair_order = rng.permutation(n_pairs)
    ordered = pairs.iloc[pair_order].reset_index(drop=True)
    total_demand = float(allocator.edges["flow"].sum())
    rows: list[dict[str, object]] = []

    for n_attacked in counts:
        selected = ordered.iloc[:n_attacked]
        for scenario, column in [
            ("overlapping_matched", "overlap_destination"),
            ("independent_matched", "independent_destination"),
        ]:
            attacked = set(selected[column].astype(int).tolist())
            allocation = allocator.allocate(attacked, collect_community=False)
            satisfied = total_demand - allocation.unmet
            rows.append(
                {
                    "function": function,
                    "scenario": scenario,
                    "run": int(run),
                    "q": float(n_attacked / len(nodes)) if len(nodes) else 0.0,
                    "matched_q": float(n_attacked / n_pairs) if n_pairs else 0.0,
                    "n_attacked": int(n_attacked),
                    "n_matched_pairs": n_pairs,
                    "N_facilities": int(len(nodes)),
                    "original_total_demand": total_demand,
                    "failed_demand": allocation.failed,
                    "reallocated_demand": allocation.recovered,
                    "unmet_demand": allocation.unmet,
                    "satisfied_demand": satisfied,
                    "resilience": satisfied / total_demand if total_demand > EPS else np.nan,
                }
            )

    curve = pd.DataFrame(rows)
    auc_map: dict[str, tuple[float, float]] = {}
    for scenario, group in curve.groupby("scenario", sort=False):
        auc_map[str(scenario)] = _curve_auc(group, x="matched_q")
    curve["AUC_raw"] = curve["scenario"].map(lambda value: auc_map[str(value)][0])
    curve["AUC_normalized"] = curve["scenario"].map(lambda value: auc_map[str(value)][1])

    order_rows = pd.DataFrame(
        {
            "function": function,
            "run": int(run),
            "rank": np.arange(1, n_pairs + 1, dtype=int),
            "pair_id": ordered["pair_id"].astype(int).to_numpy(),
            "overlap_destination": ordered["overlap_destination"].astype(int).to_numpy(),
            "independent_destination": ordered["independent_destination"].astype(int).to_numpy(),
        }
    )
    return curve, order_rows


def _quantile_ci(values: Iterable[float]) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return np.nan, np.nan
    return tuple(np.quantile(array, [0.025, 0.975]).tolist())


def _bootstrap_mean_ci(
    values: Iterable[float],
    reps: int,
    seed: int,
) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return np.nan, np.nan
    if len(array) == 1 or reps <= 0:
        return float(array[0]), float(array[0])
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(int(reps), len(array)), replace=True).mean(axis=1)
    return tuple(np.quantile(samples, [0.025, 0.975]).tolist())


def _summarize_attack_curves(
    curves: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    auc_rows: list[dict[str, object]] = []
    for (function, scenario, run), group in curves.groupby(
        ["function", "scenario", "run"],
        sort=True,
    ):
        raw, normalized = _curve_auc(group)
        auc_rows.append(
            {
                "function": function,
                "scenario": scenario,
                "run": int(run),
                "AUC_raw": raw,
                "AUC_normalized": normalized,
                "q_max": float(group["q_max"].iloc[0]),
                "N_facilities": int(group["N_facilities"].iloc[0]),
                "n_overlap": int(group["n_overlap"].iloc[0]),
                "n_independent": int(group["n_independent"].iloc[0]),
            }
        )
    by_run = pd.DataFrame(auc_rows)

    summary_rows: list[dict[str, object]] = []
    for (function, scenario), group in by_run.groupby(["function", "scenario"], sort=True):
        raw_low, raw_high = _quantile_ci(group["AUC_raw"])
        normalized_low, normalized_high = _quantile_ci(group["AUC_normalized"])
        summary_rows.append(
            {
                "function": function,
                "scenario": scenario,
                "n_runs": int(len(group)),
                "AUC_raw_mean": float(group["AUC_raw"].mean()),
                "AUC_raw_ci_low": raw_low,
                "AUC_raw_ci_high": raw_high,
                "AUC_normalized_mean": float(group["AUC_normalized"].mean()),
                "AUC_normalized_ci_low": normalized_low,
                "AUC_normalized_ci_high": normalized_high,
                "q_max": float(group["q_max"].iloc[0]),
                "N_facilities": int(group["N_facilities"].iloc[0]),
                "n_overlap": int(group["n_overlap"].iloc[0]),
                "n_independent": int(group["n_independent"].iloc[0]),
            }
        )
    summary = pd.DataFrame(summary_rows)

    curve_rows: list[dict[str, object]] = []
    for (function, scenario, q), group in curves.groupby(
        ["function", "scenario", "q"],
        sort=True,
    ):
        low, high = _quantile_ci(group["resilience"])
        first = group.iloc[0]
        curve_rows.append(
            {
                "function": function,
                "scenario": scenario,
                "q": float(q),
                "resilience_mean": float(group["resilience"].mean()),
                "resilience_ci_low": low,
                "resilience_ci_high": high,
                "failed_demand_mean": float(group["failed_demand"].mean()),
                "reallocated_demand_mean": float(group["reallocated_demand"].mean()),
                "unmet_demand_mean": float(group["unmet_demand"].mean()),
                "n_runs": int(group["run"].nunique()),
                "q_max": float(first["q_max"]),
                "N_facilities": int(first["N_facilities"]),
            }
        )
    return by_run, summary, pd.DataFrame(curve_rows)


def _summarize_community_curves(
    curves: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if curves.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    auc_rows: list[dict[str, object]] = []
    for (function, scenario, community_id, run), group in curves.groupby(
        ["function", "scenario", "community_id", "run"],
        sort=True,
    ):
        raw, normalized = _curve_auc(group)
        auc_rows.append(
            {
                "function": function,
                "scenario": scenario,
                "community_id": str(community_id),
                "run": int(run),
                "AUC_raw": raw,
                "AUC_normalized": normalized,
                "q_max": float(group["q_max"].iloc[0]),
                "original_demand": float(group["original_demand"].iloc[0]),
            }
        )
    by_run = pd.DataFrame(auc_rows)

    summary_rows: list[dict[str, object]] = []
    for (function, scenario, community_id), group in by_run.groupby(
        ["function", "scenario", "community_id"],
        sort=True,
    ):
        raw_ci = _quantile_ci(group["AUC_raw"])
        normalized_ci = _quantile_ci(group["AUC_normalized"])
        summary_rows.append(
            {
                "function": function,
                "scenario": scenario,
                "community_id": str(community_id),
                "n_runs": int(len(group)),
                "AUC_raw_mean": float(group["AUC_raw"].mean()),
                "AUC_raw_ci_low": raw_ci[0],
                "AUC_raw_ci_high": raw_ci[1],
                "AUC_normalized_mean": float(group["AUC_normalized"].mean()),
                "AUC_normalized_ci_low": normalized_ci[0],
                "AUC_normalized_ci_high": normalized_ci[1],
                "q_max": float(group["q_max"].iloc[0]),
                "original_demand": float(group["original_demand"].iloc[0]),
            }
        )

    curve_rows: list[dict[str, object]] = []
    for (function, scenario, community_id, q), group in curves.groupby(
        ["function", "scenario", "community_id", "q"],
        sort=True,
    ):
        ci = _quantile_ci(group["resilience"])
        first = group.iloc[0]
        curve_rows.append(
            {
                "function": function,
                "scenario": scenario,
                "community_id": str(community_id),
                "q": float(q),
                "resilience_mean": float(group["resilience"].mean()),
                "resilience_ci_low": ci[0],
                "resilience_ci_high": ci[1],
                "failed_demand_mean": float(group["failed_demand"].mean()),
                "reallocated_demand_mean": float(group["reallocated_demand"].mean()),
                "unmet_demand_mean": float(group["unmet_demand"].mean()),
                "n_runs": int(group["run"].nunique()),
                "q_max": float(first["q_max"]),
                "original_demand": float(first["original_demand"]),
            }
        )
    return by_run, pd.DataFrame(summary_rows), pd.DataFrame(curve_rows)


def _plot_figure9(curve_summary: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    labels = {
        "overlapping": "overlapping facilities",
        "independent": "independent facilities",
        "random": "random facilities",
    }
    colors = {
        "overlapping": "#C44E52",
        "independent": "#4C72B0",
        "random": "#777777",
    }
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    axes = np.asarray(axes).ravel()
    for axis, function in zip(axes, FUNCTIONS):
        subset = curve_summary[curve_summary["function"].eq(function)]
        for scenario in ["overlapping", "independent", "random"]:
            group = subset[subset["scenario"].eq(scenario)].sort_values("q")
            if group.empty:
                continue
            axis.plot(
                group["q"],
                group["resilience_mean"],
                label=labels[scenario],
                color=colors[scenario],
                linewidth=2,
            )
            axis.fill_between(
                group["q"],
                group["resilience_ci_low"],
                group["resilience_ci_high"],
                color=colors[scenario],
                alpha=0.14,
            )
        axis.set_title(function)
        axis.set_xlabel("q = cumulative deleted facilities / all active facilities")
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Q(q) = satisfied demand / pre-attack demand")
    axes[3].set_ylabel("Q(q) = satisfied demand / pre-attack demand")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False)
    figure.suptitle("Figure 9. Equal-budget facility attacks", y=0.98)
    figure.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="等预算重叠/独立/随机设施攻击与多尺度韧性实验"
    )
    parser.add_argument("--od", type=Path, default=DEFAULT_OD)
    parser.add_argument("--ocddp-dir", type=Path, default=DEFAULT_OCDDP)
    parser.add_argument("--function-dir", type=Path, default=DEFAULT_FUNCTION_DIR)
    parser.add_argument("--residence-nodes", type=Path, default=DEFAULT_RESIDENCE_NODES)
    parser.add_argument("--admin-community", type=Path, default=DEFAULT_ADMIN_COMMUNITY)
    parser.add_argument("--foot-isochrone", type=Path, default=DEFAULT_FOOT_ISOCHRONE)
    parser.add_argument("--car-isochrone", type=Path, default=DEFAULT_CAR_ISOCHRONE)
    parser.add_argument("--access-cache-dir", type=Path, default=DEFAULT_ACCESS_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--scenario-runs", type=int, default=10)
    parser.add_argument("--matched-runs", type=int, default=30)
    parser.add_argument(
        "--community-runs",
        type=int,
        default=10,
        help="每种攻击情景保留社区尺度曲线的前N次重复；0表示不输出社区尺度结果",
    )
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--attack-points", type=int, default=11)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--huff-beta", type=float, default=1.0)
    parser.add_argument("--od-prior-strength", type=float, default=1.0)
    parser.add_argument(
        "--high-level-labels",
        nargs="+",
        default=DEFAULT_HIGH_LEVEL_LABELS,
    )
    parser.add_argument(
        "--low-level-labels",
        nargs="+",
        default=DEFAULT_LOW_LEVEL_LABELS,
    )
    parser.add_argument("--run-attacks", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if not args.force:
            raise FileExistsError(
                f"Output directory is not empty: {args.output_dir}; use --force"
            )
        for child in args.output_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    required_paths = [
        (args.od, "OD"),
        (args.ocddp_dir, "OCDDP"),
        (args.function_dir, "function catalog"),
        (args.residence_nodes, "residence coordinates"),
        (args.admin_community, "administrative community"),
        (args.foot_isochrone, "walking isochrone"),
        (args.car_isochrone, "driving isochrone"),
    ]
    for path, label in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    od = _read_od(args.od)
    origins = _read_origin_coordinates(args.residence_nodes)
    origin_xy = {
        int(row.origin): (float(row.lon), float(row.lat))
        for row in origins.itertuples(index=False)
    }
    raw_nodes = _read_nodes(args.ocddp_dir, args.function_dir, od)
    nodes_by_function = {
        function: _assign_level_groups(
            _active_facility_nodes(nodes),
            args.high_level_labels,
            args.low_level_labels,
        )
        for function, nodes in raw_nodes.items()
    }

    origin_admin, access_by_function, access_diagnostics = _load_access_maps(
        args.admin_community,
        args.foot_isochrone,
        args.car_isochrone,
        origin_xy,
        nodes_by_function,
        args.access_cache_dir,
    )

    allocators: dict[str, AttackAllocator] = {}
    capacities: dict[str, pd.DataFrame] = {}
    pairs_by_function: dict[str, pd.DataFrame] = {}
    balance_by_function: dict[str, pd.DataFrame] = {}
    orders: dict[tuple[str, str, int], list[int]] = {}
    attack_order_rows: list[dict[str, object]] = []
    factual_summary: list[dict[str, object]] = []
    capacity_summary: list[dict[str, object]] = []

    scenario_seed_offsets = {"random": 11, "overlapping": 17, "independent": 23}
    for function in FUNCTIONS:
        nodes = nodes_by_function[function]
        edges = od[od["function"].eq(function)].copy()
        capacity = _capacity_table(nodes)
        capacities[function] = capacity
        enriched = nodes.merge(
            capacity[[
                "destination",
                "capacity_quantile",
                "capacity_reference",
                "upper_demand",
                "spare_demand",
            ]],
            on="destination",
            how="left",
            validate="one_to_one",
        )
        nodes_by_function[function] = enriched
        allocator = AttackAllocator(
            edges,
            enriched,
            capacity,
            origin_xy,
            origin_admin,
            access_by_function[function],
            args.huff_beta,
            args.od_prior_strength,
        )
        allocators[function] = allocator

        pairs = build_matched_pairs(enriched)
        pairs_by_function[function] = pairs
        balance_by_function[function] = matching_balance(enriched, pairs)

        n_total = int(len(enriched))
        n_overlap = int(enriched["is_overlap"].sum())
        n_independent = int((~enriched["is_overlap"]).sum())
        q_max, counts = _equal_budget_steps(
            n_total,
            n_overlap,
            n_independent,
            args.attack_points,
        )
        factual_summary.append(
            {
                "function": function,
                "N_facilities": n_total,
                "n_overlap": n_overlap,
                "n_independent": n_independent,
                "q_max": q_max,
                "attack_counts": ";".join(map(str, counts)),
                "n_od_edges": int(len(edges)),
                "total_demand": float(edges["flow"].sum()),
                "n_matched_pairs": int(len(pairs)),
                "n_no_foot_candidate_communities": int(
                    sum(
                        1
                        for community in set(origin_admin.values())
                        if not access_by_function[function]["foot"].get(community)
                    )
                ),
                "n_no_car_candidate_communities": int(
                    sum(
                        1
                        for community in set(origin_admin.values())
                        if not access_by_function[function]["car"].get(community)
                    )
                ),
            }
        )

        for level_group, group in capacity.groupby("level_group", sort=True):
            capacity_summary.append(
                {
                    "function": function,
                    "level_group": level_group,
                    "capacity_quantile": float(group["capacity_quantile"].iloc[0]),
                    "capacity_reference": float(group["capacity_reference"].iloc[0]),
                    "n_facilities": int(len(group)),
                    "baseline_demand": float(group["original_load"].sum()),
                    "total_upper_demand": float(group["upper_demand"].sum()),
                    "total_spare_demand": float(group["spare_demand"].sum()),
                }
            )

        for scenario, runs in [
            ("random", max(1, args.random_runs)),
            ("overlapping", max(1, args.scenario_runs)),
            ("independent", max(1, args.scenario_runs)),
        ]:
            for run in range(runs):
                rng = np.random.default_rng(
                    args.seed
                    + FUNCTIONS.index(function) * 100_000
                    + run * 100
                    + scenario_seed_offsets[scenario]
                )
                order = _attack_order(enriched, scenario, rng)
                orders[(function, scenario, run)] = order
                attack_order_rows.extend(
                    {
                        "function": function,
                        "scenario": scenario,
                        "run": int(run),
                        "rank": int(rank),
                        "destination": int(destination),
                    }
                    for rank, destination in enumerate(order, start=1)
                )

    precheck_dir = args.output_dir / "precheck"
    all_pairs = pd.concat(
        [pairs for pairs in pairs_by_function.values() if not pairs.empty],
        ignore_index=True,
    ) if any(not pairs.empty for pairs in pairs_by_function.values()) else pd.DataFrame()
    all_balance = pd.concat(balance_by_function.values(), ignore_index=True)
    _write_csv(pd.DataFrame(factual_summary), precheck_dir / "factual_network_summary.csv")
    _write_csv(pd.DataFrame(capacity_summary), precheck_dir / "capacity_P90_P60_summary.csv")
    _write_csv(all_pairs, precheck_dir / "matched_pairs.csv")
    _write_csv(all_balance, precheck_dir / "matching_balance.csv")
    _write_csv(
        access_diagnostics["candidate_counts"],
        precheck_dir / "admin_community_isochrone_candidate_counts.csv",
    )
    _write_csv(
        pd.DataFrame(
            [
                {"origin": int(origin), "admin_community": community}
                for origin, community in sorted(origin_admin.items())
            ]
        ),
        precheck_dir / "origin_admin_community_mapping.csv",
    )
    _write_csv(pd.DataFrame(attack_order_rows), precheck_dir / "attack_orders.csv")

    metadata: dict[str, object] = {
        "analysis": "overlap_equal_budget_attack_P90_P60",
        "baseline_od": str(args.od.resolve()),
        "ocddp_dir": str(args.ocddp_dir.resolve()),
        "attack_design": "equal-budget only",
        "attack_q": "cumulative deleted facilities / all active facilities",
        "equal_budget_q_max": "min(n_overlap, n_independent) / N_active_facilities",
        "capacity_rule": {
            "high_level": "P90 within each function; upper_demand=max(observed_load, P90)",
            "low_level": "P60 within each function; upper_demand=max(observed_load, P60)",
            "zero_od_facilities_excluded": True,
        },
        "reallocation_rule": "walking isochrone first, then additional driving isochrone facilities",
        "huff_rule": "(1 + od_prior_strength*log1p(baseline_OD))*exp(-huff_beta*distance_km)",
        "matching_features": MATCH_FEATURES,
        "matching_level_rule": "exact same level_group",
        "counterfactual_experiment": False,
        "full_attack_experiment": False,
        "access_cache_file": access_diagnostics.get("access_cache_file"),
        "access_cache_hit": bool(access_diagnostics.get("access_cache_hit", False)),
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if not args.run_attacks:
        print(f"Precheck complete: {args.output_dir.resolve()}")
        return 0

    network_records: list[pd.DataFrame] = []
    community_records: list[pd.DataFrame] = []
    for function in FUNCTIONS:
        nodes = nodes_by_function[function]
        q_max, counts = _equal_budget_steps(
            len(nodes),
            int(nodes["is_overlap"].sum()),
            int((~nodes["is_overlap"]).sum()),
            args.attack_points,
        )
        for scenario, runs in [
            ("random", max(1, args.random_runs)),
            ("overlapping", max(1, args.scenario_runs)),
            ("independent", max(1, args.scenario_runs)),
        ]:
            for run in range(runs):
                collect_community = args.community_runs > 0 and run < args.community_runs
                network, communities = run_attack_curve(
                    function,
                    allocators[function],
                    nodes,
                    orders[(function, scenario, run)],
                    scenario,
                    run,
                    counts,
                    q_max,
                    collect_community,
                )
                network_records.append(network)
                if not communities.empty:
                    community_records.append(communities)

    network_curves = pd.concat(network_records, ignore_index=True)
    auc_by_run, auc_summary, curve_summary = _summarize_attack_curves(network_curves)
    _write_csv(network_curves, args.output_dir / "equal_budget_attack_curves.csv")
    _write_csv(auc_by_run, args.output_dir / "equal_budget_auc_by_run.csv")
    _write_csv(auc_summary, args.output_dir / "equal_budget_auc_summary.csv")
    _write_csv(curve_summary, args.output_dir / "figure9_data.csv")
    _plot_figure9(curve_summary, args.output_dir / "Figure9_equal_budget.png")

    community_curves = (
        pd.concat(community_records, ignore_index=True)
        if community_records
        else pd.DataFrame()
    )
    community_auc_by_run, community_auc_summary, community_curve_summary = (
        _summarize_community_curves(community_curves)
    )
    _write_csv(
        community_curves,
        args.output_dir / "admin_community_equal_budget_attack_curves_by_run.csv",
    )
    _write_csv(
        community_auc_by_run,
        args.output_dir / "admin_community_equal_budget_auc_by_run.csv",
    )
    _write_csv(
        community_auc_summary,
        args.output_dir / "admin_community_equal_budget_auc_summary.csv",
    )
    _write_csv(
        community_curve_summary,
        args.output_dir / "admin_community_equal_budget_curve_data.csv",
    )

    matched_records: list[pd.DataFrame] = []
    matched_order_records: list[pd.DataFrame] = []
    for function in FUNCTIONS:
        for run in range(max(1, args.matched_runs)):
            curve, order = run_matched_attack_curves(
                function,
                allocators[function],
                nodes_by_function[function],
                pairs_by_function[function],
                run,
                args.attack_points,
                args.seed + 9_000_000 + FUNCTIONS.index(function) * 10_000 + run,
            )
            if not curve.empty:
                matched_records.append(curve)
                matched_order_records.append(order)

    matched_curves = (
        pd.concat(matched_records, ignore_index=True)
        if matched_records
        else pd.DataFrame()
    )
    matched_orders = (
        pd.concat(matched_order_records, ignore_index=True)
        if matched_order_records
        else pd.DataFrame()
    )
    matched_auc_rows: list[dict[str, object]] = []
    if not matched_curves.empty:
        for (function, run, scenario), group in matched_curves.groupby(
            ["function", "run", "scenario"],
            sort=True,
        ):
            raw, normalized = _curve_auc(group, x="matched_q")
            matched_auc_rows.append(
                {
                    "function": function,
                    "run": int(run),
                    "scenario": scenario,
                    "AUC_raw": raw,
                    "AUC_normalized": normalized,
                    "n_matched_pairs": int(group["n_matched_pairs"].iloc[0]),
                }
            )
    matched_auc = pd.DataFrame(matched_auc_rows)

    matched_summary_rows: list[dict[str, object]] = []
    for function in FUNCTIONS:
        group = matched_auc[matched_auc["function"].eq(function)] if not matched_auc.empty else pd.DataFrame()
        overlap_values = (
            group[group["scenario"].eq("overlapping_matched")]
            .sort_values("run")["AUC_normalized"]
            .to_numpy(float)
            if not group.empty
            else np.asarray([])
        )
        independent_values = (
            group[group["scenario"].eq("independent_matched")]
            .sort_values("run")["AUC_normalized"]
            .to_numpy(float)
            if not group.empty
            else np.asarray([])
        )
        n = min(len(overlap_values), len(independent_values))
        overlap_values = overlap_values[:n]
        independent_values = independent_values[:n]
        delta = overlap_values - independent_values
        overlap_ci = _bootstrap_mean_ci(
            overlap_values,
            args.bootstrap_reps,
            args.seed + 31_000 + FUNCTIONS.index(function),
        )
        independent_ci = _bootstrap_mean_ci(
            independent_values,
            args.bootstrap_reps,
            args.seed + 32_000 + FUNCTIONS.index(function),
        )
        delta_ci = _bootstrap_mean_ci(
            delta,
            args.bootstrap_reps,
            args.seed + 33_000 + FUNCTIONS.index(function),
        )
        balance = all_balance[all_balance["function"].eq(function)]
        matched_summary_rows.append(
            {
                "function": function,
                "n_matched_pairs": int(len(pairs_by_function[function])),
                "n_runs": int(n),
                "R_overlap_matched": float(overlap_values.mean()) if n else np.nan,
                "R_overlap_matched_ci_low": overlap_ci[0],
                "R_overlap_matched_ci_high": overlap_ci[1],
                "R_independent_matched": float(independent_values.mean()) if n else np.nan,
                "R_independent_matched_ci_low": independent_ci[0],
                "R_independent_matched_ci_high": independent_ci[1],
                "Delta_R_matched": float(delta.mean()) if n else np.nan,
                "Delta_R_matched_ci_low": delta_ci[0],
                "Delta_R_matched_ci_high": delta_ci[1],
                "matching_balance_passed": bool(
                    not balance.empty and balance["balanced_after_smd_0_10"].all()
                ),
            }
        )

    _write_csv(matched_curves, args.output_dir / "matched_attack_curves.csv")
    _write_csv(matched_orders, args.output_dir / "matched_pair_orders.csv")
    _write_csv(matched_auc, args.output_dir / "matched_auc_by_run.csv")
    _write_csv(pd.DataFrame(matched_summary_rows), args.output_dir / "matched_auc_summary.csv")
    _write_csv(all_pairs, args.output_dir / "matched_pairs.csv")
    _write_csv(all_balance, args.output_dir / "matching_balance.csv")

    summary_frames = [
        auc_summary.assign(analysis="equal_budget"),
        pd.DataFrame(matched_summary_rows).assign(analysis="matched"),
    ]
    _write_csv(
        pd.concat(summary_frames, ignore_index=True, sort=False),
        args.output_dir / "resilience_experiment_summary.csv",
    )

    metadata["attacks_completed"] = True
    metadata["performance_changes"] = [
        "counterfactual generation and OCDDP reruns removed",
        "full attack removed",
        "one P90/P60 capacity scenario only",
        "matched attacks evaluated at attack checkpoints instead of every single pair",
        "inactive zero-OD facilities excluded before spatial candidate construction",
        "candidate weights cached across curves",
        "attacked node lists stored once as order tables instead of repeated strings",
    ]
    metadata["outputs"] = [
        "equal_budget_attack_curves.csv",
        "equal_budget_auc_by_run.csv",
        "equal_budget_auc_summary.csv",
        "figure9_data.csv",
        "Figure9_equal_budget.png",
        "admin_community_equal_budget_auc_summary.csv",
        "matched_attack_curves.csv",
        "matched_auc_summary.csv",
        "resilience_experiment_summary.csv",
    ]
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Attack experiment complete: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
