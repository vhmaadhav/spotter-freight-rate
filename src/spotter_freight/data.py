"""Deterministic data loading, forensic cleaning, and leakage-free outlier detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
EARTH_RADIUS_MILES = 3958.8
EQUIPMENT_CATEGORIES = ["Dry Van", "Flatbed", "Reefer"]

# Columns quarantined from modeling after forensic audit proved regime-switching
# target leakage (+rpm in M1/2/3/6/9, 4.15-rpm in M4/5/7/10, N(2.05,0.22) pure noise
# in M8 and validation Nov-Dec). Only used in explicit Stage 0 trap ablation!
QUARANTINED_LEAKAGE_COLS = ("quote_signal",)


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Great-circle distance in miles between coordinate pairs."""
    a, b, c, d = map(np.radians, [lat1, lon1, lat2, lon2])
    x = np.sin((c - a) / 2.0) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2.0) ** 2
    return EARTH_RADIUS_MILES * 2.0 * np.arcsin(np.sqrt(np.clip(x, 0.0, 1.0)))


@dataclass
class CleaningArtifacts:
    """Statistics fit strictly on training (or covariate-only daily) data."""

    city_coords: pd.DataFrame
    daily_mi_map: dict[pd.Timestamp, float]
    global_mi_median: float
    weight_median_by_equip: dict[str, float]
    global_weight_median: float
    train_cities: frozenset[str]


def load_raw_datasets(
    data_dir: Path = DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw train_test, validation, predictions template, and December chart CSVs."""
    train = pd.read_csv(data_dir / "train_test.csv", parse_dates=["date"])
    val = pd.read_csv(data_dir / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(data_dir / "validation_predictions_template.csv")
    december = pd.read_csv(data_dir / "december_chart_inputs.csv", parse_dates=["date"])
    return train, val, template, december


def build_city_coord_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic city -> (lat, lon) table from frames with coordinate columns."""
    parts = []
    for df in frames:
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(df.columns):
            parts.append(
                df[["pickup", "pickup_lat", "pickup_lon"]].rename(
                    columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
                )
            )
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            parts.append(
                df[["delivery", "delivery_lat", "delivery_lon"]].rename(
                    columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
                )
            )
    combined = pd.concat(parts, ignore_index=True).dropna()
    return combined.groupby("city", as_index=True)[["lat", "lon"]].median()


def fit_cleaning_artifacts(
    train_df: pd.DataFrame,
    extra_covariate_frames: list[pd.DataFrame] | None = None,
) -> CleaningArtifacts:
    """Fit cleaning lookups using training data plus exogenous input covariates (never labels).

    Note: `market_index` is an exogenous per-date input covariate present in both train
    and validation (within-day std = 0.025). Aggregating non-null `market_index` by date
    uses zero target information and imputes the ~0.8% (train) / ~2.1% (val) missing values
    with near-exact daily market levels.
    """
    cov_frames = [train_df] + (extra_covariate_frames or [])
    city_coords = build_city_coord_table(*cov_frames)

    mi_parts = [f[["date", "market_index"]] for f in cov_frames if "market_index" in f.columns]
    all_mi = pd.concat(mi_parts, ignore_index=True)
    daily_series = all_mi.groupby("date")["market_index"].mean().dropna()
    daily_mi_map = {pd.Timestamp(k): float(v) for k, v in daily_series.items()}
    global_mi_median = float(train_df["market_index"].median())

    abs_w = train_df["weight"].abs()
    w_by_eq = (
        train_df.assign(_w=abs_w).groupby("equipment")["_w"].median().dropna().to_dict()
    )
    global_w = float(abs_w.median())
    train_cities = frozenset(set(train_df["pickup"].dropna()) | set(train_df["delivery"].dropna()))

    return CleaningArtifacts(
        city_coords=city_coords,
        daily_mi_map=daily_mi_map,
        global_mi_median=global_mi_median,
        weight_median_by_equip={str(k): float(v) for k, v in w_by_eq.items()},
        global_weight_median=global_w,
        train_cities=train_cities,
    )


def enrich_december_inputs(
    december_df: pd.DataFrame,
    artifacts: CleaningArtifacts,
) -> pd.DataFrame:
    """Attach city coordinates and December daily market_index covariates to fixed-lane inputs."""
    df = december_df.copy()
    df["pickup_lat"] = df["pickup"].map(artifacts.city_coords["lat"])
    df["pickup_lon"] = df["pickup"].map(artifacts.city_coords["lon"])
    df["delivery_lat"] = df["delivery"].map(artifacts.city_coords["lat"])
    df["delivery_lon"] = df["delivery"].map(artifacts.city_coords["lon"])
    df["market_index"] = df["date"].map(artifacts.daily_mi_map).fillna(artifacts.global_mi_median)
    return df


def clean_dataframe(
    df: pd.DataFrame,
    artifacts: CleaningArtifacts,
    keep_quarantined: bool = False,
) -> pd.DataFrame:
    """Apply deterministic, leakage-free data cleaning and quality flags."""
    out = df.copy()

    # 1. Weight surgery: sign flips (abs), right-censoring (47,500), floor (5,000), NaNs
    raw_weight = out["weight"].astype(float)
    out["is_weight_neg"] = (raw_weight < 0).astype(np.int8)
    out["is_weight_missing"] = raw_weight.isna().astype(np.int8)
    abs_weight = raw_weight.abs()
    out["is_weight_capped"] = np.isclose(abs_weight.fillna(-1.0), 47_500.0).astype(np.int8)
    out["is_weight_floored"] = np.isclose(abs_weight.fillna(-1.0), 5_000.0).astype(np.int8)
    eq_fill = out["equipment"].map(artifacts.weight_median_by_equip).fillna(artifacts.global_weight_median)
    out["weight_clean"] = abs_weight.fillna(eq_fill)

    # 2. Exogenous market_index daily imputation + row-level deviation
    out["is_mi_missing"] = out["market_index"].isna().astype(np.int8)
    daily_mi = out["date"].map(artifacts.daily_mi_map).fillna(artifacts.global_mi_median)
    out["daily_mi"] = daily_mi.astype(float)
    out["mi_clean"] = out["market_index"].fillna(daily_mi).astype(float)
    out["mi_dev"] = (out["mi_clean"] - out["daily_mi"]).astype(float)

    # 3. Distance integrity: DO NOT overwrite dist/hv > 1.6 rows (they reflect a 70-mile floor)
    out["distance"] = out["distance"].astype(float)
    out["is_dist_floored"] = (out["distance"] <= 70.5).astype(np.int8)

    # 4. Unseen-city tracking (diagnostic & RL routing context, NOT raw ID memorization)
    out["is_pickup_unseen"] = (~out["pickup"].isin(artifacts.train_cities)).astype(np.int8)
    out["is_delivery_unseen"] = (~out["delivery"].isin(artifacts.train_cities)).astype(np.int8)
    out["has_unseen_city"] = ((out["is_pickup_unseen"] == 1) | (out["is_delivery_unseen"] == 1)).astype(
        np.int8
    )

    # 5. Quarantine adversarial leakage column by default
    if not keep_quarantined:
        for col in QUARANTINED_LEAKAGE_COLS:
            if col in out.columns:
                out = out.drop(columns=[col])

    return out


def detect_rate_outliers_huber(
    train_clean_df: pd.DataFrame,
    mad_multiplier: float = 7.0,
    abs_log_floor: float = 0.22,
) -> np.ndarray:
    """Two-pass robust Huber/MAD outlier detector fit strictly on a training split.

    Fixes the sparse-lane blind spot of naive lane-median filters (where single-row
    lanes have ratio == 1.0 even for 5x rate corruptions). Returns boolean mask
    where True = clean inlier, False = corrupted rate outlier.
    """
    y = np.log(train_clean_df["posted_rate"].values.astype(float))
    hv = haversine_miles(
        train_clean_df["pickup_lat"].values,
        train_clean_df["pickup_lon"].values,
        train_clean_df["delivery_lat"].values,
        train_clean_df["delivery_lon"].values,
    )
    X_quick = pd.DataFrame(
        {
            "plat": train_clean_df["pickup_lat"].values,
            "plon": train_clean_df["pickup_lon"].values,
            "dlat": train_clean_df["delivery_lat"].values,
            "dlon": train_clean_df["delivery_lon"].values,
            "dist": train_clean_df["distance"].values,
            "hv": hv,
            "wt": train_clean_df["weight_clean"].values,
            "eq": pd.Categorical(train_clean_df["equipment"], categories=EQUIPMENT_CATEGORIES),
        }
    )
    t = train_clean_df["date"].dt.dayofyear.values / 365.0
    q_ramp = (train_clean_df["date"].dt.month.values % 3 == 0).astype(float) * (
        train_clean_df["date"].dt.day.values / train_clean_df["date"].dt.days_in_month.values
    )
    T = np.column_stack([train_clean_df["daily_mi"].values, t, q_ramp])

    # Pass 1: Huber-loss GBDT (naturally resistant to 1.3% extreme outliers)
    m1 = lgb.LGBMRegressor(
        objective="huber",
        alpha=0.1,
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=30,
        random_state=42,
        verbose=-1,
        n_jobs=-1,
    )
    m1.fit(X_quick, y)
    r1 = y - m1.predict(X_quick)
    hub = HuberRegressor(max_iter=300).fit(T, r1)
    resid = r1 - hub.predict(T)

    # Robust MAD threshold with safety floor (iqr_sigma is ~0.018, 5.5*MAD ~ 0.10-0.14)
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med))) * 1.4826
    thresh = max(abs_log_floor, mad_multiplier * mad)
    return np.abs(resid - med) <= thresh


def audit_quote_signal_trap(train_df: pd.DataFrame, val_df: pd.DataFrame) -> pd.DataFrame:
    """Produce month-by-month forensic proof of the planted quote_signal leakage trap."""
    rows = []
    tr = train_df.copy()
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    tr["mo"] = tr["date"].dt.month

    for mo in range(1, 11):
        g = tr[tr["mo"] == mo]
        med = g.groupby("equipment")["rpm"].transform("median")
        c = g[(g["rpm"] / med).between(0.4, 2.5)]
        corr_rpm = float(c["rpm"].corr(c["quote_signal"]))
        corr_ldist = float(c["quote_signal"].corr(np.log(c["distance"])))
        if corr_rpm > 0.8:
            regime = "direct_leakage (+rpm)"
        elif corr_rpm < -0.8:
            regime = "inverted_leakage (4.15-rpm)"
        else:
            regime = "pure_noise_canary"
        rows.append(
            {
                "month": mo,
                "split": "train",
                "n_rows": len(g),
                "corr_qs_rpm": round(corr_rpm, 4),
                "corr_qs_log_dist": round(corr_ldist, 4),
                "qs_mean": round(float(g["quote_signal"].mean()), 4),
                "qs_std": round(float(g["quote_signal"].std()), 4),
                "regime": regime,
            }
        )

    va = val_df.copy()
    va["mo"] = va["date"].dt.month
    for mo in [11, 12]:
        g = va[va["mo"] == mo]
        corr_ldist = float(g["quote_signal"].corr(np.log(g["distance"])))
        rows.append(
            {
                "month": mo,
                "split": "validation",
                "n_rows": len(g),
                "corr_qs_rpm": np.nan,
                "corr_qs_log_dist": round(corr_ldist, 4),
                "qs_mean": round(float(g["quote_signal"].mean()), 4),
                "qs_std": round(float(g["quote_signal"].std()), 4),
                "regime": "pure_noise_validation",
            }
        )

    return pd.DataFrame(rows)
