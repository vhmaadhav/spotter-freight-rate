"""Coordinate-native spatial feature engineering & temporal design matrices.

Designed specifically to generalize to the 8 unseen validation cities (12.1% of val)
without relying on memorized city IDs, while providing smooth OOF coordinate-kernel
spatial residual priors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from spotter_freight.data import EQUIPMENT_CATEGORIES, haversine_miles

SPATIAL_NUMERIC_COLS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "delta_lat",
    "delta_lon",
    "abs_delta_lat",
    "abs_delta_lon",
    "mid_lat",
    "mid_lon",
    "bearing_sin",
    "bearing_cos",
    "distance",
    "log_distance",
    "inv_distance",
    "sqrt_distance",
    "haversine",
    "log_haversine",
    "circuity",
    "is_dist_floored",
    "weight_clean",
    "log_weight",
    "weight_per_mile",
    "is_weight_neg",
    "is_weight_capped",
    "is_weight_floored",
    "is_weight_missing",
    "is_mi_missing",
    "mi_dev",
    "pickup_dist_center",
    "delivery_dist_center",
    "is_eastbound",
    "is_northbound",
]

SPATIAL_CAT_COLS = ["equipment"]


def build_base_spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create purely geometric, equipment, and weight features (unseen-city safe)."""
    X = pd.DataFrame(index=df.index)
    plat = df["pickup_lat"].astype(float).values
    plon = df["pickup_lon"].astype(float).values
    dlat = df["delivery_lat"].astype(float).values
    dlon = df["delivery_lon"].astype(float).values
    dist = df["distance"].astype(float).values
    wt = df["weight_clean"].astype(float).values

    hv = haversine_miles(plat, plon, dlat, dlon)
    delta_lat = dlat - plat
    delta_lon = dlon - plon
    bearing = np.arctan2(delta_lon, delta_lat)

    # Approximate US geographic centroid in dataset coordinate space (~37, -92)
    center_lat, center_lon = 37.0, -92.0

    X["pickup_lat"] = plat
    X["pickup_lon"] = plon
    X["delivery_lat"] = dlat
    X["delivery_lon"] = dlon
    X["delta_lat"] = delta_lat
    X["delta_lon"] = delta_lon
    X["abs_delta_lat"] = np.abs(delta_lat)
    X["abs_delta_lon"] = np.abs(delta_lon)
    X["mid_lat"] = 0.5 * (plat + dlat)
    X["mid_lon"] = 0.5 * (plon + dlon)
    X["bearing_sin"] = np.sin(bearing)
    X["bearing_cos"] = np.cos(bearing)
    X["distance"] = dist
    X["log_distance"] = np.log(np.clip(dist, 1.0, None))
    X["inv_distance"] = 1.0 / np.clip(dist, 1.0, None)
    X["sqrt_distance"] = np.sqrt(np.clip(dist, 1.0, None))
    X["haversine"] = hv
    X["log_haversine"] = np.log(np.clip(hv, 1.0, None))
    X["circuity"] = dist / np.clip(hv, 1.0, None)
    X["is_dist_floored"] = df["is_dist_floored"].astype(np.float32).values
    X["weight_clean"] = wt
    X["log_weight"] = np.log(np.clip(wt, 1.0, None))
    X["weight_per_mile"] = wt / np.clip(dist, 1.0, None)
    X["is_weight_neg"] = df["is_weight_neg"].astype(np.float32).values
    X["is_weight_capped"] = df["is_weight_capped"].astype(np.float32).values
    X["is_weight_floored"] = df["is_weight_floored"].astype(np.float32).values
    X["is_weight_missing"] = df["is_weight_missing"].astype(np.float32).values
    X["is_mi_missing"] = df["is_mi_missing"].astype(np.float32).values
    X["mi_dev"] = df["mi_dev"].astype(np.float32).values
    X["pickup_dist_center"] = haversine_miles(plat, plon, center_lat, center_lon)
    X["delivery_dist_center"] = haversine_miles(dlat, dlon, center_lat, center_lon)
    X["is_eastbound"] = (delta_lon > 0).astype(np.float32)
    X["is_northbound"] = (delta_lat > 0).astype(np.float32)
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT_CATEGORIES)
    return X


def build_temporal_design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Explicit parametric temporal design matrix for disentangled trend/market/Q-end head.

    Every feature extrapolates cleanly into Nov-Dec 2025:
    - `daily_mi`: exogenous daily market index (linear causal effect ~+0.14 on log-rate)
    - `mi_dev`: row-level deviation from daily market index (small positive signal ~+0.05)
    - `t`: continuous annualized time index (doy / 365.0) capturing +6.4%/yr secular trend
    - `q_ramp_{eq}`: equipment-specific quarter-end linear surge in Mar/Jun/Sep -> Dec!
    - `dow_sin`, `dow_cos`: residual weekly harmonic
    """
    dates = pd.to_datetime(df["date"])
    doy = dates.dt.dayofyear.values.astype(float)
    dow = dates.dt.dayofweek.values.astype(float)
    is_qend = (dates.dt.month.values % 3 == 0).astype(float)
    mo_frac = dates.dt.day.values.astype(float) / dates.dt.days_in_month.values.astype(float)
    q_ramp = is_qend * mo_frac
    eq = df["equipment"].astype(str).values

    return pd.DataFrame(
        {
            "daily_mi": df["daily_mi"].astype(float).values,
            "mi_dev": df["mi_dev"].astype(float).values,
            "t": doy / 365.0,
            "q_ramp_dryvan": q_ramp * (eq == "Dry Van").astype(float),
            "q_ramp_flatbed": q_ramp * (eq == "Flatbed").astype(float),
            "q_ramp_reefer": q_ramp * (eq == "Reefer").astype(float),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
        },
        index=df.index,
    )


@dataclass
class SpatialKernelEncoder:
    """Coordinate-kernel smoothed OOF spatial prior (generalizes to unseen cities!).

    Instead of memorizing discrete city IDs (which collapse on the 8 unseen validation
    cities), computes Gaussian-kernel distance-weighted average log-RPM residuals from
    the K nearest training city coordinates for pickup, delivery, and pickup+delivery.
    """

    k_neighbors: int = 5
    bandwidth_deg: float = 2.5
    pickup_nn: NearestNeighbors | None = None
    delivery_nn: NearestNeighbors | None = None
    pickup_stats: np.ndarray | None = None
    delivery_stats: np.ndarray | None = None
    pickup_coords: np.ndarray | None = None
    delivery_coords: np.ndarray | None = None

    def fit(self, df: pd.DataFrame, log_rpm_residual: np.ndarray) -> "SpatialKernelEncoder":
        work = df[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].copy()
        work["r"] = log_rpm_residual

        p_agg = work.groupby(["pickup_lat", "pickup_lon"])["r"].agg(["mean", "count"]).reset_index()
        # Empirical Bayes shrinkage toward 0
        p_agg["shrunk"] = p_agg["mean"] * (p_agg["count"] / (p_agg["count"] + 20.0))
        self.pickup_coords = p_agg[["pickup_lat", "pickup_lon"]].values
        self.pickup_stats = p_agg["shrunk"].values
        self.pickup_nn = NearestNeighbors(n_neighbors=min(self.k_neighbors, len(p_agg))).fit(
            self.pickup_coords
        )

        d_agg = work.groupby(["delivery_lat", "delivery_lon"])["r"].agg(["mean", "count"]).reset_index()
        d_agg["shrunk"] = d_agg["mean"] * (d_agg["count"] / (d_agg["count"] + 20.0))
        self.delivery_coords = d_agg[["delivery_lat", "delivery_lon"]].values
        self.delivery_stats = d_agg["shrunk"].values
        self.delivery_nn = NearestNeighbors(n_neighbors=min(self.k_neighbors, len(d_agg))).fit(
            self.delivery_coords
        )
        return self

    def _query(self, nn: NearestNeighbors, stats: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dists, idxs = nn.kneighbors(coords)
        weights = np.exp(-0.5 * (dists / self.bandwidth_deg) ** 2) + 1e-9
        vals = (weights * stats[idxs]).sum(axis=1) / weights.sum(axis=1)
        nearest_dist = dists[:, 0]
        return vals, nearest_dist

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.pickup_nn is not None and self.delivery_nn is not None
        assert self.pickup_stats is not None and self.delivery_stats is not None
        p_coords = df[["pickup_lat", "pickup_lon"]].values
        d_coords = df[["delivery_lat", "delivery_lon"]].values
        p_val, p_near = self._query(self.pickup_nn, self.pickup_stats, p_coords)
        d_val, d_near = self._query(self.delivery_nn, self.delivery_stats, d_coords)
        return pd.DataFrame(
            {
                "pickup_kernel_prior": p_val.astype(np.float32),
                "delivery_kernel_prior": d_val.astype(np.float32),
                "pickup_nearest_train_deg": p_near.astype(np.float32),
                "delivery_nearest_train_deg": d_near.astype(np.float32),
            },
            index=df.index,
        )


def encode_numeric_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode `equipment` into pure float32 matrix for neural / TFM / XGBoost models."""
    out = X.drop(columns=["equipment"]).copy()
    eq_str = X["equipment"].astype(str)
    for cat in EQUIPMENT_CATEGORIES:
        out[f"eq_{cat.lower().replace(' ', '_')}"] = (eq_str == cat).astype(np.float32)
    return out.astype(np.float32)
