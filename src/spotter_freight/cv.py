"""4-pillar validation harness: Rolling-Origin, 8-City Holdout, Adversarial, and K-Fold Trap."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from spotter_freight.data import EQUIPMENT_CATEGORIES, detect_rate_outliers_huber


@dataclass(frozen=True)
class FoldSpec:
    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    description: str


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clean_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute comprehensive metrics on both clean rows and all rows (hidden metric defense)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(y_pred - y_true)
    ape = abs_err / np.clip(y_true, 1.0, None)

    out = {
        "all_mae": float(np.mean(abs_err)),
        "all_rmse": float(np.sqrt(np.mean((y_pred - y_true) ** 2))),
        "all_mape": float(np.mean(ape)),
        "all_p95": float(np.percentile(abs_err, 95)),
    }
    if clean_mask is not None and np.any(clean_mask):
        ae_c = abs_err[clean_mask]
        ape_c = ape[clean_mask]
        out.update(
            {
                "clean_mae": float(np.mean(ae_c)),
                "clean_rmse": float(np.sqrt(np.mean((y_pred[clean_mask] - y_true[clean_mask]) ** 2))),
                "clean_mape": float(np.mean(ape_c)),
                "clean_p95": float(np.percentile(ae_c, 95)),
            }
        )
    return out


def make_rolling_origin_folds(df: pd.DataFrame) -> list[FoldSpec]:
    """Pillar 1: 4-fold expanding rolling-origin CV (M7, M8 canary, M9 Q3-end, M10)."""
    months = df["date"].dt.month.values
    descriptions = {
        7: "Jul (inverted quote_signal + Jul 25 market_index drop)",
        8: "Aug (PURE-NOISE quote_signal canary — exact Nov-Dec twin!)",
        9: "Sep (Q3 end-of-quarter ramp — exact Dec Q4 twin!)",
        10: "Oct (post-Q3 cliff + Oct 3 market_index shock)",
    }
    folds: list[FoldSpec] = []
    for test_mo in [7, 8, 9, 10]:
        tr_idx = np.where(months < test_mo)[0]
        te_idx = np.where(months == test_mo)[0]
        folds.append(
            FoldSpec(
                name=f"M{test_mo:02d}",
                train_idx=tr_idx,
                test_idx=te_idx,
                description=descriptions[test_mo],
            )
        )
    return folds


def make_city_holdout_folds(
    df: pd.DataFrame,
    n_repeats: int = 5,
    n_holdout_cities: int = 8,
    seed: int = 42,
) -> list[FoldSpec]:
    """Pillar 2: Repeated 8-city spatial holdout CV mirroring 12.1% unseen val cities."""
    rng = np.random.default_rng(seed)
    all_cities = np.array(sorted(set(df["pickup"].unique()) | set(df["delivery"].unique())))
    folds: list[FoldSpec] = []
    for r in range(n_repeats):
        held = set(rng.choice(all_cities, size=n_holdout_cities, replace=False).tolist())
        is_held = df["pickup"].isin(held).values | df["delivery"].isin(held).values
        tr_idx = np.where(~is_held)[0]
        te_idx = np.where(is_held)[0]
        folds.append(
            FoldSpec(
                name=f"CityHold_{r + 1}",
                train_idx=tr_idx,
                test_idx=te_idx,
                description=f"Hold out 8 cities ({len(te_idx)} rows, {len(te_idx) / len(df):.1%})",
            )
        )
    return folds


def run_adversarial_validation(
    train_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    seed: int = 42,
) -> dict[str, object]:
    """Pillar 3: Train vs. Validation classifier quantifying exact covariate shift."""
    feat_cols = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "weight_abs",
        "equipment",
        "market_index",
        "quote_signal",
        "dow",
    ]

    def _prep(d: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "pickup_lat": d["pickup_lat"].astype(float),
                "pickup_lon": d["pickup_lon"].astype(float),
                "delivery_lat": d["delivery_lat"].astype(float),
                "delivery_lon": d["delivery_lon"].astype(float),
                "distance": d["distance"].astype(float),
                "weight_abs": d["weight"].abs().astype(float),
                "equipment": pd.Categorical(d["equipment"], categories=EQUIPMENT_CATEGORIES),
                "market_index": d["market_index"].astype(float),
                "quote_signal": d["quote_signal"].astype(float),
                "dow": d["date"].dt.dayofweek.astype(float),
            }
        )
        return out

    X = pd.concat([_prep(train_raw), _prep(val_raw)], ignore_index=True)
    y = np.concatenate([np.zeros(len(train_raw)), np.ones(len(val_raw))])

    def _eval_subset(cols: list[str]) -> tuple[float, dict[str, float]]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        gains = np.zeros(len(cols))
        for tr_i, va_i in skf.split(X[cols], y):
            clf = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                verbose=-1,
                n_jobs=-1,
            )
            clf.fit(X[cols].iloc[tr_i], y[tr_i])
            oof[va_i] = clf.predict_proba(X[cols].iloc[va_i])[:, 1]
            gains += clf.booster_.feature_importance("gain") / 5.0
        auc = float(roc_auc_score(y, oof))
        total_gain = float(gains.sum()) + 1e-9
        imp = {c: round(float(g / total_gain), 4) for c, g in sorted(zip(cols, gains), key=lambda kv: -kv[1])}
        return auc, imp

    auc_all, imp_all = _eval_subset(feat_cols)
    auc_no_mi_qs, imp_static = _eval_subset(
        ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "weight_abs", "equipment", "dow"]
    )
    return {
        "auc_all_features": round(auc_all, 4),
        "gain_share_all": imp_all,
        "auc_static_only": round(auc_no_mi_qs, 4),
        "gain_share_static": imp_static,
    }


def run_random_kfold_trap_demo(train_raw: pd.DataFrame, seed: int = 42) -> dict[str, float]:
    """Pillar 4: Prove how naive random K-fold makes the planted traps look deceptively great."""
    df = train_raw.copy()
    df["weight_clean"] = df["weight"].abs().fillna(df["weight"].abs().median())
    df["daily_mi"] = df["date"].map(df.groupby("date")["market_index"].mean())
    df["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT_CATEGORIES)
    inliers = detect_rate_outliers_huber(df)

    cols = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "weight_clean",
        "equipment",
        "market_index",
        "quote_signal",
        "doy",
        "dow",
    ]
    X = df[
        [
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "distance",
            "weight_clean",
            "equipment",
            "market_index",
            "quote_signal",
        ]
    ].copy()
    X["doy"] = df["date"].dt.dayofyear
    X["dow"] = df["date"].dt.dayofweek
    y = np.log(df["posted_rate"].values)

    oof = np.zeros(len(df))
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    for tr_i, va_i in kf.split(X):
        tr_clean = tr_i[inliers[tr_i]]
        m = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        )
        m.fit(X.iloc[tr_clean][cols], y[tr_clean])
        oof[va_i] = m.predict(X.iloc[va_i][cols])

    return compute_metrics(df["posted_rate"].values, np.exp(oof), clean_mask=inliers)
