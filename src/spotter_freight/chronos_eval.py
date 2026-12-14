"""Zero-Shot Amazon Chronos-2 Time-Series Foundation Model benchmark on daily rate residuals.

Evaluates `autogluon/chronos-2-small` on the exact same 4 expanding rolling-origin folds
(<=Jun->Jul, <=Jul->Aug, <=Aug->Sep, <=Sep->Oct) forecasting the daily log-rate residual
time series `res(t)` against our Disentangled Parametric Huber Temporal Head.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from spotter_freight.data import detect_rate_outliers_huber
from spotter_freight.features import build_base_spatial_features
from spotter_freight.temporal import DisentangledTemporalHead


def run_chronos2_temporal_benchmark(train_clean: pd.DataFrame, seed: int = 42) -> dict[str, object]:
    """Compare Zero-Shot Amazon Chronos-2 vs. our Parametric Huber Temporal Head on daily OOT RMSE."""
    try:
        from chronos import Chronos2Pipeline
    except Exception as exc:
        return {"status": "skipped", "reason": str(exc)}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(
        "autogluon/chronos-2-small",
        device_map=dev,
        dtype=torch.float32,
    )

    inliers = detect_rate_outliers_huber(train_clean)
    sub = train_clean.loc[inliers].reset_index(drop=True)
    y = np.log(sub["posted_rate"].values.astype(float))
    X_s = build_base_spatial_features(sub)

    # Fit static spatial baseline on all inliers strictly to extract the pure daily market series
    m_s = lgb.LGBMRegressor(
        objective="huber", n_estimators=500, learning_rate=0.04, num_leaves=63, random_state=seed, verbose=-1, n_jobs=-1
    ).fit(X_s, y)
    sub["res"] = y - m_s.predict(X_s)

    daily = (
        sub.groupby("date")
        .agg(target=("res", "mean"), daily_mi=("daily_mi", "mean"))
        .sort_index()
        .reset_index()
    )
    daily["item_id"] = "spotter_us_spot"
    daily["timestamp"] = pd.to_datetime(daily["date"])

    fold_rows = []
    for test_mo in [7, 8, 9, 10]:
        tr_d = daily[daily["timestamp"].dt.month < test_mo].copy()
        te_d = daily[daily["timestamp"].dt.month == test_mo].copy()
        horizon = len(te_d)

        # 1. Zero-Shot Chronos-2 univariate & covariate-informed forecast
        ctx_df = tr_d[["item_id", "timestamp", "target", "daily_mi"]]
        fut_df = te_d[["item_id", "timestamp", "daily_mi"]]
        try:
            pred_cov_df = pipe.predict_df(
                ctx_df,
                future_df=fut_df,
                prediction_length=horizon,
                quantile_levels=[0.5],
                id_column="item_id",
                timestamp_column="timestamp",
                target="target",
            )
            c2_cov = pred_cov_df["0.5"].values[:horizon]
        except Exception:
            c2_cov = None

        pred_uni_df = pipe.predict_df(
            tr_d[["item_id", "timestamp", "target"]],
            prediction_length=horizon,
            quantile_levels=[0.5],
            id_column="item_id",
            timestamp_column="timestamp",
            target="target",
        )
        c2_uni = pred_uni_df["0.5"].values[:horizon]

        # 2. Our Disentangled Parametric Huber Temporal Head fit strictly on train_clean months < test_mo
        tr_rows = train_clean[train_clean["date"].dt.month < test_mo].reset_index(drop=True)
        tr_in = detect_rate_outliers_huber(tr_rows)
        th = DisentangledTemporalHead(random_state=seed).fit(tr_rows, inlier_mask=tr_in)
        # Predict mean daily adjustment on test month rows and align baseline offset to training mean
        te_rows = sub[sub["date"].dt.month == test_mo].copy()
        tr_sub = sub[sub["date"].dt.month < test_mo].copy()
        offset = float(tr_sub["res"].mean() - th.predict(tr_sub).mean())
        te_rows["th_pred"] = th.predict(te_rows) + offset
        th_daily = te_rows.groupby("date")["th_pred"].mean().reindex(te_d["date"]).values

        y_true = te_d["target"].values
        row = {
            "fold": f"M{test_mo:02d}",
            "chronos2_univariate_rmse_pct": round(float(np.sqrt(np.mean((c2_uni - y_true) ** 2)) * 100.0), 3),
            "parametric_huber_head_rmse_pct": round(float(np.sqrt(np.mean((th_daily - y_true) ** 2)) * 100.0), 3),
        }
        if c2_cov is not None:
            row["chronos2_with_mi_covariate_rmse_pct"] = round(
                float(np.sqrt(np.mean((c2_cov - y_true) ** 2)) * 100.0), 3
            )
        fold_rows.append(row)

    summary = {
        "model": "HuggingFace: autogluon/chronos-2-small (zero-shot)",
        "folds": fold_rows,
        "mean_chronos2_univariate_rmse_pct": round(
            float(np.mean([r["chronos2_univariate_rmse_pct"] for r in fold_rows])), 3
        ),
        "mean_parametric_huber_head_rmse_pct": round(
            float(np.mean([r["parametric_huber_head_rmse_pct"] for r in fold_rows])), 3
        ),
    }
    if all("chronos2_with_mi_covariate_rmse_pct" in r for r in fold_rows):
        summary["mean_chronos2_with_mi_covariate_rmse_pct"] = round(
            float(np.mean([r["chronos2_with_mi_covariate_rmse_pct"] for r in fold_rows])), 3
        )
    return summary
