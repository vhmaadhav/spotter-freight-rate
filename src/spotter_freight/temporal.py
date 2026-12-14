"""Disentangled parametric temporal decomposition head.

Solves the fatal tree-extrapolation failure on `market_index` + secular time trend (`t`)
+ equipment-specific quarter-end surges (`q_ramp`). Fit strictly out-of-fold inside
each training split via alternating Huber regression.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold

from spotter_freight.features import build_base_spatial_features, build_temporal_design_matrix


@dataclass
class DisentangledTemporalHead:
    """Alternating OOF parametric temporal head on log(posted_rate)."""

    huber_alpha: float = 1e-3
    huber_epsilon: float = 1.35
    n_oof_splits: int = 5
    random_state: int = 42
    model: HuberRegressor | None = None
    feature_names: list[str] = field(default_factory=list)
    coefs_: dict[str, float] = field(default_factory=dict)
    intercept_: float = 0.0

    def fit(self, train_df: pd.DataFrame, inlier_mask: np.ndarray | None = None) -> "DisentangledTemporalHead":
        """Estimate unbiased temporal parameters strictly on training inliers."""
        sub = train_df.loc[inlier_mask].copy() if inlier_mask is not None else train_df.copy()
        sub = sub.reset_index(drop=True)
        y = np.log(sub["posted_rate"].values.astype(float))
        X_s = build_base_spatial_features(sub)
        T = build_temporal_design_matrix(sub)
        self.feature_names = list(T.columns)

        # Out-of-fold spatial prediction so temporal Huber regression fits unbiased residuals
        oof_spatial = np.zeros(len(sub), dtype=float)
        kf = KFold(n_splits=self.n_oof_splits, shuffle=True, random_state=self.random_state)
        for tr_i, va_i in kf.split(X_s):
            m = lgb.LGBMRegressor(
                objective="huber",
                alpha=0.1,
                n_estimators=350,
                learning_rate=0.05,
                num_leaves=63,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbose=-1,
                n_jobs=-1,
            )
            m.fit(X_s.iloc[tr_i], y[tr_i])
            oof_spatial[va_i] = m.predict(X_s.iloc[va_i])

        resid = y - oof_spatial
        hub = HuberRegressor(
            epsilon=self.huber_epsilon,
            alpha=self.huber_alpha,
            max_iter=600,
        )
        hub.fit(T.values, resid)
        self.model = hub
        self.intercept_ = float(hub.intercept_)
        self.coefs_ = {k: float(v) for k, v in zip(self.feature_names, hub.coef_)}
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict additive log-rate temporal adjustment for any past or future dates."""
        assert self.model is not None, "Call fit() before predict()"
        T = build_temporal_design_matrix(df)
        return self.model.predict(T[self.feature_names].values)

    def summary_dict(self) -> dict[str, float]:
        return {"intercept": round(self.intercept_, 5), **{k: round(v, 5) for k, v in self.coefs_.items()}}
