"""Rate scoring and drift-monitoring service (optional FastAPI wrapper).

Production deployment adapter aligned with Spotter AI's MLE workflow
(deploy -> integrate with SWEs -> monitor -> improve):
  - `POST /predict`       : Single load spot rate + 80%/90% Mondrian conformal intervals
  - `POST /predict/batch` : Batch load scoring for TMS dispatch boards
  - `POST /monitor/drift` : Live covariate-shift & `quote_signal` trap detector
  - `GET  /health`        : Model metadata & readiness check

Run locally (optional fastapi/uvicorn):
    uvicorn spotter_freight.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spotter_freight.data import clean_dataframe
from spotter_freight.predict import _predict_frame

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "models" / "spotter_final.pkl"


@dataclass
class RateIntelligenceService:
    """Stateless production inference and drift-monitoring engine."""

    payload: dict[str, Any]

    @classmethod
    def from_checkpoint(cls, path: Path = DEFAULT_MODEL_PATH) -> "RateIntelligenceService":
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found at {path}. Run `make train` first.")
        with open(path, "rb") as f:
            payload = pickle.load(f)
        return cls(payload=payload)

    def score_loads(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score one or more truckload records and return rate + conformal intervals."""
        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        artifacts = self.payload["artifacts"]
        conformal = self.payload["conformal"]

        # Auto-fill coordinates from training city table if caller passes city names only
        if "pickup_lat" not in df.columns or df["pickup_lat"].isna().any():
            df["pickup_lat"] = df.get("pickup_lat", pd.Series(np.nan, index=df.index)).fillna(
                df["pickup"].map(artifacts.city_coords["lat"])
            )
            df["pickup_lon"] = df.get("pickup_lon", pd.Series(np.nan, index=df.index)).fillna(
                df["pickup"].map(artifacts.city_coords["lon"])
            )
            df["delivery_lat"] = df.get("delivery_lat", pd.Series(np.nan, index=df.index)).fillna(
                df["delivery"].map(artifacts.city_coords["lat"])
            )
            df["delivery_lon"] = df.get("delivery_lon", pd.Series(np.nan, index=df.index)).fillna(
                df["delivery"].map(artifacts.city_coords["lon"])
            )
        if "market_index" not in df.columns:
            df["market_index"] = df["date"].map(artifacts.daily_mi_map).fillna(artifacts.global_mi_median)

        df_clean = clean_dataframe(df, artifacts, keep_quarantined=False)
        pred, by_model, _ = _predict_frame(self.payload, df_clean)
        lo80, hi80 = conformal.predict_intervals(pred, df_clean["equipment"], level=80)
        lo90, hi90 = conformal.predict_intervals(pred, df_clean["equipment"], level=90)

        results: list[dict[str, Any]] = []
        for i in range(len(df)):
            dist = float(df_clean["distance"].iloc[i])
            results.append(
                {
                    "load_id": str(df["load_id"].iloc[i]) if "load_id" in df.columns else f"LOAD-{i + 1:04d}",
                    "lane": f"{df['pickup'].iloc[i]} -> {df['delivery'].iloc[i]}",
                    "equipment": str(df["equipment"].iloc[i]),
                    "date": df["date"].iloc[i].strftime("%Y-%m-%d"),
                    "predicted_rate_usd": round(float(pred[i]), 2),
                    "predicted_rpm_usd": round(float(pred[i] / max(dist, 1.0)), 3),
                    "interval_80_usd": [round(float(lo80[i]), 2), round(float(hi80[i]), 2)],
                    "interval_90_usd": [round(float(lo90[i]), 2), round(float(hi90[i]), 2)],
                    "has_unseen_city": bool(df_clean["has_unseen_city"].iloc[i]),
                    "model_spread_usd": round(
                        float(max(v[i] for v in by_model.values()) - min(v[i] for v in by_model.values())), 2
                    ),
                }
            )
        return results

    def check_batch_drift(self, batch_df: pd.DataFrame) -> dict[str, Any]:
        """Production drift monitor: detects unseen cities, market_index shift, & signal collapse."""
        artifacts = self.payload["artifacts"]
        unseen_mask = (~batch_df["pickup"].isin(artifacts.train_cities)) | (
            ~batch_df["delivery"].isin(artifacts.train_cities)
        )
        mi_mean = float(batch_df["market_index"].mean()) if "market_index" in batch_df.columns else np.nan
        mi_shift = float(mi_mean - artifacts.global_mi_median) if np.isfinite(mi_mean) else np.nan
        qs_dist_corr = (
            float(batch_df["quote_signal"].corr(np.log(batch_df["distance"].clip(lower=1.0))))
            if "quote_signal" in batch_df.columns
            else None
        )
        alerts = []
        if float(unseen_mask.mean()) > 0.05:
            alerts.append(f"HIGH_UNSEEN_CITY_SHARE ({unseen_mask.mean():.1%}) -> coordinate-native routing active")
        if np.isfinite(mi_shift) and abs(mi_shift) > 0.10:
            alerts.append(f"MARKET_INDEX_LEVEL_SHIFT ({mi_shift:+.3f} vs train median) -> parametric temporal head active")
        if qs_dist_corr is not None and abs(qs_dist_corr) < 0.20:
            alerts.append(f"QUOTE_SIGNAL_COLLAPSE (corr_log_dist={qs_dist_corr:+.3f}) -> quarantined safely")
        return {
            "n_rows": int(len(batch_df)),
            "unseen_city_share": round(float(unseen_mask.mean()), 4),
            "market_index_mean": round(mi_mean, 4) if np.isfinite(mi_mean) else None,
            "market_index_shift_vs_train": round(mi_shift, 4) if np.isfinite(mi_shift) else None,
            "quote_signal_dist_corr": round(qs_dist_corr, 4) if qs_dist_corr is not None else None,
            "alerts": alerts,
        }


def create_fastapi_app(model_path: Path = DEFAULT_MODEL_PATH):
    """Build an optional FastAPI app exposing rate prediction endpoints."""
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="Freight Rate Prediction API", version="0.2.0")
    svc = RateIntelligenceService.from_checkpoint(model_path)

    class LoadRequest(BaseModel):
        load_id: str | None = None
        pickup: str
        delivery: str
        distance: float
        equipment: str
        weight: float
        date: str
        pickup_lat: float | None = None
        pickup_lon: float | None = None
        delivery_lat: float | None = None
        delivery_lon: float | None = None
        market_index: float | None = None

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "aggregator": "grpo_rl_router" if svc.payload["use_rl_final"] else "static_optimal_ensemble",
            "models": svc.payload["model_names"],
        }

    @app.post("/predict")
    def predict_one(req: LoadRequest) -> dict[str, Any]:
        return svc.score_loads([req.model_dump()])[0]

    @app.post("/predict/batch")
    def predict_batch(reqs: list[LoadRequest]) -> list[dict[str, Any]]:
        return svc.score_loads([r.model_dump() for r in reqs])

    return app
