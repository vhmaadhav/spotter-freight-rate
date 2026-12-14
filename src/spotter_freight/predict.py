"""Generate final validation_predictions.csv and data/december_chart_inputs.csv."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HOME", "/tmp/hf_home")

from spotter_freight.data import (
    clean_dataframe,
    enrich_december_inputs,
    load_raw_datasets,
)
from spotter_freight.rl_conformal import build_router_context

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
DATA_DIR = ROOT / "data"


def _predict_frame(payload: dict, df_clean: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    t_head = payload["temporal_head"]
    bundle = payload["spatial_bundle"]
    model_names: list[str] = payload["model_names"]
    static_weights: np.ndarray = payload["static_weights"]
    rl_router = payload["rl_router"]
    use_rl: bool = payload["use_rl_final"]

    t_pred = t_head.predict(df_clean)
    sp_preds = bundle.predict_all(df_clean)
    full_log = {m: sp_preds[m] + t_pred for m in sp_preds}
    pred_mat = np.column_stack([full_log[m] for m in model_names])

    priors = bundle.encoder.transform(df_clean)
    near_deg = np.maximum(
        priors["pickup_nearest_train_deg"].values,
        priors["delivery_nearest_train_deg"].values,
    )
    ctx = build_router_context(df_clean, pred_mat, nearest_train_deg=near_deg)

    if use_rl:
        weights = rl_router.predict_weights(ctx)
        final_log = np.sum(weights * pred_mat, axis=1)
    else:
        weights = np.tile(static_weights, (len(df_clean), 1))
        final_log = pred_mat @ static_weights

    return np.exp(final_log), {k: np.exp(v) for k, v in full_log.items()}, weights


def run_prediction_pipeline(payload: dict | None = None) -> None:
    if payload is None:
        model_path = MODELS_DIR / "spotter_final.pkl"
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing {model_path}. Run `uv run python -m spotter_freight.train` first.")
        with open(model_path, "rb") as f:
            payload = pickle.load(f)

    _, val_raw, template, dec_raw = load_raw_datasets()
    artifacts = payload["artifacts"]
    conformal = payload["conformal"]
    model_names = payload["model_names"]

    # 1. Predict all 12,000 validation loads
    val_clean = clean_dataframe(val_raw, artifacts, keep_quarantined=False)
    val_pred, val_by_model, val_weights = _predict_frame(payload, val_clean)
    val_lo80, val_hi80 = conformal.predict_intervals(val_pred, val_clean["equipment"], level=80)
    val_lo90, val_hi90 = conformal.predict_intervals(val_pred, val_clean["equipment"], level=90)

    pred_map = dict(zip(val_raw["load_id"].astype(str), val_pred))
    out_val = template[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(pred_map).round(2)

    out_val_path = ROOT / "validation_predictions.csv"
    out_val.to_csv(out_val_path, index=False)

    # Save rich diagnostic validation table (with intervals & model breakdown) for report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    val_diag = val_raw[["load_id", "date", "pickup", "delivery", "distance", "equipment", "market_index"]].copy()
    val_diag["has_unseen_city"] = val_clean["has_unseen_city"].values
    val_diag["predicted_rate"] = val_pred
    val_diag["lower_80"] = val_lo80
    val_diag["upper_80"] = val_hi80
    val_diag["lower_90"] = val_lo90
    val_diag["upper_90"] = val_hi90
    for k, v in val_by_model.items():
        val_diag[f"pred_{k}"] = v
    for idx, name in enumerate(model_names):
        val_diag[f"weight_{name}"] = val_weights[:, idx]
    val_diag.to_csv(REPORTS_DIR / "validation_with_intervals.csv", index=False)

    # 2. Predict all 31 fixed December chart days (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb)
    dec_enriched = enrich_december_inputs(dec_raw, artifacts)
    dec_clean = clean_dataframe(dec_enriched, artifacts, keep_quarantined=False)
    dec_pred, dec_by_model, _ = _predict_frame(payload, dec_clean)
    dec_lo80, dec_hi80 = conformal.predict_intervals(dec_pred, dec_clean["equipment"], level=80)
    dec_lo90, dec_hi90 = conformal.predict_intervals(dec_pred, dec_clean["equipment"], level=90)

    out_dec = dec_raw[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    out_dec["date"] = pd.to_datetime(out_dec["date"]).dt.strftime("%Y-%m-%d")
    out_dec["predicted_rate"] = np.round(dec_pred, 2)
    out_dec_path = DATA_DIR / "december_chart_inputs.csv"
    out_dec.to_csv(out_dec_path, index=False)

    dec_diag = out_dec.copy()
    dec_diag["daily_mi"] = dec_clean["daily_mi"].values
    dec_diag["lower_80"] = np.round(dec_lo80, 2)
    dec_diag["upper_80"] = np.round(dec_hi80, 2)
    dec_diag["lower_90"] = np.round(dec_lo90, 2)
    dec_diag["upper_90"] = np.round(dec_hi90, 2)
    for k, v in dec_by_model.items():
        dec_diag[f"pred_{k}"] = np.round(v, 2)
    dec_diag.to_csv(REPORTS_DIR / "december_with_intervals.csv", index=False)

    print(
        f"Wrote {out_val_path} ({len(out_val):,} rows, mean=${out_val['predicted_rate'].mean():.2f}, "
        f"min=${out_val['predicted_rate'].min():.2f}, max=${out_val['predicted_rate'].max():.2f})"
    )
    print(
        f"Wrote {out_dec_path} ({len(out_dec)} days, Dec 1=${dec_pred[0]:.2f} -> "
        f"Dec 31=${dec_pred[-1]:.2f}, range=${dec_pred.min():.2f}..${dec_pred.max():.2f})"
    )


if __name__ == "__main__":
    run_prediction_pipeline()
