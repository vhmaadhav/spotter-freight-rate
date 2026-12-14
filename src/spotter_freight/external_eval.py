"""Stage 4: External Cross-Dataset Generalization Benchmark on Hugging Face Freight Data.

Validates our exact 4-stage ladder (Stock Zero-Shot TabICLv2 -> Train-from-Scratch
GBDT/TabM -> SFT TabICLv2 Adapter -> GRPO RL Meta-Router) on an independent public
freight dataset: `CtrlAltDEviL/freight_forwarding` (MIT license, temporal 2024 train
-> 2025 Q1 out-of-time test predicting `Freight Revenue`).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold

from spotter_freight.cv import compute_metrics
from spotter_freight.models import (
    BaggedTabICLRegressor,
    SpatialTabMRegressor,
    TabICLSFTAdapter,
    set_all_seeds,
)
from spotter_freight.rl_conformal import GRPOMetaRouter, fit_static_optimal_weights

EXTERNAL_CACHE = Path("/tmp/hf_check/ctrlalt/simulated-shipments.parquet")


def _ensure_external_parquet() -> Path:
    if EXTERNAL_CACHE.is_file():
        return EXTERNAL_CACHE
    EXTERNAL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id="CtrlAltDEviL/freight_forwarding",
        filename="simulated-shipments.parquet",
        repo_type="dataset",
        local_dir=str(EXTERNAL_CACHE.parent),
    )
    return Path(downloaded)


def run_external_freight_benchmark(seed: int = 42, max_train_rows: int = 20_000) -> dict[str, object]:
    """Run temporal 4-stage generalization test on HF CtrlAltDEviL/freight_forwarding."""
    set_all_seeds(seed)
    pq_path = _ensure_external_parquet()
    raw = pd.read_parquet(pq_path)

    # Filter to active priced shipments with valid positive revenue & weight
    raw["date"] = pd.to_datetime(raw["Created Date"], errors="coerce")
    raw["rev"] = pd.to_numeric(raw["Freight Revenue"], errors="coerce")
    raw["wt"] = pd.to_numeric(raw["Chargeable Weight (kg)"], errors="coerce")
    raw["vol"] = pd.to_numeric(raw["Chargeable Volume (cbm)"], errors="coerce").fillna(0.0)
    raw["teu"] = pd.to_numeric(raw["Chargeable TEUs"], errors="coerce").fillna(0.0)

    df = raw[(raw["date"].notna()) & (raw["rev"] >= 50.0) & (raw["rev"] <= 25_000.0) & (raw["wt"] > 0)].copy()
    df = df.sort_values("date").reset_index(drop=True)

    # Strict temporal split: Train 2024-01..2024-12 -> Val 2025-01..2025-04 (OOT!)
    tr_full = df[(df["date"] >= "2024-01-01") & (df["date"] < "2025-01-01")].copy()
    te_df = df[df["date"] >= "2025-01-01"].copy()

    if len(tr_full) > max_train_rows:
        tr_full = tr_full.sample(n=max_train_rows, random_state=seed).sort_values("date").reset_index(drop=True)
    if len(te_df) > 8_000:
        te_df = te_df.sample(n=8_000, random_state=seed).sort_values("date").reset_index(drop=True)

    # Split train into 80% base-train + 20% temporal calibration slice for RL router (zero leakage)
    cal_cut = int(0.8 * len(tr_full))
    tr_df = tr_full.iloc[:cal_cut].reset_index(drop=True)
    cal_df = tr_full.iloc[cal_cut:].reset_index(drop=True)

    cat_cols = ["Transport Mode", "Packing Mode", "INCOTerms", "Origin", "Destination", "Direction"]

    def _fe(frame: pd.DataFrame, freq_maps: dict | None = None, te_maps: dict | None = None):
        X = pd.DataFrame(index=frame.index)
        X["log_wt"] = np.log1p(frame["wt"].values.astype(float))
        X["log_vol"] = np.log1p(np.clip(frame["vol"].values.astype(float), 0.0, None))
        X["teu"] = frame["teu"].values.astype(float)
        X["dow"] = frame["date"].dt.dayofweek.astype(float)
        X["month"] = frame["date"].dt.month.astype(float)
        X["is_qend"] = (frame["date"].dt.month.values % 3 == 0).astype(float)
        X["t"] = (frame["date"] - pd.Timestamp("2024-01-01")).dt.days.values / 365.0
        for c in cat_cols:
            s = frame[c].fillna("UNK").astype(str)
            if freq_maps is not None:
                X[f"{c}_freq"] = s.map(freq_maps[c]).fillna(0.0).astype(float)
            if te_maps is not None:
                X[f"{c}_te"] = s.map(te_maps[c]).fillna(te_maps["_global"]).astype(float)
        return X.astype(np.float32)

    # Fit frequency & smoothed target encodings strictly on tr_df
    y_tr = np.log(tr_df["rev"].values.astype(float))
    y_cal = np.log(cal_df["rev"].values.astype(float))
    y_te = np.log(te_df["rev"].values.astype(float))
    y_te_raw = te_df["rev"].values.astype(float)
    y_cal_raw = cal_df["rev"].values.astype(float)

    freq_maps = {c: tr_df[c].fillna("UNK").astype(str).value_counts(normalize=True).to_dict() for c in cat_cols}
    global_y = float(np.mean(y_tr))
    te_maps: dict = {"_global": global_y}
    for c in cat_cols:
        g = tr_df.assign(_y=y_tr).groupby(tr_df[c].fillna("UNK").astype(str))["_y"].agg(["mean", "count"])
        te_maps[c] = ((g["mean"] * g["count"] + 20.0 * global_y) / (g["count"] + 20.0)).to_dict()

    # OOF TE for tr_df to avoid target leakage
    X_tr = _fe(tr_df, freq_maps=freq_maps, te_maps=te_maps)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    for c in cat_cols:
        oof_col = np.full(len(tr_df), global_y, dtype=np.float32)
        s_all = tr_df[c].fillna("UNK").astype(str)
        for a, b in kf.split(tr_df):
            ga = pd.DataFrame({"k": s_all.iloc[a], "y": y_tr[a]}).groupby("k")["y"].agg(["mean", "count"])
            m_fold = ((ga["mean"] * ga["count"] + 20.0 * global_y) / (ga["count"] + 20.0)).to_dict()
            oof_col[b] = s_all.iloc[b].map(m_fold).fillna(global_y).values
        X_tr[f"{c}_te"] = oof_col

    X_cal = _fe(cal_df, freq_maps=freq_maps, te_maps=te_maps)
    X_te = _fe(te_df, freq_maps=freq_maps, te_maps=te_maps)

    # Disentangled linear trend head on OOF baseline residuals (avoids confounding t with shipment mix!)
    feat_no_t = [c for c in X_tr.columns if c != "t"]
    oof_base = np.zeros(len(X_tr), dtype=np.float64)
    for a, b in KFold(n_splits=4, shuffle=True, random_state=seed).split(X_tr):
        mb = lgb.LGBMRegressor(
            n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=-1
        ).fit(X_tr.iloc[a][feat_no_t], y_tr[a])
        oof_base[b] = mb.predict(X_tr.iloc[b][feat_no_t])
    hub = HuberRegressor(max_iter=300, alpha=1.0).fit(X_tr[["t", "is_qend"]].values, y_tr - oof_base)
    t_tr = hub.predict(X_tr[["t", "is_qend"]].values)
    t_cal = hub.predict(X_cal[["t", "is_qend"]].values)
    t_te = hub.predict(X_te[["t", "is_qend"]].values)
    y_tr_res = y_tr - t_tr

    # Stage 0A: Stock default LightGBM (raw log target, no trend decomposition)
    stock_lgbm = lgb.LGBMRegressor(random_state=seed, verbose=-1, n_jobs=-1).fit(X_tr, y_tr)
    p_stock_lgbm = np.exp(stock_lgbm.predict(X_te))

    # Stage 0B: Stock Zero-Shot HF TabICLv2
    tfm = BaggedTabICLRegressor(n_bags=2, context_size=2500, n_estimators=2, seed=seed)
    tfm.fit(X_tr[feat_no_t], y_tr_res)
    p_tfm_cal_res = tfm.predict(X_cal[feat_no_t])
    p_tfm_te_res = tfm.predict(X_te[feat_no_t])
    p_tfm_te = np.exp(p_tfm_te_res + t_te)

    # Stage 1: Train-from-Scratch Disentangled GBDT Triad + TabM
    m_lgb = lgb.LGBMRegressor(
        objective="huber", alpha=0.5, n_estimators=600, learning_rate=0.03, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=-1,
    ).fit(X_tr[feat_no_t], y_tr_res)
    m_cb = CatBoostRegressor(
        loss_function="RMSE", iterations=700, learning_rate=0.05, depth=7,
        random_seed=seed, verbose=False, thread_count=-1,
    ).fit(X_tr[feat_no_t], y_tr_res)
    m_xgb = xgb.XGBRegressor(
        objective="reg:squarederror", n_estimators=600, learning_rate=0.03,
        max_depth=7, subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=seed, n_jobs=-1,
    ).fit(X_tr[feat_no_t], y_tr_res)
    m_tabm = SpatialTabMRegressor(hidden_dim=128, k_heads=8, epochs=18, seed=seed).fit(X_tr[feat_no_t], y_tr_res)

    # Stage 2: SFT TabICLv2 Adapter (trained on OOF TabICL predictions over 3,500-row sample)
    rng_ext = np.random.default_rng(seed)
    sft_n = min(3_500, len(X_tr))
    sft_i = rng_ext.choice(len(X_tr), size=sft_n, replace=False) if len(X_tr) > sft_n else np.arange(len(X_tr))
    X_tr_sft = X_tr.iloc[sft_i].reset_index(drop=True)
    y_tr_sft = y_tr_res[sft_i]
    oof_tfm = np.zeros(len(X_tr_sft), dtype=np.float64)
    for a, b in KFold(n_splits=2, shuffle=True, random_state=seed).split(X_tr_sft):
        f_tfm = BaggedTabICLRegressor(n_bags=1, context_size=2500, n_estimators=2, seed=seed)
        f_tfm.fit(X_tr_sft.iloc[a][feat_no_t], y_tr_sft[a])
        oof_tfm[b] = f_tfm.predict(X_tr_sft.iloc[b][feat_no_t])
    sft_tfm = TabICLSFTAdapter(epochs=30, seed=seed).fit_with_precomputed_base(
        X_tr_sft[feat_no_t], y_tr_sft, oof_tfm, tfm
    )
    p_sft_cal_res = sft_tfm.predict_with_base(X_cal[feat_no_t], p_tfm_cal_res)
    p_sft_te_res = sft_tfm.predict_with_base(X_te[feat_no_t], p_tfm_te_res)

    # Collect calibration & test log predictions for Stage 3 RL Meta-Router
    names = ["lgbm", "catboost", "xgboost", "tabm", "tabicl_sft"]
    P_cal = np.column_stack(
        [
            m_lgb.predict(X_cal[feat_no_t]) + t_cal,
            m_cb.predict(X_cal[feat_no_t]) + t_cal,
            m_xgb.predict(X_cal[feat_no_t]) + t_cal,
            m_tabm.predict(X_cal[feat_no_t]) + t_cal,
            p_sft_cal_res + t_cal,
        ]
    )
    P_te = np.column_stack(
        [
            m_lgb.predict(X_te[feat_no_t]) + t_te,
            m_cb.predict(X_te[feat_no_t]) + t_te,
            m_xgb.predict(X_te[feat_no_t]) + t_te,
            m_tabm.predict(X_te[feat_no_t]) + t_te,
            p_sft_te_res + t_te,
        ]
    )

    clean_cal = np.ones(len(y_cal_raw), dtype=bool)
    clean_te = np.ones(len(y_te_raw), dtype=bool)
    w_static = fit_static_optimal_weights(P_cal, y_cal_raw, clean_cal)
    p_static_te = np.exp(P_te @ w_static)

    # Contextual RL Router (GRPO)
    S_cal = np.column_stack([X_cal[["log_wt", "log_vol", "is_qend"]].values, np.std(P_cal, axis=1)]).astype(np.float32)
    S_te = np.column_stack([X_te[["log_wt", "log_vol", "is_qend"]].values, np.std(P_te, axis=1)]).astype(np.float32)
    router = GRPOMetaRouter(n_steps=120, group_size=16, seed=seed).fit(S_cal, P_cal, y_cal_raw, clean_cal, names)
    p_rl_te = np.exp(router.predict_log(S_te, P_te))

    def _m(pred: np.ndarray) -> dict[str, float]:
        r = compute_metrics(y_te_raw, pred, clean_mask=clean_te)
        return {"mae": round(r["all_mae"], 2), "rmse": round(r["all_rmse"], 2), "mape": round(r["all_mape"], 4)}

    return {
        "dataset": "HuggingFace: CtrlAltDEviL/freight_forwarding (MIT)",
        "train_period": "2024-01 to 2024-12",
        "test_period": "2025-01 to 2025-04 (strict OOT)",
        "n_train": int(len(tr_df)),
        "n_cal": int(len(cal_df)),
        "n_test": int(len(te_df)),
        "stages": {
            "stage0_stock_lgbm": _m(p_stock_lgbm),
            "stage0_zeroshot_tabiclv2": _m(p_tfm_te),
            "stage1_scratch_lgbm": _m(np.exp(P_te[:, 0])),
            "stage1_scratch_catboost": _m(np.exp(P_te[:, 1])),
            "stage1_scratch_xgboost": _m(np.exp(P_te[:, 2])),
            "stage1_scratch_tabm": _m(np.exp(P_te[:, 3])),
            "stage2_sft_tabiclv2_adapter": _m(np.exp(P_te[:, 4])),
            "stage3_static_ensemble": _m(p_static_te),
            "stage3_grpo_rl_router": _m(p_rl_te),
        },
        "static_weights": {k: round(float(v), 4) for k, v in zip(names, w_static)},
    }
