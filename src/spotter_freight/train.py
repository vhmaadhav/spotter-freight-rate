"""End-to-end training, 4-pillar validation, 4-stage benchmark ladder, and final model export."""

from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HOME", "/tmp/hf_home")

from spotter_freight.cv import (
    compute_metrics,
    make_city_holdout_folds,
    make_rolling_origin_folds,
    run_adversarial_validation,
    run_random_kfold_trap_demo,
)
from spotter_freight.data import (
    audit_quote_signal_trap,
    clean_dataframe,
    detect_rate_outliers_huber,
    fit_cleaning_artifacts,
    load_raw_datasets,
)
from spotter_freight.external_eval import run_external_freight_benchmark
from spotter_freight.features import build_base_spatial_features, encode_numeric_matrix
from spotter_freight.models import (
    BaggedTabICLRegressor,
    SpatialBackboneBundle,
    fit_predict_naive_stock_lgbm,
    fit_spatial_backbone_bundle,
    set_all_seeds,
)
from spotter_freight.rl_conformal import (
    GRPOMetaRouter,
    MondrianConformalCalibrator,
    build_router_context,
    compute_verifiable_composite_reward,
    fit_static_optimal_weights,
    run_spotter_lens_mdp_simulation,
)
from spotter_freight.temporal import DisentangledTemporalHead

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def _summarize_folds(fold_metrics: list[dict[str, float]]) -> dict[str, float]:
    keys = fold_metrics[0].keys()
    return {k: round(float(np.mean([fm[k] for fm in fold_metrics])), 4) for k in keys}


def run_training_pipeline(
    seed: int = 42,
    run_tabicl: bool = True,
    run_tabpfn: bool = False,
    run_chronos: bool = False,
    run_external: bool = True,
    city_holdout_repeats: int = 3,
) -> dict[str, object]:
    t_start = time.time()
    set_all_seeds(seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading datasets & running forensic trap audits...")
    train_raw, val_raw, _, _ = load_raw_datasets()
    qs_audit = audit_quote_signal_trap(train_raw, val_raw)
    qs_audit.to_csv(REPORTS_DIR / "quote_signal_audit.csv", index=False)

    # Fit covariate-only cleaning artifacts (zero target leakage)
    artifacts = fit_cleaning_artifacts(train_raw, extra_covariate_frames=[val_raw])
    train_clean = clean_dataframe(train_raw, artifacts, keep_quarantined=False)

    # Full-train clean mask ONLY for consistent evaluation labeling of clean vs corrupted rows
    # (inside every CV fold, training outliers are detected strictly using that fold's train split!)
    eval_inlier_mask = detect_rate_outliers_huber(train_clean)
    n_outliers = int((~eval_inlier_mask).sum())
    print(f"    Detected {n_outliers} rate outliers ({n_outliers / len(train_clean):.2%}) via 2-pass Huber/MAD.")

    print("[2/7] Running Pillar 3 (Adversarial Validation) & Pillar 4 (Random K-Fold Trap)...")
    adv_res = run_adversarial_validation(train_raw, val_raw, seed=seed)
    kfold_trap = run_random_kfold_trap_demo(train_raw, seed=seed)
    print(
        f"    Adversarial AUC (all)={adv_res['auc_all_features']} | "
        f"Random K-Fold Trap clean MAE=${kfold_trap['clean_mae']:.2f}"
    )

    print("[3/7] Running Pillar 1: 4-Fold Expanding Rolling-Origin CV (Stages 0, 1, 2)...")
    rolling_folds = make_rolling_origin_folds(train_clean)
    model_names = (
        ["lgbm", "catboost", "xgboost", "tabm"]
        + (["tabicl_sft"] if run_tabicl else [])
        + (["tabpfn_sft"] if run_tabpfn else [])
    )

    stage0_naive_all_folds: list[dict[str, float]] = []
    stage0_naive_mi_folds: list[dict[str, float]] = []
    stage0_tabicl_raw_folds: list[dict[str, float]] = []
    all_tracked = (
        ["lgbm", "catboost", "xgboost", "tabm"]
        + (["tabicl_zero", "tabicl_sft"] if run_tabicl else [])
        + (["tabpfn_zero", "tabpfn_sft"] if run_tabpfn else [])
    )
    per_model_folds: dict[str, list[dict[str, float]]] = {m: [] for m in all_tracked}
    temporal_coefs_by_fold: dict[str, dict[str, float]] = {}

    # Store OOT predictions per fold for strictly out-of-fold Stage 3 RL & Conformal evaluation
    oot_store: list[dict[str, object]] = []

    for fold in rolling_folds:
        f_t0 = time.time()
        tr_raw = train_raw.iloc[fold.train_idx].reset_index(drop=True)
        te_raw = train_raw.iloc[fold.test_idx].reset_index(drop=True)
        tr_df = train_clean.iloc[fold.train_idx].reset_index(drop=True)
        te_df = train_clean.iloc[fold.test_idx].reset_index(drop=True)
        y_te = te_df["posted_rate"].values.astype(float)
        te_clean_mask = eval_inlier_mask[fold.test_idx]

        # Strictly inside-fold training outlier detection
        tr_inliers = detect_rate_outliers_huber(tr_df)
        tr_in_df = tr_df.loc[tr_inliers].reset_index(drop=True)

        # Stage 0A: Naive Stock LightGBM (all raw features incl. quote_signal & raw market_index)
        p_s0_all = fit_predict_naive_stock_lgbm(tr_raw, te_raw, include_quote_signal=True, include_raw_mi=True, seed=seed)
        stage0_naive_all_folds.append(compute_metrics(y_te, p_s0_all, te_clean_mask))

        # Stage 0B: Stock LightGBM (no quote_signal, raw market_index -> hits tree extrapolation trap!)
        p_s0_mi = fit_predict_naive_stock_lgbm(tr_raw, te_raw, include_quote_signal=False, include_raw_mi=True, seed=seed)
        stage0_naive_mi_folds.append(compute_metrics(y_te, p_s0_mi, te_clean_mask))

        # Stage 0C: Stock Zero-Shot HF TabICLv2 directly on raw-cleaned features (no temporal head!)
        if run_tabicl:
            X_s0_tr = encode_numeric_matrix(build_base_spatial_features(tr_in_df))
            X_s0_tr["daily_mi"] = tr_in_df["daily_mi"].values.astype(np.float32)
            X_s0_tr["dow"] = tr_in_df["date"].dt.dayofweek.values.astype(np.float32)
            X_s0_te = encode_numeric_matrix(build_base_spatial_features(te_df))
            X_s0_te["daily_mi"] = te_df["daily_mi"].values.astype(np.float32)
            X_s0_te["dow"] = te_df["date"].dt.dayofweek.values.astype(np.float32)
            tfm_raw = BaggedTabICLRegressor(n_bags=2, context_size=2500, n_estimators=2, seed=seed)
            tfm_raw.fit(X_s0_tr, np.log(tr_in_df["posted_rate"].values.astype(float)))
            p_s0_tfm = np.exp(tfm_raw.predict(X_s0_te))
            stage0_tabicl_raw_folds.append(compute_metrics(y_te, p_s0_tfm, te_clean_mask))

        # Stage 1 & 2: Disentangled Temporal Head + Diverse Spatial Backbones
        t_head = DisentangledTemporalHead(random_state=seed).fit(tr_df, inlier_mask=tr_inliers)
        temporal_coefs_by_fold[fold.name] = t_head.summary_dict()
        t_pred_tr = t_head.predict(tr_in_df)
        t_pred_te = t_head.predict(te_df)
        y_spatial_tr = np.log(tr_in_df["posted_rate"].values.astype(float)) - t_pred_tr

        bundle = fit_spatial_backbone_bundle(
            tr_in_df, y_spatial_tr, run_tabicl=run_tabicl, run_tabpfn=run_tabpfn, seed=seed
        )
        spatial_preds = bundle.predict_all(te_df)

        full_log_preds: dict[str, np.ndarray] = {}
        for m_name, sp in spatial_preds.items():
            log_p = sp + t_pred_te
            full_log_preds[m_name] = log_p
            per_model_folds[m_name].append(compute_metrics(y_te, np.exp(log_p), te_clean_mask))

        # Nearest training coordinate distance for RL routing context
        te_priors = bundle.encoder.transform(te_df)
        near_deg = np.maximum(
            te_priors["pickup_nearest_train_deg"].values,
            te_priors["delivery_nearest_train_deg"].values,
        )
        pred_mat = np.column_stack([full_log_preds[m] for m in model_names])
        ctx = build_router_context(te_df, pred_mat, nearest_train_deg=near_deg)

        oot_store.append(
            {
                "fold": fold.name,
                "df": te_df,
                "y_true": y_te,
                "clean_mask": te_clean_mask,
                "pred_mat": pred_mat,
                "context": ctx,
            }
        )

        print(
            f"    Fold {fold.name} ({time.time() - f_t0:.1f}s) | "
            f"Stock(+qs)=${stage0_naive_all_folds[-1]['clean_mae']:.2f} | "
            f"Stock(+mi)=${stage0_naive_mi_folds[-1]['clean_mae']:.2f} | "
            f"LGBM=${per_model_folds['lgbm'][-1]['clean_mae']:.2f} | "
            f"CB=${per_model_folds['catboost'][-1]['clean_mae']:.2f} | "
            f"XGB=${per_model_folds['xgboost'][-1]['clean_mae']:.2f} | "
            f"TabM=${per_model_folds['tabm'][-1]['clean_mae']:.2f}"
            + (
                f" | TabICL0=${per_model_folds['tabicl_zero'][-1]['clean_mae']:.2f}"
                f" | TabICL-SFT=${per_model_folds['tabicl_sft'][-1]['clean_mae']:.2f}"
                if run_tabicl
                else ""
            )
            + (
                f" | TabPFN0=${per_model_folds['tabpfn_zero'][-1]['clean_mae']:.2f}"
                f" | TabPFN-SFT=${per_model_folds['tabpfn_sft'][-1]['clean_mae']:.2f}"
                if run_tabpfn
                else ""
            )
        )

    print("[4/7] Running Stage 3: Leave-One-Fold-Out RL (GRPO) Meta-Router, conformal intervals & bid simulation...")
    uniform_folds, static_folds, rl_folds = [], [], []
    all_oot_y, all_oot_pred_rl, all_oot_pred_static, all_oot_clean, all_oot_eq, all_oot_dist = (
        [], [], [], [], [], []
    )
    conformal_cov80, conformal_cov90 = [], []

    for i in range(len(oot_store)):
        # Fit meta-router & conformal calibrator strictly on the OTHER 3 OOT folds!
        cal_P = np.vstack([oot_store[j]["pred_mat"] for j in range(len(oot_store)) if j != i])
        cal_S = np.vstack([oot_store[j]["context"] for j in range(len(oot_store)) if j != i])
        cal_y = np.concatenate([oot_store[j]["y_true"] for j in range(len(oot_store)) if j != i])
        cal_c = np.concatenate([oot_store[j]["clean_mask"] for j in range(len(oot_store)) if j != i])
        cal_eq = pd.concat([oot_store[j]["df"]["equipment"] for j in range(len(oot_store)) if j != i], ignore_index=True)

        te_P = oot_store[i]["pred_mat"]
        te_S = oot_store[i]["context"]
        te_y = oot_store[i]["y_true"]
        te_c = oot_store[i]["clean_mask"]
        te_df = oot_store[i]["df"]

        # Uniform blend
        p_unif = np.exp(np.mean(te_P, axis=1))
        uniform_folds.append(compute_metrics(te_y, p_unif, te_c))

        # Static optimal simplex
        w_stat = fit_static_optimal_weights(cal_P, cal_y, cal_c)
        p_stat = np.exp(te_P @ w_stat)
        static_folds.append(compute_metrics(te_y, p_stat, te_c))

        # GRPO Contextual RL Meta-Router
        router = GRPOMetaRouter(n_steps=160, group_size=16, kl_beta=0.05, seed=seed + i)
        router.fit(cal_S, cal_P, cal_y, cal_c, model_names)
        p_rl = np.exp(router.predict_log(te_S, te_P))
        rl_folds.append(compute_metrics(te_y, p_rl, te_c))

        # Mondrian Conformal calibration on cal clean rows -> verify coverage on held-out fold!
        cal_pred_rl = np.exp(router.predict_log(cal_S, cal_P))
        conf = MondrianConformalCalibrator().fit(cal_y[cal_c], cal_pred_rl[cal_c], cal_eq[cal_c])
        lo80, hi80 = conf.predict_intervals(p_rl, te_df["equipment"], level=80)
        lo90, hi90 = conf.predict_intervals(p_rl, te_df["equipment"], level=90)
        conformal_cov80.append(float(np.mean((te_y[te_c] >= lo80[te_c]) & (te_y[te_c] <= hi80[te_c]))))
        conformal_cov90.append(float(np.mean((te_y[te_c] >= lo90[te_c]) & (te_y[te_c] <= hi90[te_c]))))

        all_oot_y.append(te_y)
        all_oot_pred_rl.append(p_rl)
        all_oot_pred_static.append(p_stat)
        all_oot_clean.append(te_c)
        all_oot_eq.append(te_df["equipment"])
        all_oot_dist.append(te_df["distance"].values)

    # Concatenate all 4 OOT folds for final meta-router, conformal calibrator & bid simulation
    full_oot_P = np.vstack([x["pred_mat"] for x in oot_store])
    full_oot_S = np.vstack([x["context"] for x in oot_store])
    full_oot_y = np.concatenate(all_oot_y)
    full_oot_c = np.concatenate(all_oot_clean)
    full_oot_eq = pd.concat(all_oot_eq, ignore_index=True)
    full_oot_dist = np.concatenate(all_oot_dist)
    full_oot_pred_rl = np.concatenate(all_oot_pred_rl)
    full_oot_pred_static = np.concatenate(all_oot_pred_static)

    # Scientific gate: choose between GRPO RL Router and Static Optimal Blend strictly by OOT composite reward!
    rl_oot_reward = compute_verifiable_composite_reward(full_oot_y, full_oot_pred_rl, full_oot_c)
    stat_oot_reward = compute_verifiable_composite_reward(full_oot_y, full_oot_pred_static, full_oot_c)
    use_rl_final = rl_oot_reward >= stat_oot_reward
    best_oot_pred = full_oot_pred_rl if use_rl_final else full_oot_pred_static

    final_static_weights = fit_static_optimal_weights(full_oot_P, full_oot_y, full_oot_c)
    final_rl_router = GRPOMetaRouter(n_steps=180, group_size=16, kl_beta=0.05, seed=seed).fit(
        full_oot_S, full_oot_P, full_oot_y, full_oot_c, model_names
    )
    final_conformal = MondrianConformalCalibrator().fit(
        full_oot_y[full_oot_c], best_oot_pred[full_oot_c], full_oot_eq[full_oot_c]
    )
    lo90_all, hi90_all = final_conformal.predict_intervals(best_oot_pred, full_oot_eq, level=90)
    mdp_sim = run_spotter_lens_mdp_simulation(
        full_oot_y[full_oot_c],
        best_oot_pred[full_oot_c],
        lo90_all[full_oot_c],
        hi90_all[full_oot_c],
        full_oot_dist[full_oot_c],
        full_oot_eq[full_oot_c],
        seed=seed,
    )
    print(
        f"    OOT Static MAE=${_summarize_folds(static_folds)['clean_mae']:.2f} | "
        f"OOT GRPO RL MAE=${_summarize_folds(rl_folds)['clean_mae']:.2f} | "
        f"Selected={'GRPO_RL' if use_rl_final else 'Static_Blend'} | "
        f"Conformal 90% cov={np.mean(conformal_cov90):.3f} | "
        f"MDP Lift=+${mdp_sim['rl_lift_vs_naive_usd']}/load"
    )

    # Error breakdown on OOT folds (equipment & distance band)
    oot_df_all = pd.concat([x["df"] for x in oot_store], ignore_index=True)
    oot_df_all["y_true"] = full_oot_y
    oot_df_all["y_pred"] = best_oot_pred
    oot_df_all["clean"] = full_oot_c
    oot_df_all["abs_err"] = np.abs(best_oot_pred - full_oot_y)
    oot_df_all["ape"] = oot_df_all["abs_err"] / full_oot_y
    oot_df_all.to_parquet(REPORTS_DIR / "oot_predictions.parquet", index=False)

    clean_oot_df = oot_df_all[oot_df_all["clean"]]
    err_by_equip = (
        clean_oot_df.groupby("equipment")
        .agg(n=("abs_err", "size"), mae=("abs_err", "mean"), mape=("ape", "mean"), mean_rate=("y_true", "mean"))
        .round(4)
        .to_dict(orient="index")
    )
    clean_oot_df = clean_oot_df.assign(
        dist_band=pd.cut(clean_oot_df["distance"], [0, 250, 500, 1000, 1500, 2200, 4000]).astype(str)
    )
    err_by_dist = (
        clean_oot_df.groupby("dist_band")
        .agg(n=("abs_err", "size"), mae=("abs_err", "mean"), mape=("ape", "mean"), mean_rate=("y_true", "mean"))
        .round(4)
        .to_dict(orient="index")
    )

    print(f"[5/7] Running Pillar 2: {city_holdout_repeats}x 8-City Spatial Holdout CV...")
    city_folds = make_city_holdout_folds(train_clean, n_repeats=city_holdout_repeats, seed=seed)
    city_metrics_by_model: dict[str, list[dict[str, float]]] = {
        m: [] for m in ["lgbm_with_city_ids", "lgbm_coord_native", "catboost", "xgboost", "tabm", "ensemble"]
    }
    import lightgbm as lgb

    for cf in city_folds:
        tr_df = train_clean.iloc[cf.train_idx].reset_index(drop=True)
        te_df = train_clean.iloc[cf.test_idx].reset_index(drop=True)
        y_te = te_df["posted_rate"].values.astype(float)
        te_c = eval_inlier_mask[cf.test_idx]
        tr_in = detect_rate_outliers_huber(tr_df)
        tr_in_df = tr_df.loc[tr_in].reset_index(drop=True)

        th = DisentangledTemporalHead(random_state=seed).fit(tr_df, inlier_mask=tr_in)
        y_sp_tr = np.log(tr_in_df["posted_rate"].values.astype(float)) - th.predict(tr_in_df)
        t_te = th.predict(te_df)

        # Bad baseline: memorizing city IDs!
        X_id_tr = build_base_spatial_features(tr_in_df)
        X_id_tr["pickup_cat"] = tr_in_df["pickup"].astype("category")
        X_id_tr["delivery_cat"] = tr_in_df["delivery"].astype("category")
        X_id_te = build_base_spatial_features(te_df)
        X_id_te["pickup_cat"] = pd.Categorical(te_df["pickup"], categories=X_id_tr["pickup_cat"].cat.categories)
        X_id_te["delivery_cat"] = pd.Categorical(te_df["delivery"], categories=X_id_tr["delivery_cat"].cat.categories)
        m_id = lgb.LGBMRegressor(objective="huber", alpha=0.06, n_estimators=600, learning_rate=0.03, num_leaves=63, random_state=seed, verbose=-1, n_jobs=-1)
        m_id.fit(X_id_tr, y_sp_tr)
        city_metrics_by_model["lgbm_with_city_ids"].append(
            compute_metrics(y_te, np.exp(m_id.predict(X_id_te) + t_te), te_c)
        )

        # Coordinate-native spatial bundle (fast without re-running TabICL on city holdout)
        cbundle = fit_spatial_backbone_bundle(tr_in_df, y_sp_tr, run_tabicl=False, seed=seed)
        cpreds = cbundle.predict_all(te_df)
        city_metrics_by_model["lgbm_coord_native"].append(compute_metrics(y_te, np.exp(cpreds["lgbm"] + t_te), te_c))
        city_metrics_by_model["catboost"].append(compute_metrics(y_te, np.exp(cpreds["catboost"] + t_te), te_c))
        city_metrics_by_model["xgboost"].append(compute_metrics(y_te, np.exp(cpreds["xgboost"] + t_te), te_c))
        city_metrics_by_model["tabm"].append(compute_metrics(y_te, np.exp(cpreds["tabm"] + t_te), te_c))
        ens_c = 0.30 * cpreds["lgbm"] + 0.25 * cpreds["catboost"] + 0.25 * cpreds["xgboost"] + 0.20 * cpreds["tabm"]
        city_metrics_by_model["ensemble"].append(compute_metrics(y_te, np.exp(ens_c + t_te), te_c))

    city_summary = {k: _summarize_folds(v) for k, v in city_metrics_by_model.items()}
    print(
        f"    8-City Unseen Holdout MAE: CityIDs=${city_summary['lgbm_with_city_ids']['clean_mae']:.2f} "
        f"-> Coord-Native LGBM=${city_summary['lgbm_coord_native']['clean_mae']:.2f} "
        f"| TabM=${city_summary['tabm']['clean_mae']:.2f} "
        f"| Ensemble=${city_summary['ensemble']['clean_mae']:.2f}"
    )

    ext_results = None
    if run_external:
        print("[6/7] Running Stage 4: External Cross-Dataset Benchmark (HF CtrlAltDEviL/freight_forwarding)...")
        ext_results = run_external_freight_benchmark(seed=seed)
        print(
            f"    External HF OOT MAE: Stock LGBM=${ext_results['stages']['stage0_stock_lgbm']['mae']} | "
            f"ZeroShot TabICLv2=${ext_results['stages']['stage0_zeroshot_tabiclv2']['mae']} | "
            f"SFT TabICLv2=${ext_results['stages']['stage2_sft_tabiclv2_adapter']['mae']} | "
            f"GRPO RL=${ext_results['stages']['stage3_grpo_rl_router']['mae']}"
        )

    chronos_results = None
    if run_chronos:
        print("[6b/7] Running Zero-Shot Amazon Chronos-2 daily residual time-series benchmark...")
        from spotter_freight.chronos_eval import run_chronos2_temporal_benchmark

        chronos_results = run_chronos2_temporal_benchmark(train_clean, seed=seed)
        print(f"    Chronos-2 benchmark: {chronos_results}")

    print("[7/7] Refitting final production model on all Jan-Oct 2025 inliers & saving artifacts...")
    full_inliers = detect_rate_outliers_huber(train_clean)
    train_inliers_df = train_clean.loc[full_inliers].reset_index(drop=True)
    final_temporal = DisentangledTemporalHead(random_state=seed).fit(train_clean, inlier_mask=full_inliers)
    y_spatial_full = np.log(train_inliers_df["posted_rate"].values.astype(float)) - final_temporal.predict(
        train_inliers_df
    )
    final_bundle = fit_spatial_backbone_bundle(
        train_inliers_df, y_spatial_full, run_tabicl=run_tabicl, run_tabpfn=run_tabpfn, seed=seed
    )

    payload = {
        "artifacts": artifacts,
        "temporal_head": final_temporal,
        "spatial_bundle": final_bundle,
        "model_names": model_names,
        "static_weights": final_static_weights,
        "rl_router": final_rl_router,
        "use_rl_final": use_rl_final,
        "conformal": final_conformal,
    }
    # Keep GPU weights during in-process GPU prediction if caller wants; save CPU-portable pickle
    cpu_payload = dict(payload)
    with open(MODELS_DIR / "spotter_final.pkl", "wb") as f:
        pickle.dump(cpu_payload, f)

    # Rough noise-floor estimate from the clean OOT residual IQR (assumes Gaussian noise)
    oot_log_err = np.log(full_oot_y[full_oot_c]) - np.log(best_oot_pred[full_oot_c])
    iqr_sigma = float((np.quantile(oot_log_err, 0.75) - np.quantile(oot_log_err, 0.25)) / 1.349)
    noise_floor_mae_approx = float(np.sqrt(2.0 / np.pi) * iqr_sigma * np.mean(full_oot_y[full_oot_c]))

    summary = {
        "runtime_seconds": round(time.time() - t_start, 1),
        "n_train": int(len(train_raw)),
        "n_outliers_detected": n_outliers,
        "outlier_fraction": round(n_outliers / len(train_raw), 4),
        "noise_floor_estimate": {
            "clean_log_iqr_sigma": round(iqr_sigma, 5),
            "approx_noise_floor_mae_usd": round(noise_floor_mae_approx, 2),
        },
        "pillar3_adversarial_validation": adv_res,
        "pillar4_random_kfold_trap": {k: round(v, 4) for k, v in kfold_trap.items()},
        "temporal_head_final_coefs": final_temporal.summary_dict(),
        "temporal_head_by_fold": temporal_coefs_by_fold,
        "pillar1_rolling_origin_summary": {
            "stage0_naive_stock_lgbm_all_raw": _summarize_folds(stage0_naive_all_folds),
            "stage0_naive_stock_lgbm_raw_mi": _summarize_folds(stage0_naive_mi_folds),
            **(
                {"stage0_zeroshot_tabiclv2_raw": _summarize_folds(stage0_tabicl_raw_folds)}
                if run_tabicl
                else {}
            ),
            "stage1_scratch_lgbm": _summarize_folds(per_model_folds["lgbm"]),
            "stage1_scratch_catboost": _summarize_folds(per_model_folds["catboost"]),
            "stage1_scratch_xgboost": _summarize_folds(per_model_folds["xgboost"]),
            "stage1_scratch_tabm": _summarize_folds(per_model_folds["tabm"]),
            **(
                {
                    "stage2_zeroshot_tabiclv2_disentangled": _summarize_folds(per_model_folds["tabicl_zero"]),
                    "stage2_sft_tabiclv2_adapter": _summarize_folds(per_model_folds["tabicl_sft"]),
                }
                if run_tabicl
                else {}
            ),
            **(
                {
                    "stage2_zeroshot_tabpfnv2_disentangled": _summarize_folds(per_model_folds["tabpfn_zero"]),
                    "stage2_sft_tabpfnv2": _summarize_folds(per_model_folds["tabpfn_sft"]),
                }
                if run_tabpfn
                else {}
            ),
            "stage3_uniform_ensemble": _summarize_folds(uniform_folds),
            "stage3_static_optimal_ensemble": _summarize_folds(static_folds),
            "stage3_grpo_rl_router": _summarize_folds(rl_folds),
        },
        "pillar1_per_fold_clean_mae": {
            "folds": [f.name for f in rolling_folds],
            "stage0_naive_all_raw": [round(x["clean_mae"], 2) for x in stage0_naive_all_folds],
            "stage0_naive_raw_mi": [round(x["clean_mae"], 2) for x in stage0_naive_mi_folds],
            "stage1_lgbm": [round(x["clean_mae"], 2) for x in per_model_folds["lgbm"]],
            "stage1_catboost": [round(x["clean_mae"], 2) for x in per_model_folds["catboost"]],
            "stage1_xgboost": [round(x["clean_mae"], 2) for x in per_model_folds["xgboost"]],
            "stage1_tabm": [round(x["clean_mae"], 2) for x in per_model_folds["tabm"]],
            **(
                {
                    "stage2_tabicl_zero": [round(x["clean_mae"], 2) for x in per_model_folds["tabicl_zero"]],
                    "stage2_tabicl_sft": [round(x["clean_mae"], 2) for x in per_model_folds["tabicl_sft"]],
                }
                if run_tabicl
                else {}
            ),
            **(
                {
                    "stage2_tabpfn_zero": [round(x["clean_mae"], 2) for x in per_model_folds["tabpfn_zero"]],
                    "stage2_tabpfn_sft": [round(x["clean_mae"], 2) for x in per_model_folds["tabpfn_sft"]],
                }
                if run_tabpfn
                else {}
            ),
            "stage3_static": [round(x["clean_mae"], 2) for x in static_folds],
            "stage3_grpo_rl": [round(x["clean_mae"], 2) for x in rl_folds],
        },
        "stage3_selection": {
            "selected_final_aggregator": "grpo_rl_router" if use_rl_final else "static_optimal_ensemble",
            "rl_oot_composite_reward": round(rl_oot_reward, 3),
            "static_oot_composite_reward": round(stat_oot_reward, 3),
            "static_weights": {k: round(float(v), 4) for k, v in zip(model_names, final_static_weights)},
            "conformal_empirical_cov80": round(float(np.mean(conformal_cov80)), 4),
            "conformal_empirical_cov90": round(float(np.mean(conformal_cov90)), 4),
            "conformal_q90_by_equipment": {k: round(v, 4) for k, v in final_conformal.quantiles_90_.items()},
        },
        "stage3b_spotter_lens_mdp": mdp_sim,
        "pillar2_city_holdout_summary": city_summary,
        "error_analysis_oot": {
            "by_equipment": err_by_equip,
            "by_distance_band": err_by_dist,
        },
        "stage4_external_hf_benchmark": ext_results,
        "chronos2_temporal_benchmark": chronos_results,
    }

    with open(REPORTS_DIR / "benchmark_ladder.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Done in {summary['runtime_seconds']}s! Saved models/spotter_final.pkl and reports/benchmark_ladder.json")
    return summary


if __name__ == "__main__":
    run_training_pipeline()
