"""Dedicated Modal L4 GPU run for TRUE full-weight Gradient SFT of TabPFN-v2.

Runs `from tabpfn.finetuning import FinetunedTabPFNRegressor` across the exact same
4 expanding rolling-origin folds (M07-M10) on Spotter's disentangled spatial residuals,
so we get true transformer weight fine-tuning numbers without re-running the entire suite.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]

app = modal.App("spotter-tabpfn-full-sft")
vol = modal.Volume.from_name("spotter-freight-outputs", create_if_missing=True)

# Same image spec as modal_gpu_run.py (reuses the cached image layer)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy>=1.26,<3",
        "pandas>=2.0,<3",
        "pyarrow>=15",
        "scikit-learn==1.6.1",
        "scipy>=1.13",
        "matplotlib>=3.8,<4",
        "seaborn>=0.13",
        "lightgbm>=4.5",
        "catboost>=1.2",
        "xgboost>=3.0",
        "torch",
        "tabicl>=2.2",
        "tabpfn>=2.0",
        "tabpfn-extensions",
        "chronos-forecasting>=2.0",
        "mapie>=1.6",
        "reportlab>=4.0",
        "huggingface-hub>=0.26",
    )
    .add_local_dir(str(ROOT / "src"), remote_path="/workspace/src")
    .add_local_dir(str(ROOT / "data"), remote_path="/workspace/data")
)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={"/outputs": vol},
)
def run_true_tabpfn_sft(seed: int = 42) -> dict:
    import inspect
    import os
    import sys
    import time

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from tabpfn import TabPFNRegressor
    from tabpfn.finetuning import FinetunedTabPFNRegressor

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HOME"] = "/tmp/hf_home"
    sys.path.insert(0, "/workspace/src")
    os.chdir("/workspace")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    sig = inspect.signature(FinetunedTabPFNRegressor.__init__)
    print(f"FinetunedTabPFNRegressor.__init__ signature: {sig}")

    ckpt_path = hf_hub_download(
        repo_id="Prior-Labs/TabPFN-v2-reg",
        filename="tabpfn-v2-regressor.ckpt",
    )

    from spotter_freight.cv import compute_metrics, make_rolling_origin_folds
    from spotter_freight.data import (
        clean_dataframe,
        detect_rate_outliers_huber,
        fit_cleaning_artifacts,
        load_raw_datasets,
    )
    from spotter_freight.features import build_base_spatial_features, encode_numeric_matrix
    from spotter_freight.temporal import DisentangledTemporalHead

    train_raw, val_raw, _, _ = load_raw_datasets()
    artifacts = fit_cleaning_artifacts(train_raw, extra_covariate_frames=[val_raw])
    train_clean = clean_dataframe(train_raw, artifacts, keep_quarantined=False)
    eval_inlier_mask = detect_rate_outliers_huber(train_clean)
    folds = make_rolling_origin_folds(train_clean)

    tfm_cols = [
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
        "delta_lat", "delta_lon", "bearing_sin", "bearing_cos",
        "distance", "log_distance", "haversine", "circuity",
        "weight_clean", "eq_dry_van", "eq_flatbed", "eq_reefer",
    ]

    # Build kwargs dynamically from verified signature (smoke-safe!)
    valid_params = set(sig.parameters.keys())
    sft_kwargs: dict = {}
    for k, v in [
        ("device", "cuda"),
        ("epochs", 12),
        ("learning_rate", 1e-5),
        ("random_state", seed),
        ("time_limit", 120),
        ("extra_regressor_kwargs", {"model_path": ckpt_path, "n_estimators": 2, "ignore_pretraining_limits": True}),
    ]:
        if k in valid_params:
            sft_kwargs[k] = v
    print(f"Using verified FinetunedTabPFNRegressor kwargs: {list(sft_kwargs.keys())}")

    zero_folds, sft_folds = [], []
    for fold in folds:
        t0 = time.time()
        tr_df = train_clean.iloc[fold.train_idx].reset_index(drop=True)
        te_df = train_clean.iloc[fold.test_idx].reset_index(drop=True)
        y_te = te_df["posted_rate"].values.astype(float)
        te_clean_mask = eval_inlier_mask[fold.test_idx]

        tr_in = detect_rate_outliers_huber(tr_df)
        tr_in_df = tr_df.loc[tr_in].reset_index(drop=True)
        t_head = DisentangledTemporalHead(random_state=seed).fit(tr_df, inlier_mask=tr_in)
        y_sp_tr = np.log(tr_in_df["posted_rate"].values.astype(float)) - t_head.predict(tr_in_df)
        t_te = t_head.predict(te_df)

        X_tr_num = encode_numeric_matrix(build_base_spatial_features(tr_in_df))[tfm_cols]
        X_te_num = encode_numeric_matrix(build_base_spatial_features(te_df))[tfm_cols]

        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(len(X_tr_num), size=min(8_000, len(X_tr_num)), replace=False)
        X_sub = X_tr_num.iloc[sub_idx].values.astype(np.float32)
        y_sub = y_sp_tr[sub_idx].astype(np.float32)
        X_te_arr = X_te_num.values.astype(np.float32)

        m_zero = TabPFNRegressor(
            model_path=ckpt_path, device="cuda", n_estimators=4, ignore_pretraining_limits=True, random_state=seed
        )
        m_zero.fit(X_sub, y_sub)
        p_zero = np.exp(np.asarray(m_zero.predict(X_te_arr), dtype=np.float64) + t_te)
        zero_folds.append(compute_metrics(y_te, p_zero, te_clean_mask))

        sft_idx = rng.choice(len(X_tr_num), size=min(4_000, len(X_tr_num)), replace=False)
        m_sft = FinetunedTabPFNRegressor(**sft_kwargs)
        m_sft.fit(X_tr_num.iloc[sft_idx].values.astype(np.float32), y_sp_tr[sft_idx].astype(np.float32))
        p_sft = np.exp(np.asarray(m_sft.predict(X_te_arr), dtype=np.float64) + t_te)
        sft_folds.append(compute_metrics(y_te, p_sft, te_clean_mask))

        print(
            f"  Fold {fold.name} ({time.time() - t0:.1f}s) | "
            f"TabPFN-v2 Zero-Shot=${zero_folds[-1]['clean_mae']:.2f} -> "
            f"TRUE Full-Weight SFT=${sft_folds[-1]['clean_mae']:.2f}"
        )

    def _avg(lst):
        return {k: round(float(np.mean([x[k] for x in lst])), 4) for k in lst[0]}

    out = {
        "method": "tabpfn.finetuning.FinetunedTabPFNRegressor (full-weight transformer gradient SFT)",
        "tabpfn_zeroshot_summary": _avg(zero_folds),
        "tabpfn_full_weight_sft_summary": _avg(sft_folds),
        "per_fold_zeroshot_mae": [round(x["clean_mae"], 2) for x in zero_folds],
        "per_fold_full_sft_mae": [round(x["clean_mae"], 2) for x in sft_folds],
    }
    Path("/outputs/latest/reports").mkdir(parents=True, exist_ok=True)
    with open("/outputs/latest/reports/tabpfn_full_sft.json", "w") as f:
        json.dump(out, f, indent=2)
    vol.commit()
    return out


@app.local_entrypoint()
def main():
    res = run_true_tabpfn_sft.remote()
    print(json.dumps(res, indent=2))
