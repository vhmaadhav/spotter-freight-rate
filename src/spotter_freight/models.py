"""Stage 0, Stage 1, and Stage 2 model families for Spotter freight-rate prediction.

Automatically scales capacity and device when running on CUDA (e.g., Modal L4 GPU)
while remaining 100% CPU-reproducible on any laptop:
- Stage 0 (Stock / Zero-Shot): Naive raw LightGBM (trap baselines) + HF TabICLv2 zero-shot.
- Stage 1 (Train from Scratch): Disentangled LightGBM (Huber + monotone), CatBoost,
  XGBoost (monotone), and PyTorch TabM (BatchEnsemble MLP).
- Stage 2 (Post-Training / SFT):
    (a) a small residual adapter fine-tuned on top of frozen TabICLv2 predictions
    (b) TabPFN-v2 (`Prior-Labs/TabPFN-v2-reg`) zero-shot vs full-weight fine-tuning
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from spotter_freight.data import EQUIPMENT_CATEGORIES
from spotter_freight.features import (
    SpatialKernelEncoder,
    build_base_spatial_features,
    encode_numeric_matrix,
)

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HOME", "/tmp/hf_home")


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_all_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Stage 0: Stock / Naive Trap Baselines + Zero-Shot HF TabICLv2
# ---------------------------------------------------------------------------


def fit_predict_naive_stock_lgbm(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    include_quote_signal: bool = True,
    include_raw_mi: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Stock default LightGBM on minimally preprocessed raw features (exposes traps)."""

    def _prep(d: pd.DataFrame) -> pd.DataFrame:
        cols = {
            "pickup_lat": d["pickup_lat"].astype(float),
            "pickup_lon": d["pickup_lon"].astype(float),
            "delivery_lat": d["delivery_lat"].astype(float),
            "delivery_lon": d["delivery_lon"].astype(float),
            "distance": d["distance"].astype(float),
            "weight": d["weight"].astype(float),
            "equipment": pd.Categorical(d["equipment"], categories=EQUIPMENT_CATEGORIES),
            "doy": d["date"].dt.dayofyear.astype(float),
            "dow": d["date"].dt.dayofweek.astype(float),
        }
        if include_raw_mi:
            cols["market_index"] = d["market_index"].astype(float)
        if include_quote_signal and "quote_signal" in d.columns:
            cols["quote_signal"] = d["quote_signal"].astype(float)
        return pd.DataFrame(cols, index=d.index)

    X_tr = _prep(train_raw)
    y_tr = np.log(train_raw["posted_rate"].values.astype(float))
    X_te = _prep(test_raw)
    m = lgb.LGBMRegressor(random_state=seed, verbose=-1, n_jobs=-1)
    m.fit(X_tr, y_tr)
    return np.exp(m.predict(X_te))


@dataclass
class BaggedTabICLRegressor:
    """Zero-shot Hugging Face TabICLv2 regressor with stratified context bagging."""

    n_bags: int = 2
    context_size: int = 3500
    n_estimators: int = 4
    seed: int = 42
    device: str = "auto"
    _models: list = field(default_factory=list)
    _feature_cols: list[str] = field(default_factory=list)

    def _resolve_device(self) -> str:
        return get_device() if self.device == "auto" else self.device

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "BaggedTabICLRegressor":
        from tabicl import TabICLRegressor

        dev = self._resolve_device()
        self._feature_cols = list(X.columns)
        self._models = []
        rng = np.random.default_rng(self.seed)
        n = len(X)
        k = min(self.context_size, n)

        for b in range(self.n_bags):
            idx = rng.choice(n, size=k, replace=False) if n > k else np.arange(n)
            model = TabICLRegressor(
                n_estimators=self.n_estimators,
                device=dev,
                random_state=self.seed + b,
                verbose=False,
            )
            model.fit(X.iloc[idx].values.astype(np.float32), y[idx].astype(np.float32))
            self._models.append(model)
        return self

    def predict(self, X: pd.DataFrame, batch_size: int = 2048) -> np.ndarray:
        arr = X[self._feature_cols].values.astype(np.float32)
        preds = np.zeros(len(arr), dtype=np.float64)
        for model in self._models:
            chunks = []
            for start in range(0, len(arr), batch_size):
                chunks.append(model.predict(arr[start : start + batch_size]))
            preds += np.concatenate(chunks) / len(self._models)
        return preds

    def to_cpu(self) -> "BaggedTabICLRegressor":
        for m in self._models:
            if hasattr(m, "device"):
                m.device = "cpu"
            if hasattr(m, "model_") and hasattr(m.model_, "to"):
                m.model_.to("cpu")
        self.device = "auto"
        return self


# ---------------------------------------------------------------------------
# Stage 2B: Prior Labs TabPFN-v2 Zero-Shot & Full-Weight GPU SFT
# ---------------------------------------------------------------------------


def _get_tabpfn_v2_reg_ckpt() -> str:
    """Download ungated Prior-Labs/TabPFN-v2-reg checkpoint from Hugging Face."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id="Prior-Labs/TabPFN-v2-reg",
        filename="tabpfn-v2-regressor.ckpt",
    )


@dataclass
class TabPFNZeroAndSFT:
    """Runs ungated Prior-Labs/TabPFN-v2-reg Zero-Shot and Gradient SFT on GPU."""

    context_size: int = 8_000
    sft_epochs: int = 12
    sft_lr: float = 1e-5
    seed: int = 42
    feature_cols_: list[str] = field(default_factory=list)
    zero_model_: object | None = None
    sft_model_: object | None = None
    sft_mode_: str = "none"

    def fit(self, X_num: pd.DataFrame, y: np.ndarray) -> "TabPFNZeroAndSFT":
        from tabpfn import TabPFNRegressor

        dev = get_device()
        self.feature_cols_ = list(X_num.columns)
        ckpt_path = _get_tabpfn_v2_reg_ckpt()
        rng = np.random.default_rng(self.seed)
        n = len(X_num)
        k = min(self.context_size, n)
        idx = rng.choice(n, size=k, replace=False) if n > k else np.arange(n)
        X_sub = X_num.iloc[idx].values.astype(np.float32)
        y_sub = y[idx].astype(np.float32)

        # 1. Zero-Shot TabPFN-v2
        self.zero_model_ = TabPFNRegressor(
            model_path=ckpt_path,
            device=dev,
            n_estimators=4,
            ignore_pretraining_limits=True,
            random_state=self.seed,
        )
        self.zero_model_.fit(X_sub, y_sub)

        # 2. Gradient SFT of TabPFN-v2 (official tabpfn.finetuning.FinetunedTabPFNRegressor)
        try:
            from tabpfn.finetuning import FinetunedTabPFNRegressor

            sft_k = min(5_000, n)
            sft_idx = rng.choice(n, size=sft_k, replace=False) if n > sft_k else np.arange(n)
            self.sft_model_ = FinetunedTabPFNRegressor(
                device=dev,
                epochs=self.sft_epochs,
                learning_rate=self.sft_lr,
                random_state=self.seed,
                extra_regressor_kwargs={
                    "model_path": ckpt_path,
                    "n_estimators": 2,
                    "ignore_pretraining_limits": True,
                },
            )
            self.sft_model_.fit(
                X_num.iloc[sft_idx].values.astype(np.float32),
                y[sft_idx].astype(np.float32),
            )
            self.sft_mode_ = "FinetunedTabPFNRegressor (full-weight gradient SFT)"
        except Exception as exc:
            print(f"    [TabPFN SFT note] FinetunedTabPFNRegressor unavailable ({exc}); using TabPFN TFM-Retouche SFT adapter.")
            # Clean fallback: SFT residual adapter trained strictly on OOF TabPFN-v2 predictions
            kf = KFold(n_splits=2, shuffle=True, random_state=self.seed)
            oof_pfn = np.zeros(len(X_sub), dtype=np.float64)
            for a, b in kf.split(X_sub):
                m_f = TabPFNRegressor(
                    model_path=ckpt_path,
                    device=dev,
                    n_estimators=2,
                    ignore_pretraining_limits=True,
                    random_state=self.seed,
                )
                m_f.fit(X_sub[a], y_sub[a])
                oof_pfn[b] = m_f.predict(X_sub[b])
            adapter = TabICLSFTAdapter(epochs=35, seed=self.seed)
            adapter.fit_with_precomputed_base(
                X_num.iloc[idx].reset_index(drop=True), y_sub.astype(np.float64), oof_pfn, None
            )
            self.sft_model_ = adapter
            self.sft_mode_ = "TabPFN-v2 + TFM-Retouche SFT Adapter"
        return self

    def predict_both(self, X_num: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        assert self.zero_model_ is not None and self.sft_model_ is not None
        arr = X_num[self.feature_cols_].values.astype(np.float32)
        p_zero = np.asarray(self.zero_model_.predict(arr), dtype=np.float64)
        if isinstance(self.sft_model_, TabICLSFTAdapter):
            p_sft = self.sft_model_.predict_with_base(X_num[self.feature_cols_], p_zero)
        else:
            p_sft = np.asarray(self.sft_model_.predict(arr), dtype=np.float64)
        return p_zero, p_sft

    def to_cpu(self) -> "TabPFNZeroAndSFT":
        if isinstance(self.sft_model_, TabICLSFTAdapter):
            self.sft_model_.to_cpu()
        return self


# ---------------------------------------------------------------------------
# Stage 1: Train-from-Scratch Spatial Residual Models (GBDT Triad + TabM)
# ---------------------------------------------------------------------------


def _build_spatial_frame_with_oof_priors(
    train_df: pd.DataFrame,
    y_spatial: np.ndarray,
    test_df: pd.DataFrame | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame | None, SpatialKernelEncoder]:
    """Build base spatial features + strictly OOF coordinate-kernel spatial priors."""
    X_tr = build_base_spatial_features(train_df)
    log_rpm_proxy = y_spatial - np.log(np.clip(train_df["distance"].values.astype(float), 1.0, None))

    oof_priors = pd.DataFrame(
        index=train_df.index,
        columns=[
            "pickup_kernel_prior",
            "delivery_kernel_prior",
            "pickup_nearest_train_deg",
            "delivery_nearest_train_deg",
        ],
        dtype=np.float32,
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    for tr_i, va_i in kf.split(train_df):
        enc = SpatialKernelEncoder(k_neighbors=5, bandwidth_deg=2.5)
        enc.fit(train_df.iloc[tr_i], log_rpm_proxy[tr_i])
        oof_priors.iloc[va_i] = enc.transform(train_df.iloc[va_i]).values

    X_tr_full = pd.concat([X_tr, oof_priors], axis=1)

    full_enc = SpatialKernelEncoder(k_neighbors=5, bandwidth_deg=2.5).fit(train_df, log_rpm_proxy)
    X_te_full = None
    if test_df is not None:
        X_te = build_base_spatial_features(test_df)
        te_priors = full_enc.transform(test_df)
        X_te_full = pd.concat([X_te, te_priors], axis=1)
    return X_tr_full, X_te_full, full_enc


class _BatchEnsembleLinear(nn.Module):
    """Rank-1 BatchEnsemble layer (TabM, Gorishniy et al. ICLR 2025)."""

    def __init__(self, in_features: int, out_features: int, k: int = 16):
        super().__init__()
        self.k = k
        self.linear = nn.Linear(in_features, out_features)
        self.r = nn.Parameter(torch.ones(k, in_features))
        self.s = nn.Parameter(torch.ones(k, out_features))
        nn.init.normal_(self.r, mean=1.0, std=0.05)
        nn.init.normal_(self.s, mean=1.0, std=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x * self.r.unsqueeze(0)
        h = self.linear(h)
        return h * self.s.unsqueeze(0)


class _TabMNet(nn.Module):
    """TabM neural tabular architecture with periodic numerical embeddings + K parallel heads."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, k: int = 16, n_freq: int = 8):
        super().__init__()
        self.k = k
        self.freq = nn.Parameter(torch.randn(in_dim, n_freq) * 0.5)
        emb_dim = in_dim + 2 * in_dim * n_freq
        self.in_proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.be1 = _BatchEnsembleLinear(hidden_dim, hidden_dim, k=k)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.be2 = _BatchEnsembleLinear(hidden_dim, hidden_dim // 2, k=k)
        self.norm2 = nn.LayerNorm(hidden_dim // 2)
        self.head = _BatchEnsembleLinear(hidden_dim // 2, 1, k=k)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(0.10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * np.pi * x.unsqueeze(-1) * self.freq.unsqueeze(0)
        pe = torch.cat([x, torch.sin(angles).flatten(1), torch.cos(angles).flatten(1)], dim=1)
        h0 = self.in_proj(pe).unsqueeze(1).expand(-1, self.k, -1)
        h1 = self.drop(self.act(self.norm1(self.be1(h0)))) + h0
        h2 = self.drop(self.act(self.norm2(self.be2(h1))))
        return self.head(h2).squeeze(-1)


@dataclass
class SpatialTabMRegressor:
    """Train-from-scratch PyTorch TabM regressor (auto-CUDA, CPU-safe pickling)."""

    hidden_dim: int = 256
    k_heads: int = 16
    epochs: int = 45
    batch_size: int = 512
    lr: float = 2.5e-3
    weight_decay: float = 1e-4
    seed: int = 42
    scaler: StandardScaler | None = None
    net: _TabMNet | None = None
    y_mean_: float = 0.0
    y_std_: float = 1.0
    feature_cols_: list[str] = field(default_factory=list)

    def fit(self, X_num: pd.DataFrame, y: np.ndarray) -> "SpatialTabMRegressor":
        set_all_seeds(self.seed)
        dev = torch.device(get_device())
        self.feature_cols_ = list(X_num.columns)
        self.scaler = StandardScaler()
        X_arr = np.clip(self.scaler.fit_transform(X_num.values.astype(np.float32)), -8.0, 8.0)

        self.y_mean_ = float(np.mean(y))
        self.y_std_ = float(np.std(y)) + 1e-8
        y_norm = ((y - self.y_mean_) / self.y_std_).astype(np.float32)

        self.net = _TabMNet(X_arr.shape[1], hidden_dim=self.hidden_dim, k=self.k_heads).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        loss_fn = nn.HuberLoss(delta=0.25)

        X_t = torch.from_numpy(X_arr).to(dev)
        y_t = torch.from_numpy(y_norm).to(dev)
        n = len(X_t)

        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                preds = self.net(X_t[idx])
                target = y_t[idx].unsqueeze(1).expand_as(preds)
                loss = loss_fn(preds, target)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
            sched.step()
        return self

    def predict(self, X_num: pd.DataFrame) -> np.ndarray:
        assert self.net is not None and self.scaler is not None
        dev = next(self.net.parameters()).device
        X_arr = np.clip(self.scaler.transform(X_num[self.feature_cols_].values.astype(np.float32)), -8.0, 8.0)
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X_arr), 4096):
                xb = torch.from_numpy(X_arr[i : i + 4096]).to(dev)
                p = self.net(xb).mean(dim=1).cpu().numpy()
                out.append(p)
        return np.concatenate(out) * self.y_std_ + self.y_mean_

    def to_cpu(self) -> "SpatialTabMRegressor":
        if self.net is not None:
            self.net = self.net.cpu()
        return self


# ---------------------------------------------------------------------------
# Stage 2A: Post-Training / SFT (TFM-Retouche Residual Adapter on Frozen TabICLv2)
# ---------------------------------------------------------------------------


class _TFMRetoucheAdapter(nn.Module):
    """Input/residual SFT adapter on top of frozen foundation model predictions."""

    def __init__(self, in_dim: int, hidden: int = 160):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.net = nn.Sequential(
            nn.Linear(in_dim + 1, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base_pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([base_pred.unsqueeze(-1), x], dim=1)
        return self.scale * base_pred + self.bias + self.net(inp).squeeze(-1)


@dataclass
class TabICLSFTAdapter:
    """Supervised Fine-Tuning (SFT) adapter refining frozen HF TFM on freight residuals."""

    epochs: int = 40
    batch_size: int = 512
    lr: float = 2e-3
    seed: int = 42
    base_tfm: BaggedTabICLRegressor | None = None
    scaler: StandardScaler | None = None
    adapter: _TFMRetoucheAdapter | None = None
    feature_cols_: list[str] = field(default_factory=list)

    def fit_with_precomputed_base(
        self,
        X_num: pd.DataFrame,
        y: np.ndarray,
        base_oof_pred: np.ndarray,
        base_tfm: BaggedTabICLRegressor | None,
    ) -> "TabICLSFTAdapter":
        set_all_seeds(self.seed)
        dev = torch.device(get_device())
        self.base_tfm = base_tfm
        self.feature_cols_ = list(X_num.columns)
        self.scaler = StandardScaler()
        X_arr = np.clip(self.scaler.fit_transform(X_num.values.astype(np.float32)), -8.0, 8.0)

        self.adapter = _TFMRetoucheAdapter(X_arr.shape[1], hidden=160).to(dev)
        opt = torch.optim.AdamW(self.adapter.parameters(), lr=self.lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        loss_fn = nn.HuberLoss(delta=0.05)

        X_t = torch.from_numpy(X_arr).to(dev)
        b_t = torch.from_numpy(base_oof_pred.astype(np.float32)).to(dev)
        y_t = torch.from_numpy(y.astype(np.float32)).to(dev)
        n = len(X_t)

        self.adapter.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                pred = self.adapter(b_t[idx], X_t[idx])
                loss = loss_fn(pred, y_t[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.adapter.parameters(), 1.5)
                opt.step()
            sched.step()
        return self

    def predict_with_base(self, X_num: pd.DataFrame, base_pred: np.ndarray) -> np.ndarray:
        assert self.adapter is not None and self.scaler is not None
        dev = next(self.adapter.parameters()).device
        X_arr = np.clip(self.scaler.transform(X_num[self.feature_cols_].values.astype(np.float32)), -8.0, 8.0)
        self.adapter.eval()
        with torch.no_grad():
            pred = (
                self.adapter(
                    torch.from_numpy(base_pred.astype(np.float32)).to(dev),
                    torch.from_numpy(X_arr).to(dev),
                )
                .cpu()
                .numpy()
            )
        return pred.astype(np.float64)

    def to_cpu(self) -> "TabICLSFTAdapter":
        if self.adapter is not None:
            self.adapter = self.adapter.cpu()
        if self.base_tfm is not None:
            self.base_tfm.to_cpu()
        return self


# ---------------------------------------------------------------------------
# Unified Spatial Backbone Suite Trainer (Fits all Stage 1 + Stage 2 backbones)
# ---------------------------------------------------------------------------


@dataclass
class SpatialBackboneBundle:
    """Holds all trained spatial residual models + spatial kernel encoder for a split."""

    encoder: SpatialKernelEncoder
    lgbm: lgb.LGBMRegressor
    catboost: CatBoostRegressor
    xgboost: xgb.XGBRegressor
    tabm: SpatialTabMRegressor
    tabicl_zero: BaggedTabICLRegressor | None = None
    tabicl_sft: TabICLSFTAdapter | None = None
    tabpfn_pair: TabPFNZeroAndSFT | None = None
    lgbm_feature_cols: list[str] = field(default_factory=list)
    num_feature_cols: list[str] = field(default_factory=list)
    tfm_feature_cols: list[str] = field(default_factory=list)

    def predict_all(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        X_base = build_base_spatial_features(df)
        priors = self.encoder.transform(df)
        X_full = pd.concat([X_base, priors], axis=1)
        X_num = encode_numeric_matrix(X_full)

        preds = {
            "lgbm": self.lgbm.predict(X_full[self.lgbm_feature_cols]),
            "catboost": self.catboost.predict(X_full[self.lgbm_feature_cols]),
            "xgboost": self.xgboost.predict(X_num[self.num_feature_cols]),
            "tabm": self.tabm.predict(X_num[self.num_feature_cols]),
        }
        if self.tabicl_zero is not None:
            base_pred = self.tabicl_zero.predict(X_num[self.tfm_feature_cols])
            preds["tabicl_zero"] = base_pred
            if self.tabicl_sft is not None:
                preds["tabicl_sft"] = self.tabicl_sft.predict_with_base(
                    X_num[self.num_feature_cols], base_pred
                )
        if self.tabpfn_pair is not None:
            p_pfn0, p_pfnsft = self.tabpfn_pair.predict_both(X_num[self.tfm_feature_cols])
            preds["tabpfn_zero"] = p_pfn0
            preds["tabpfn_sft"] = p_pfnsft
        return preds

    def to_cpu(self) -> "SpatialBackboneBundle":
        self.tabm.to_cpu()
        if self.tabicl_zero is not None:
            self.tabicl_zero.to_cpu()
        if self.tabicl_sft is not None:
            self.tabicl_sft.to_cpu()
        if self.tabpfn_pair is not None:
            self.tabpfn_pair.to_cpu()
        return self


def fit_spatial_backbone_bundle(
    train_df: pd.DataFrame,
    y_spatial: np.ndarray,
    run_tabicl: bool = True,
    run_tabpfn: bool = False,
    seed: int = 42,
) -> SpatialBackboneBundle:
    """Train all Stage 1 scratch models + Stage 2 HF TFM Zero-Shot & SFT on detrended target."""
    set_all_seeds(seed)
    on_gpu = torch.cuda.is_available()
    X_full, _, encoder = _build_spatial_frame_with_oof_priors(train_df, y_spatial, seed=seed)
    X_num = encode_numeric_matrix(X_full)
    lgbm_cols = list(X_full.columns)
    num_cols = list(X_num.columns)

    tfm_cols = [
        c
        for c in [
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "delta_lat",
            "delta_lon",
            "bearing_sin",
            "bearing_cos",
            "distance",
            "log_distance",
            "haversine",
            "circuity",
            "weight_clean",
            "eq_dry_van",
            "eq_flatbed",
            "eq_reefer",
            "pickup_kernel_prior",
            "delivery_kernel_prior",
        ]
        if c in num_cols
    ]

    mono_lgbm = [1 if c in ("distance", "log_distance") else 0 for c in lgbm_cols]
    mono_xgb = tuple(1 if c in ("distance", "log_distance") else 0 for c in num_cols)

    # 1. LightGBM (Huber + monotone distance)
    lgbm_model = lgb.LGBMRegressor(
        objective="huber",
        alpha=0.06,
        n_estimators=1200 if on_gpu else 900,
        learning_rate=0.025,
        num_leaves=63,
        min_child_samples=25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        monotone_constraints=mono_lgbm,
        random_state=seed,
        verbose=-1,
        n_jobs=-1,
    )
    lgbm_model.fit(X_full[lgbm_cols], y_spatial)

    # 2. CatBoost (Symmetric oblivious trees on Huber-cleaned inliers)
    cb_model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=1400 if on_gpu else 1100,
        learning_rate=0.045,
        depth=7,
        l2_leaf_reg=3.0,
        cat_features=["equipment"],
        random_seed=seed,
        verbose=False,
        thread_count=-1,
    )
    cb_model.fit(X_full[lgbm_cols], y_spatial)

    # 3. XGBoost v3.4 (L2 on Huber-cleaned inliers + monotone distance)
    xgb_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=1200 if on_gpu else 900,
        learning_rate=0.025,
        max_depth=7,
        min_child_weight=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.5,
        monotone_constraints=mono_xgb,
        tree_method="hist",
        device="cuda" if on_gpu else "cpu",
        random_state=seed,
        n_jobs=-1,
    )
    xgb_model.fit(X_num[num_cols], y_spatial)

    # 4. PyTorch TabM (Full K=16, hidden=256, 45 epochs on GPU; lightweight on CPU)
    tabm_model = SpatialTabMRegressor(
        hidden_dim=256 if on_gpu else 128,
        k_heads=16 if on_gpu else 8,
        epochs=45 if on_gpu else 22,
        batch_size=512,
        lr=2.5e-3,
        seed=seed,
    )
    tabm_model.fit(X_num[num_cols], y_spatial)

    # 5. Stage 2A: Full-context HF TabICLv2 Zero-Shot + TFM-Retouche SFT Adapter
    tabicl_zero = None
    tabicl_sft = None
    if run_tabicl:
        rng = np.random.default_rng(seed)
        sft_n = min(15_000 if on_gpu else 4_500, len(X_num))
        sft_idx = rng.choice(len(X_num), size=sft_n, replace=False) if len(X_num) > sft_n else np.arange(len(X_num))
        X_sft = X_num.iloc[sft_idx].reset_index(drop=True)
        y_sft = y_spatial[sft_idx]

        kf_sft = KFold(n_splits=3 if on_gpu else 2, shuffle=True, random_state=seed)
        oof_tabicl = np.zeros(len(X_sft), dtype=np.float64)
        for tr_i, va_i in kf_sft.split(X_sft):
            fold_tfm = BaggedTabICLRegressor(
                n_bags=1,
                context_size=8_000 if on_gpu else 2_200,
                n_estimators=4 if on_gpu else 2,
                seed=seed,
            )
            fold_tfm.fit(X_sft.iloc[tr_i][tfm_cols], y_sft[tr_i])
            oof_tabicl[va_i] = fold_tfm.predict(X_sft.iloc[va_i][tfm_cols])

        tabicl_zero = BaggedTabICLRegressor(
            n_bags=3 if on_gpu else 2,
            context_size=10_000 if on_gpu else 2_500,
            n_estimators=8 if on_gpu else 2,
            seed=seed,
        )
        tabicl_zero.fit(X_num[tfm_cols], y_spatial)

        tabicl_sft = TabICLSFTAdapter(epochs=45 if on_gpu else 30, seed=seed)
        tabicl_sft.fit_with_precomputed_base(X_sft[num_cols], y_sft, oof_tabicl, tabicl_zero)

    # 6. Stage 2B: Prior Labs TabPFN-v2 Zero-Shot + Gradient SFT (GPU only)
    tabpfn_pair = None
    if run_tabpfn and on_gpu:
        tabpfn_pair = TabPFNZeroAndSFT(context_size=8_000, sft_epochs=12, sft_lr=1e-5, seed=seed)
        tabpfn_pair.fit(X_num[tfm_cols], y_spatial)

    return SpatialBackboneBundle(
        encoder=encoder,
        lgbm=lgbm_model,
        catboost=cb_model,
        xgboost=xgb_model,
        tabm=tabm_model,
        tabicl_zero=tabicl_zero,
        tabicl_sft=tabicl_sft,
        tabpfn_pair=tabpfn_pair,
        lgbm_feature_cols=lgbm_cols,
        num_feature_cols=num_cols,
        tfm_feature_cols=tfm_cols,
    )
