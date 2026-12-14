"""Unit tests for the Spotter AI freight-rate pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spotter_freight.data import (
    QUARANTINED_LEAKAGE_COLS,
    clean_dataframe,
    detect_rate_outliers_huber,
    enrich_december_inputs,
    fit_cleaning_artifacts,
    haversine_miles,
    load_raw_datasets,
)
from spotter_freight.features import build_base_spatial_features, build_temporal_design_matrix
from spotter_freight.rl_conformal import MondrianConformalCalibrator
from spotter_freight.temporal import DisentangledTemporalHead

ROOT = Path(__file__).resolve().parents[1]


def test_haversine_symmetry_and_zero():
    d0 = haversine_miles(np.array([38.0]), np.array([-84.5]), np.array([38.0]), np.array([-84.5]))
    assert np.isclose(d0[0], 0.0, atol=1e-6)
    d1 = haversine_miles(np.array([38.0]), np.array([-84.5]), np.array([41.0]), np.array([-85.1]))
    d2 = haversine_miles(np.array([41.0]), np.array([-85.1]), np.array([38.0]), np.array([-84.5]))
    assert np.isclose(d1[0], d2[0], rtol=1e-6)
    assert d1[0] > 150.0


def test_cleaning_quarantines_quote_signal_and_fixes_weights():
    train_raw, val_raw, _, dec_raw = load_raw_datasets()
    artifacts = fit_cleaning_artifacts(train_raw, extra_covariate_frames=[val_raw])
    tr_clean = clean_dataframe(train_raw, artifacts)
    va_clean = clean_dataframe(val_raw, artifacts)

    for col in QUARANTINED_LEAKAGE_COLS:
        assert col not in tr_clean.columns
        assert col not in va_clean.columns

    assert (tr_clean["weight_clean"] > 0).all()
    assert (va_clean["weight_clean"] > 0).all()
    assert tr_clean["weight_clean"].isna().sum() == 0
    assert va_clean["mi_clean"].isna().sum() == 0
    assert tr_clean["is_weight_neg"].sum() == (train_raw["weight"] < 0).sum()
    assert va_clean["has_unseen_city"].mean() > 0.10

    dec_enriched = enrich_december_inputs(dec_raw, artifacts)
    assert len(dec_enriched) == 31
    assert dec_enriched[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index"]].isna().sum().sum() == 0


def test_features_and_temporal_design_matrix_have_no_nans():
    train_raw, val_raw, _, _ = load_raw_datasets()
    artifacts = fit_cleaning_artifacts(train_raw, extra_covariate_frames=[val_raw])
    sample = clean_dataframe(train_raw.head(200), artifacts)
    X_s = build_base_spatial_features(sample)
    T = build_temporal_design_matrix(sample)
    assert X_s.isna().sum().sum() == 0
    assert T.isna().sum().sum() == 0
    assert "equipment" in X_s.columns


def test_huber_outlier_detector_catches_injected_corruptions():
    train_raw, val_raw, _, _ = load_raw_datasets()
    artifacts = fit_cleaning_artifacts(train_raw, extra_covariate_frames=[val_raw])
    sub = clean_dataframe(train_raw.head(2000), artifacts).copy()
    sub.loc[sub.index[:10], "posted_rate"] *= 5.0
    inliers = detect_rate_outliers_huber(sub)
    assert inliers[:10].sum() == 0
    assert inliers.mean() > 0.94


def test_conformal_calibrator_achieves_target_coverage():
    rng = np.random.default_rng(0)
    n = 2000
    eq = pd.Series(rng.choice(["Dry Van", "Flatbed", "Reefer"], size=n))
    y_pred = rng.uniform(500, 3000, size=n)
    noise = np.exp(rng.normal(0.0, 0.03, size=n))
    y_true = y_pred * noise
    cal = MondrianConformalCalibrator().fit(y_true[:1000], y_pred[:1000], eq.iloc[:1000])
    lo90, hi90 = cal.predict_intervals(y_pred[1000:], eq.iloc[1000:], level=90)
    cov = np.mean((y_true[1000:] >= lo90) & (y_true[1000:] <= hi90))
    assert 0.87 <= cov <= 0.94


@pytest.mark.skipif(not (ROOT / "validation_predictions.csv").is_file(), reason="Run predict.py first")
def test_final_submission_artifacts_match_contract():
    preds = pd.read_csv(ROOT / "validation_predictions.csv")
    assert list(preds.columns) == ["load_id", "predicted_rate"]
    assert len(preds) == 12_000
    assert preds["predicted_rate"].isna().sum() == 0
    assert (preds["predicted_rate"] > 0).all()
