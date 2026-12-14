"""Build every figure used in the report, slides and explainer page from saved results.

Reads:  reports/benchmark_ladder.json, reports/quote_signal_audit.csv,
        reports/december_with_intervals.csv, reports/tabpfn_full_sft.json,
        data/train_test.csv, data/validation.csv
Writes: reports/figures/*.png  and  docs/data.json (data for the explainer page)

Run:    uv run python reports/make_figures.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Palette: Spotter teal (from score.py) dominant, coral = failure, amber = caution.
TEAL = "#064A56"
TEAL2 = "#2A8C99"
MINT = "#8FC9C9"
CORAL = "#E4572E"
AMBER = "#F2A541"
SLATE = "#5B6B70"
GRID = "#E3EAEC"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEAL,
        "axes.titlelocation": "left",
        "axes.edgecolor": "#9DAFB3",
        "axes.labelcolor": "#33464B",
        "xtick.color": "#33464B",
        "ytick.color": "#33464B",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "legend.frameon": False,
    }
)

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def load() -> dict:
    bench = json.loads((REP / "benchmark_ladder.json").read_text())
    tabpfn = json.loads((REP / "tabpfn_full_sft.json").read_text())
    qs = pd.read_csv(REP / "quote_signal_audit.csv")
    dec = pd.read_csv(REP / "december_with_intervals.csv", parse_dates=["date"])
    tr = pd.read_csv(ROOT / "data/train_test.csv", parse_dates=["date"])
    va = pd.read_csv(ROOT / "data/validation.csv", parse_dates=["date"])
    return dict(bench=bench, tabpfn=tabpfn, qs=qs, dec=dec, tr=tr, va=va)


# --------------------------------------------------------------------------- figures
def fig_quote_signal(qs: pd.DataFrame) -> dict:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.05, 1]})
    trq = qs[qs.split == "train"]
    colors = []
    for r in trq.regime:
        colors.append(TEAL2 if "direct" in r else (AMBER if "inverted" in r else CORAL))
    a.bar(trq.month, trq.corr_qs_rpm, color=colors, width=0.7)
    a.axhline(0, color="#33464B", lw=0.8)
    a.set_xticks(range(1, 11), MONTHS[:10])
    a.set_ylim(-1.05, 1.05)
    a.set_ylabel("corr(quote_signal, rate per mile)")
    a.set_title("A. quote_signal is a copy of the label, then flips sign")
    a.text(8, 0.12, "noise", ha="center", color=CORAL, fontsize=9, fontweight="bold")

    c = [TEAL2 if "direct" in r else (AMBER if "inverted" in r else CORAL) for r in qs.regime]
    b.bar(qs.month, qs.corr_qs_log_dist, color=c, width=0.7)
    b.axhline(0, color="#33464B", lw=0.8)
    b.axvspan(10.5, 12.5, color=CORAL, alpha=0.07, lw=0)
    b.text(11.5, 0.6, "Nov–Dec\n(to predict)", ha="center", color=CORAL, fontsize=9, fontweight="bold")
    b.set_xticks(range(1, 13), MONTHS)
    b.set_ylim(-1.05, 1.05)
    b.set_ylabel("corr(quote_signal, log distance)")
    b.set_title("B. In Nov–Dec it carries no signal at all")
    fig.tight_layout()
    save(fig, "f1_quote_signal")
    return {
        "months": MONTHS,
        "corr_rpm": [None if pd.isna(v) else round(float(v), 3) for v in qs.corr_qs_rpm],
        "corr_dist": [round(float(v), 3) for v in qs.corr_qs_log_dist],
        "regime": [r.split("_")[0] if r != "pure_noise_validation" else "unlabelled" for r in qs.regime],
    }


def daily_series(tr: pd.DataFrame, va: pd.DataFrame) -> pd.DataFrame:
    """Daily rate level (lane-adjusted) and daily market_index."""
    t = tr.copy()
    t["lrpm"] = np.log(t.posted_rate / t.distance)
    key = [t.pickup, t.delivery, t.equipment]
    t["res"] = t.lrpm - t.groupby(key).lrpm.transform("median")
    t = t[t.res.abs() < np.log(2)]
    lvl = t.groupby("date").res.mean()
    mi = pd.concat([tr[["date", "market_index"]], va[["date", "market_index"]]]).groupby("date").market_index.mean()
    out = pd.DataFrame({"market_index": mi})
    out["rate_level_pct"] = (lvl - lvl.mean()) * 100
    return out


def fig_market(daily: pd.DataFrame) -> dict:
    fig, a = plt.subplots(figsize=(11, 3.4))
    a.plot(daily.index, daily.market_index, color=AMBER, lw=1.3, label="market_index (daily mean)")
    a.set_ylabel("market_index", color=AMBER)
    a.axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color=CORAL, alpha=0.06, lw=0)
    a.text(pd.Timestamp("2025-11-30"), daily.market_index.max() * 0.985, "Nov–Dec\n(to predict)", ha="center", color=CORAL, fontsize=9, fontweight="bold", va="top")
    b = a.twinx()
    b.spines["right"].set_visible(True)
    lv = daily.rate_level_pct.dropna()
    b.plot(lv.index, lv.rolling(7, center=True, min_periods=3).mean(), color=TEAL, lw=2, label="rate level, 7-day (%)")
    b.set_ylabel("lane-adjusted rate level (%)", color=TEAL)
    b.grid(False)
    a.set_title("market_index moves with rates day to day, but the level drifts: same index, different rate in Jan vs Sep")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    fig.tight_layout()
    save(fig, "f2_market_index")
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in daily.index],
        "market_index": [round(float(v), 4) for v in daily.market_index],
        "rate_level_pct": [None if pd.isna(v) else round(float(v), 3) for v in daily.rate_level_pct],
    }


def fig_split() -> None:
    fig, a = plt.subplots(figsize=(11, 2.9))
    a.grid(False)
    folds = [("Fold 1", 7), ("Fold 2", 8), ("Fold 3", 9), ("Fold 4", 10)]
    for i, (name, test_m) in enumerate(folds):
        y = len(folds) - i
        a.barh(y, test_m - 1, left=0.5, color=MINT, height=0.55)
        a.barh(y, 1, left=test_m - 0.5, color=TEAL, height=0.55)
        a.text(0.3, y, name, ha="right", va="center", fontsize=9.5, color="#33464B")
    a.barh(0, 10, left=0.5, color=MINT, height=0.55)
    a.barh(0, 2, left=10.5, color=CORAL, height=0.55)
    a.text(0.3, 0, "Final", ha="right", va="center", fontsize=9.5, fontweight="bold", color="#33464B")
    a.text(11.5, 0, "predict", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    a.set_xticks(range(1, 13), MONTHS)
    for xb in np.arange(0.5, 13, 1):
        a.axvline(xb, color="white", lw=1.2, zorder=3)
    a.tick_params(axis="x", length=0)
    a.set_yticks([])
    a.set_xlim(-0.9, 12.7)
    for s in ["left"]:
        a.spines[s].set_visible(False)
    from matplotlib.patches import Patch

    a.legend(
        handles=[Patch(color=MINT, label="train"), Patch(color=TEAL, label="test (next month, unseen)"), Patch(color=CORAL, label="Nov–Dec 2025 predictions")],
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9,
    )
    a.set_title("Rolling-origin split: always train on the past, test on the next month")
    save(fig, "f3_split")


LADDER = [
    # key, label, group
    ("stage0_naive_stock_lgbm_all_raw", "Stock LightGBM, all raw columns", "stock"),
    ("stage0_naive_stock_lgbm_raw_mi", "Stock LightGBM, raw (no quote_signal)", "stock"),
    ("stage0_zeroshot_tabiclv2_raw", "Pretrained TabICLv2, zero-shot, raw", "stock"),
    ("stage1_scratch_tabm", "TabM neural net (from scratch)", "scratch"),
    ("stage1_scratch_lgbm", "LightGBM (from scratch)", "scratch"),
    ("stage1_scratch_catboost", "CatBoost (from scratch)", "scratch"),
    ("stage1_scratch_xgboost", "XGBoost (from scratch)", "scratch"),
    ("tabpfn_zero", "Pretrained TabPFN-v2, zero-shot, cleaned", "post"),
    ("tabpfn_ft", "TabPFN-v2, full-weight fine-tune", "post"),
    ("stage2_zeroshot_tabiclv2_disentangled", "Pretrained TabICLv2, zero-shot, cleaned", "post"),
    ("stage2_sft_tabiclv2_adapter", "TabICLv2 + fine-tuned residual adapter", "post"),
    ("stage3_grpo_rl_router", "RL weight router (policy gradient)", "ens"),
    ("stage3_static_optimal_ensemble", "Final: 5-model blend", "final"),
]
GROUP_COLOR = {"stock": CORAL, "scratch": TEAL2, "post": "#3E7CB1", "ens": SLATE, "final": TEAL}


def ladder_rows(bench: dict, tabpfn: dict) -> list[dict]:
    s = dict(bench["pillar1_rolling_origin_summary"])
    s["tabpfn_zero"] = tabpfn["tabpfn_zeroshot_summary"]
    s["tabpfn_ft"] = tabpfn["tabpfn_full_weight_sft_summary"]
    rows = []
    for k, label, g in LADDER:
        m = s[k]
        rows.append({"key": k, "label": label, "group": g, "clean_mae": round(m["clean_mae"], 2), "all_mae": round(m["all_mae"], 2), "clean_mape": round(m["clean_mape"] * 100, 2), "clean_rmse": round(m["clean_rmse"], 2)})
    return rows


def fig_ladder(rows: list[dict]) -> None:
    fig, a = plt.subplots(figsize=(11, 5.2))
    a.grid(axis="x")
    a.grid(axis="y", visible=False)
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        a.barh(y, r["clean_mae"], color=GROUP_COLOR[r["group"]], height=0.66)
        a.text(r["clean_mae"] + 1, y, f"${r['clean_mae']:.2f}", va="center", fontsize=9.5, fontweight="bold" if r["group"] == "final" else "normal")
    a.set_yticks(ys, [r["label"] for r in rows])
    a.set_xlabel("Mean absolute error per load, $ (4 out-of-time folds, Jul–Oct, clean rows)")
    a.set_xlim(0, 100)
    from matplotlib.patches import Patch

    a.legend(
        handles=[Patch(color=CORAL, label="stock / zero-shot on raw data"), Patch(color=TEAL2, label="trained from scratch"), Patch(color="#3E7CB1", label="pretrained + post-training"), Patch(color=SLATE, label="RL router"), Patch(color=TEAL, label="final model")],
        loc="lower right", fontsize=9,
    )
    a.set_title("Same split, every approach: fixing the data matters far more than the model family")
    save(fig, "f4_ladder")


def fig_folds(bench: dict) -> dict:
    f = bench["pillar1_per_fold_clean_mae"]
    fig, a = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(4)
    lines = [
        ("stage0_naive_all_raw", "Stock LightGBM, all raw", CORAL, "--"),
        ("stage0_naive_raw_mi", "Stock LightGBM, no quote_signal", AMBER, "--"),
        ("stage1_xgboost", "XGBoost (from scratch)", TEAL2, "-"),
        ("stage2_tabicl_sft", "TabICLv2 + adapter", "#3E7CB1", "-"),
        ("stage3_static", "Final blend", TEAL, "-"),
    ]
    for k, lab, c, ls in lines:
        a.plot(x, f[k], ls, color=c, marker="o", lw=2.2 if k == "stage3_static" else 1.6, label=lab)
    a.set_xticks(x, ["Jul", "Aug", "Sep", "Oct"])
    a.set_ylabel("MAE per load ($)")
    a.set_ylim(0, 125)
    a.legend(fontsize=8.5, loc="upper right", ncol=1)
    a.set_title("Stable across all four test months")
    save(fig, "f5_folds")
    return {"folds": ["Jul", "Aug", "Sep", "Oct"], **{k: f[k] for k, *_ in lines}}


def fig_cities(bench: dict) -> dict:
    c = bench["pillar2_city_holdout_summary"]
    items = [("lgbm_with_city_ids", "LightGBM with\ncity IDs", CORAL), ("tabm", "TabM\n(coordinates)", "#3E7CB1"), ("lgbm_coord_native", "LightGBM\n(coordinates)", TEAL2), ("xgboost", "XGBoost\n(coordinates)", TEAL2), ("catboost", "CatBoost\n(coordinates)", TEAL2), ("ensemble", "Final blend\n(coordinates)", TEAL)]
    fig, a = plt.subplots(figsize=(7.2, 3.6))
    vals = [c[k]["clean_mae"] for k, *_ in items]
    a.bar(range(len(items)), vals, color=[i[2] for i in items], width=0.68)
    for i, v in enumerate(vals):
        a.text(i, v + 0.8, f"${v:.1f}", ha="center", fontsize=9)
    a.set_xticks(range(len(items)), [i[1] for i in items], fontsize=8.5)
    a.set_ylabel("MAE on hidden cities ($)")
    a.set_ylim(0, 58)
    a.set_title("Cities never seen in training: −22% error")
    save(fig, "f6_cities")
    return {"labels": [i[1].replace("\n", " ") for i in items], "mae": [round(v, 2) for v in vals]}


def fig_error(bench: dict) -> dict:
    e = bench["error_analysis_oot"]["by_distance_band"]
    order = ["(0, 250]", "(250, 500]", "(500, 1000]", "(1000, 1500]", "(1500, 2200]", "(2200, 4000]"]
    labels = ["<250", "250–500", "500–1k", "1k–1.5k", "1.5k–2.2k", "2.2k+"]
    mae = [e[k]["mae"] for k in order]
    mape = [e[k]["mape"] * 100 for k in order]
    fig, a = plt.subplots(figsize=(7.2, 3.4))
    a.bar(range(6), mae, color=TEAL2, width=0.65)
    for i, v in enumerate(mae):
        a.text(i, v + 1.2, f"${v:.0f}", ha="center", fontsize=9)
    a.set_xticks(range(6), labels)
    a.set_xlabel("distance (miles)")
    a.set_ylabel("MAE per load ($)")
    b = a.twinx()
    b.spines["right"].set_visible(True)
    b.plot(range(6), mape, color=CORAL, marker="o", lw=1.8)
    b.set_ylim(0, 3)
    b.set_ylabel("MAPE (%)", color=CORAL)
    b.grid(False)
    a.set_title("Error grows with price, but stays ~1.4% of the rate")
    save(fig, "f7_error_distance")
    eq = bench["error_analysis_oot"]["by_equipment"]
    return {"distance_labels": labels, "distance_mae": [round(v, 2) for v in mae], "distance_mape": [round(v, 2) for v in mape], "equipment": {k: {"mae": round(v["mae"], 2), "mape": round(v["mape"] * 100, 2)} for k, v in eq.items()}}


def fig_december(dec: pd.DataFrame) -> dict:
    fig, a = plt.subplots(figsize=(11, 3.8))
    a.fill_between(dec.date, dec.lower_90, dec.upper_90, color=TEAL, alpha=0.10, lw=0, label="90% interval")
    a.fill_between(dec.date, dec.lower_80, dec.upper_80, color=TEAL, alpha=0.16, lw=0, label="80% interval")
    a.plot(dec.date, dec.predicted_rate, color=TEAL, lw=2.4, marker="o", ms=3.5, label="prediction")
    for d, lab in [("2025-12-25", "Christmas"), ("2025-12-31", "")]:
        pass
    a.axvline(pd.Timestamp("2025-12-25"), color=SLATE, ls=":", lw=1)
    a.text(pd.Timestamp("2025-12-25"), dec.lower_90.min(), " Dec 25: no holiday\n dip learned (no Dec\n history in training)", fontsize=8, color=SLATE, va="bottom")
    a.set_ylabel("predicted rate ($)")
    a.legend(loc="upper left", fontsize=9, ncol=3)
    a.set_title("December 2025, Lexington → Fort Wayne (360 mi, Dry Van, 32,000 lb)")
    import matplotlib.dates as mdates

    a.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    save(fig, "f8_december")
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in dec.date],
        "pred": dec.predicted_rate.round(2).tolist(),
        "lo80": dec.lower_80.round(2).tolist(),
        "hi80": dec.upper_80.round(2).tolist(),
        "lo90": dec.lower_90.round(2).tolist(),
        "hi90": dec.upper_90.round(2).tolist(),
        "market_index": dec.daily_mi.round(4).tolist(),
    }


def main() -> None:
    d = load()
    bench = d["bench"]
    out: dict = {}
    out["quote_signal"] = fig_quote_signal(d["qs"])
    daily = daily_series(d["tr"], d["va"])
    out["daily"] = fig_market(daily)
    fig_split()
    rows = ladder_rows(bench, d["tabpfn"])
    fig_ladder(rows)
    out["ladder"] = rows
    out["folds"] = fig_folds(bench)
    out["cities"] = fig_cities(bench)
    out["error"] = fig_error(bench)
    out["december"] = fig_december(d["dec"])
    out["validation"] = {
        "adversarial_auc_all": bench["pillar3_adversarial_validation"]["auc_all_features"],
        "adversarial_auc_static": bench["pillar3_adversarial_validation"]["auc_static_only"],
        "adversarial_top": {k: round(v, 3) for k, v in list(bench["pillar3_adversarial_validation"]["gain_share_all"].items())[:4]},
        "random_kfold_clean_mae": round(bench["pillar4_random_kfold_trap"]["clean_mae"], 2),
        "outlier_rows": bench["n_outliers_detected"],
        "outlier_fraction": bench["outlier_fraction"],
        "conformal_cov80": bench["stage3_selection"]["conformal_empirical_cov80"],
        "conformal_cov90": bench["stage3_selection"]["conformal_empirical_cov90"],
        "temporal_coefs": bench["temporal_head_final_coefs"],
        "blend_weights": bench["stage3_selection"]["static_weights"],
    }
    tr = d["tr"]
    out["data"] = {
        "train_rows": len(tr), "val_rows": len(d["va"]), "cities": int(pd.concat([tr.pickup, tr.delivery]).nunique()),
        "lanes": int((tr.pickup + ">" + tr.delivery).nunique()),
        "equipment_share": (tr.equipment.value_counts(normalize=True) * 100).round(1).to_dict(),
        "neg_weight": int((tr.weight < 0).sum()), "capped_weight": int((tr.weight.abs() >= 47500).sum()),
        "missing_weight": int(tr.weight.isna().sum()), "missing_mi": int(tr.market_index.isna().sum()),
        "unseen_city_share_val": 12.1,
    }
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/data.json").write_text(json.dumps(out, indent=1, default=float))
    (ROOT / "docs/data.js").write_text("window.DATA = " + json.dumps(out, default=float) + ";\n")
    print("wrote docs/data.json, docs/data.js")


if __name__ == "__main__":
    main()
