# Predicting truckload spot rates

Solution to the Spotter AI Machine Learning Engineer assessment: predict `posted_rate` for 12,000 truckloads in November–December 2025 from 48,000 labelled loads in January–October 2025, plus a 31-day December curve for one fixed lane.

**Result:** on four out-of-time test months the final model's error is **$33.37 per load (1.41% MAPE)**, against **$88.91** for a stock LightGBM on the raw columns (−62%). On cities hidden from training, error falls from $48.94 (city IDs) to $37.97 (coordinate features).

| | |
|---|---|
| Report (PDF, LaTeX) | [`reports/spotter_freight_report.pdf`](reports/spotter_freight_report.pdf) |
| Slides | [`slides/spotter_freight_slides.pptx`](slides/spotter_freight_slides.pptx) |
| Interactive walkthrough | [vhmaadhav.github.io/spotter-freight-rate/docs](https://vhmaadhav.github.io/spotter-freight-rate/docs/) (source: [`docs/`](docs/)) |
| Predictions | [`validation_predictions.csv`](validation_predictions.csv) |
| December chart from `score.py` | [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png) |

## What I found

1. **`quote_signal` leaks the label, then stops.** In Jan, Feb, Mar, Jun and Sep it is a near-exact copy of rate per mile (r ≈ +0.93); in Apr, May, Jul and Oct a mirrored copy (r ≈ −0.95); in August and in Nov–Dec it is pure noise. Pooled over the year its correlation is about zero. **Dropped.**
2. **`market_index` is real but drifts.** Day-to-day it moves with rates, but rates trend up ≈7.5% a year while the index cycles, so trees map a low September index to January prices. Giving trees the raw index doubled out-of-time error. **Modelled with a small linear time model instead.**
3. **A quarter-end ramp.** Rates climb through March, June and September and drop on the 1st of the next quarter (Dry Van +2.5%, Reefer +4.7%, Flatbed +6.7% by month end). December is a quarter-end month.
4. **Data-quality issues:** 3.6% rate outliers (some 3–13× the lane norm), 292 negative weights, 1,204 weights capped at 47,500 lb, missing weight / `market_index`, and 8 cities in Nov–Dec (12% of loads) that never appear in training.

## Validation

The data is a forecast, so validation respects time:

- **Rolling origin (primary):** four expanding-window folds, testing on Jul, Aug, Sep and Oct, each trained only on earlier months. Everything that learns from labels is refit inside each fold.
- **City holdout:** 8 cities hidden from training entirely (3 random draws), for the unseen cities in Nov–Dec.
- **Adversarial validation:** train vs Nov–Dec separable with AUC 0.91, but 0.56 without the market columns, so the shift lives in `market_index`, `quote_signal` and the calendar.
- **Random k-fold, as a warning:** reports $28.11, optimistic because it sees the future.

The hidden metric is unknown, so MAE, RMSE and MAPE are reported on all rows and on clean rows (outliers removed).

## Model

On log rate: a **robust linear time model** (daily `market_index`, trend, quarter-end ramp × equipment, weekday) plus a **lane model** on the residual, blended from LightGBM, CatBoost, XGBoost, TabM and TabICLv2 with a fine-tuned residual adapter. The time part extrapolates into Nov–Dec; the lane part uses only coordinates, distance, equipment and weight, which carry over to new cities.

| Approach (same 4 folds) | MAE clean | MAPE clean | MAE all rows |
|---|---:|---:|---:|
| Stock LightGBM, all raw columns | $88.91 | 3.54% | $140.79 |
| Pretrained TabICLv2, zero-shot on raw data | $75.26 | 3.10% | $127.87 |
| XGBoost, from scratch on cleaned features | $34.04 | 1.44% | $90.43 |
| TabICLv2 zero-shot → + fine-tuned adapter | $35.78 → $34.55 | 1.44% | $89.26 |
| TabPFN-v2 zero-shot → full-weight fine-tune | $36.03 → $36.55 | 1.53% | $90.85 |
| RL weight router (policy gradient) | $33.40 | 1.41% | $89.45 |
| **Final: static 5-model blend** | **$33.37** | **1.41%** | **$89.38** |

The RL router did not beat the static blend, so the simpler blend ships. Full numbers: [`reports/benchmark_ladder.json`](reports/benchmark_ladder.json).

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Put the assessment files in `data/` (they are not committed):

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

```bash
uv sync
uv run python -m spotter_freight.train     # all checks, full comparison, final model -> models/
uv run python -m spotter_freight.predict   # validation_predictions.csv + fills data/december_chart_inputs.csv
uv run python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
uv run pytest -q
```

Training runs on CPU. The full comparison including the pretrained models was also run on one cloud GPU with `modal run scripts/modal_gpu_run.py`. `make figures`, `make report` (needs [tectonic](https://tectonic-typesetting.github.io)) and `make slides` (needs Node) rebuild the deliverables from `reports/benchmark_ladder.json`.

## Layout

| Path | What |
|---|---|
| `src/spotter_freight/data.py` | loading, cleaning, outlier detection, `quote_signal` audit |
| `src/spotter_freight/features.py` | coordinate geometry, distance and weight features, time design matrix |
| `src/spotter_freight/temporal.py` | robust linear time model |
| `src/spotter_freight/cv.py` | rolling-origin folds, city holdout, adversarial validation, metrics |
| `src/spotter_freight/models.py` | LightGBM, CatBoost, XGBoost, TabM, TabICLv2 + adapter, TabPFN-v2 |
| `src/spotter_freight/rl_conformal.py` | blend weights, RL router, conformal intervals |
| `src/spotter_freight/train.py`, `predict.py` | training pipeline and final predictions |
| `reports/` | results JSON, figures, LaTeX report |
| `slides/`, `docs/` | slide deck builder, interactive walkthrough |
| `notebooks/` | exploratory scripts used during EDA |
| `score.py`, `requirements.txt` | provided by Spotter, unchanged |

## Limitations

There is no December in the training data, so no Christmas or New Year dip can be learned; the December curve's upward drift comes from the quarter-end ramp seen in March, June and September. The outlier rule removes 3.6% of rows from training; if the hidden metric includes such rows, every model pays roughly the same extra $55 per load.
