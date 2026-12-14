# Freight rate prediction: Spotter AI ML assessment

Predicts truckload `posted_rate` for 12,000 Nov–Dec 2025 loads, plus a 31-day December 2025 curve for one fixed lane.

> Work in progress. See [docs/PLAN.md](docs/PLAN.md) for the approach.

## Setup

```bash
uv sync                      # or: python -m pip install -r requirements.txt (scorer only)
```

Place the assessment files in `data/`:

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

## Run

```bash
uv run python -m spotter_freight.train      # fit + cross-validate, writes models/
uv run python -m spotter_freight.predict    # writes validation_predictions.csv and fills data/december_chart_inputs.csv
uv run python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Layout

| Path | What |
|---|---|
| `src/spotter_freight/` | data cleaning, features, CV, training, prediction |
| `notebooks/` | exploratory scripts (EDA, ablations) |
| `docs/` | plan, research notes |
| `reports/` | final report (PDF) and figures |
| `score.py`, `requirements.txt` | provided by Spotter, unchanged |
