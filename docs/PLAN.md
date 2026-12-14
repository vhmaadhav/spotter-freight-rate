# Plan: Spotter AI freight-rate assessment

## 1. What they ask

From the email (14 Dec 2026, Ena @ Spotter), the PDF brief and `readme.md`:

- Train on `data/train_test.csv` (48,000 labeled loads). **We choose and defend the train/validation split.**
- Predict `posted_rate` for all 12,000 loads in `data/validation.csv` → `validation_predictions.csv` (`load_id,predicted_rate`, exactly).
- Fill `predicted_rate` in `data/december_chart_inputs.csv` (31 days, one lane: Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb, only the date changes).
- Run `score.py`: it only checks the file formats and draws `scorer_results/candidate_december.png`. **Spotter scores the real accuracy privately; the metric is not disclosed.**
- Submit: GitHub repo (code, deps, run steps), the predictions CSV, a PDF/DOCX report (split/validation approach + December chart), and a 2–3 min Loom with camera covering EDA findings, data-quality fixes, model choice, split, and a code walkthrough.
- Budget: ≤ 8 work hours. About 4% of people who finish it reach the interview. Download links expire after 1 week (files already saved).

## 2. What the data says (EDA, `notebooks/eda1–7.py`)

**Shape and time**
- Train: Jan 1 – Oct 31 2025, about 4.8k loads/month. Validation: **Nov 1 – Dec 31 2025** (5.8k Nov, 6.2k Dec). This is a forecast into the future, so the split has to be by time.
- 3 equipment types (Dry Van 57%, Reefer 25%, Flatbed 18%), 64 cities, 4,014 lanes. December has no training data at all.

**What drives the rate**
- Distance explains almost everything (Spearman 0.98 with log rate). Rate per mile falls with distance: about $2.9/mi under 150 mi, $1.9/mi over 2,500 mi. Reefer > Flatbed > Dry Van.
- `quote_signal` adds real value (it matters most on long hauls): out-of-time clean MAE goes from 53 to 44.
- **`market_index` is a trap.** It tracks the daily rate level closely (daily corr 0.70; 0.92 in the first half of the year), but the relationship drifts: its effect roughly halves from the first half to the second half, and its level shifts (training mean 1.08, Nov–Dec mean 0.93). Every version tried makes out-of-time error worse: raw (MAE 44 → 89), monotone, linear-tree, two-stage with trend, relative to a 14/30/60-day trailing mean. A random K-fold split would hide this. That is the main point the report has to make about the split.
- Day of week and month effects are small (≈ ±2–3% month level, peaking Jun).

**Data-quality problems (they look planted)**
| Issue | Size | Fix |
|---|---|---|
| Rate outliers 3–13× or 0.2–0.33× the lane median | ~1.3% beyond 0.5–2× | Robust loss + drop from training; report metrics both with and without them |
| Negative weights (sign flips) | 292 | `abs()`, plus a flag |
| Weight capped at ±47,500 | 1,204 | Keep the value, add an `is_capped` flag |
| Missing weight / market_index | 300 / 374 | Missing-value flag; LightGBM handles NaN natively |
| Distance not matching coordinates (road/haversine up to 9.6× vs 1.18 typical) | ~110 train rows (>1.6×), 34 in validation | Flag, recompute from lane median distance |
| Coordinates are shifted/synthetic but consistent per city | all | Use them as-is (consistent), don't trust them as real geography |
| **8 cities in validation never seen in training** (Chicago, Charlotte, Laredo, San Diego, …) | 12% of validation rows | Use features that generalize (coordinates, distance), not city IDs; test this with a city-holdout split |

**Baselines (train Jan–Aug, test Sep–Oct, clean rows)**
| Model | MAE | MAPE |
|---|---|---|
| Distance × equipment $/mi | 229 | — |
| LightGBM, static features | 53 | 2.2% |
| + quote_signal | **44** | **1.8%** |
| + market_index (raw) | 89 | 3.4% |

## 3. Approach

**Validation (the core of the report)**
1. Rolling-origin, expanding-window CV with 4 folds: train ≤ Jun → test Jul, ≤ Jul → Aug, ≤ Aug → Sep, ≤ Sep → Oct. This matches the real use (fit on the past, predict the next 1–2 months).
2. City-holdout check: hide 8 random cities completely, to estimate error on the 12% of validation rows with unseen cities.
3. Adversarial validation (train vs validation features) to show which features shift: `market_index` should stand out.
4. Show that random K-fold gives a misleadingly optimistic score (with `market_index` it looks good, out of time it fails).
5. Report MAE, RMSE and MAPE on all rows and on clean rows, since the hidden metric is unknown.

**Features**: distance, haversine, circuity, coordinates, equipment, cleaned weight + flags, `quote_signal`, day of week, holiday flags, and out-of-fold target encodings of lanes and cities with coordinate-based fallback for unseen cities. `market_index` stays only if rolling-origin CV says it helps.

**Target / loss**: log(rate) with Huber or L1 loss (robust to the outliers). Also try log(rate per mile).

**Models**: LightGBM (monotone in distance) + CatBoost, then a simple blend chosen on the rolling-origin folds. Final model is refit on all of Jan–Oct.

**December chart**: Lexington and Fort Wayne coordinates come from the training data's city table. `quote_signal` (and `market_index` if used) come from the validation file's December rows, aggregated by date, since those are given inputs, not labels. Holiday effects can't be learned (no December in training), so the curve has to be checked against real Dec 2025 dry-van behaviour from the research, and the report says plainly what is learned and what is assumed.

## 4. Steps and time (≈ 8 h)

| # | Step | Who | Time |
|---|---|---|---|
| 1 | `src/spotter_freight/data.py`: loading, cleaning, flags | glm worker | 0.5 h |
| 2 | `features.py`: features + OOF encodings | glm worker | 1 h |
| 3 | `cv.py`: rolling-origin, city-holdout, adversarial validation | glm worker | 1 h |
| 4 | Experiments: target/loss, market_index decision, LightGBM vs CatBoost, blend | Opus + workers | 2 h |
| 5 | `train.py` / `predict.py`: final fit, both prediction files, `score.py` | glm worker | 0.5 h |
| 6 | Error analysis by distance, equipment, unseen cities; December chart check | Opus | 0.5 h |
| 7 | Report PDF (split approach, findings, chart) | Opus | 1 h |
| 8 | Loom script (2–3 min) — you record it | you | 0.5 h |
| 9 | Make the repo public (or add reviewers) and submit | you | — |

## 5. Open questions for you

- Deadline for submission (the email gives none; links expire 21 Dec 2026).
- Repo is private now: make it public at submission, or share with specific reviewers?
- Should the assessment data be committed? Currently left out of git (it's Spotter's), and the README says where to place it.

## 6. What the research adds ([research.md](research.md))

- **Real December 2025 market (DAT, Jan 2026):** dry-van spot rates averaged $2.29/mi, up $0.20 from November and about 9% above Dec 2024. C.H. Robinson describes capacity tightening after Thanksgiving and before Christmas, then thin activity from Christmas to New Year. Expect the chart to sit at or slightly above November's level, not to fall.
- **December chart approach:** the chart must be the model's own output, not a curve shaped by hand. Inputs: coordinates from the city table, and `quote_signal` per date from the validation file's December rows. The research assumed those values were missing, but they are given. DAT's +$0.20/mi is a sanity check only. If the model shows no December lift (it can't learn holidays with no December data), the report says so plainly instead of faking one.
- **Validation:** the research agrees with section 3: forward-chaining monthly CV, adversarial validation with its AUC reported, strictly out-of-fold lane encodings.
- **Extras worth the time:** error tables by equipment and distance band, and conformal prediction intervals (MAPIE). In the report, frame MAE in dollars as broker margin at risk.
- **Reviewers grade the reasoning:** a clear, defensible write-up matters more than small accuracy gains.
