# Multi-Signal TFT for Supply Chain Demand Planning (V3)

Probabilistic daily demand forecasting with a **Temporal Fusion Transformer (TFT)**
on the M5 (Walmart) dataset, enriched with public weather, holiday, news-uncertainty
and macro signals, and evaluated as an inventory-planning tool rather than only as
a forecast.

> AMLBT project · Goa Institute of Management · PGDM BDA 2026–28 · Group 14A

The rule behind every design choice is **covariate availability**: a feature may
enter the TFT decoder only if its value is knowable at the forecast origin for
every lead. Observed future weather is therefore never a "known future" input in
a deployable model. It appears only in the clearly labelled *oracle* comparator.

---

## Contents

- [Headline results](#headline-results)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Pipeline](#pipeline)
- [Model variants (ablation)](#model-variants-ablation)
- [Command-line options](#command-line-options)
- [Outputs](#outputs)
- [Data sources](#data-sources)
- [What changed in V3](#what-changed-in-v3)
- [Indian-market extensions](#indian-market-extensions)
- [Reproducibility](#reproducibility)
- [Known limitations](#known-limitations)

---

## Headline results

Full run in `outputs_v3/`: 3 stores (CA_1, TX_1, WI_1) × 200 items, 4 rolling
origins × 28-day horizon, Feb–May 2016. Pooled over all test windows:

> **These numbers come from a single training seed.** GPU training is not
> bit-reproducible: with identical settings, test WMAPE varied by about 1 point between
> repeat fits, about the size of the weather and news effects below. The pipeline now
> trains 3 seeds per model and reports seed-averaged forecasts plus a seed-stability
> table (see [Reproducibility](#reproducibility)). Re-run with `--out-dir outputs_v3`
> to add seeds 43–44 on top of these fits before quoting the small effects.

| Model | WMAPE % | MAE | Pinball | 80 % coverage (raw → calibrated) |
|---|---:|---:|---:|---:|
| Seasonal naive | 61.38 | 4.34 | 1.394 | 84.1 → 84.1 |
| XGBoost (direct, quantile) | 51.49 | 3.64 | 1.172 | 82.0 → 80.9 |
| TFT · calendar only | 49.32 | 3.49 | 1.129 | 73.1 → 80.2 |
| **TFT · + weather (climatology in decoder)** | **48.73** | **3.44** | **1.120** | 72.8 → 80.3 |
| TFT · + news / geopolitics / macro | 49.29 | 3.48 | 1.132 | 71.2 → 79.7 |
| TFT · full (+ LSTM anomaly detector) | 49.51 | 3.50 | 1.137 | 71.7 → 79.5 |

Paired comparisons (store × origin cluster bootstrap, 95 % CI on ΔWMAPE in points):

- **TFT vs XGBoost:** −2.17 [−2.96, −1.33]. **TFT vs naive:** −12.06 [−13.42, −10.87]
- **Adding weather:** −0.59 [−0.97, −0.27]. This is the only external signal that clearly helps.
- **Adding news / macro on top:** +0.56 [+0.13, +0.98], which makes accuracy worse.
- **Full stack vs calendar-only:** +0.19 [−0.35, +0.73], no detectable difference.
- **Split-conformal recalibration** brings the TFT's 80 % interval from about 72 % to about 80 % coverage.

Full tables: `outputs_v3/table_pooled_metrics.csv`, `table_significance.csv`,
`table_cost_grid_calibrated.csv`. The paper-ready LaTeX is in `outputs_v3/paper_assets/`.

---

## Repository structure

```
.
├── run_pipeline.py            # entry point: build data → train → evaluate → paper assets
├── requirements.txt
├── notebooks/
│   └── colab_run.ipynb        # one-click Colab (T4) run, resumable on Google Drive
├── src/
│   ├── config.py              # single Config dataclass: every experiment setting lives here
│   ├── features.py            # base table, rolling origins, per-origin helper models, audits
│   ├── models.py              # TFT variants, seasonal naive, XGBoost direct baseline
│   ├── evaluate.py            # metrics, conformal calibration, clustered tests, cost grid, LaTeX/figures
│   ├── india.py               # India deployment adapter (holidays, festival drift, registry)
│   └── sources/               # one module per external data source, all cached on disk
│       ├── http.py            #   cached HTTP client (data/cache/)
│       ├── m5.py              #   M5 loader, train-only item selection, synthetic smoke data
│       ├── weather.py         #   Open-Meteo ERA5 observed + 1991–2010 climatology
│       ├── holidays_events.py #   Nager.Date public holidays (offline `holidays` fallback)
│       └── news_signals.py    #   FRED EPU/macro, GPR, GDELT, trailing z-scores, corroboration gate
├── tests/
│   └── test_offline.py        # fast offline unit tests (no network / GPU)
├── data/                      # git-ignored
│   ├── m5/                    #   Kaggle M5 CSVs go here
│   └── cache/                 #   every external API response (fixes the data vintage)
├── outputs_v3/                # git-ignored: results of the full run (default --out-dir)
└── archive/                   # git-ignored: superseded V2 outputs, kept for reference
```

---

## Quick start

### 1. Install

```bash
git clone https://github.com/thisisgeniusguy-gif/supplychain-prediction-using-trends-weather-news.git
cd supplychain-prediction-using-trends-weather-news
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12 and 3.13, torch 2.15, pytorch-forecasting 1.8.0 and lightning 2.6.

### 2. Get the M5 data

Accept the rules of the [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
competition, then:

```bash
pip install kaggle                     # needs ~/.kaggle/kaggle.json
kaggle competitions download -c m5-forecasting-accuracy -p data/m5
unzip data/m5/m5-forecasting-accuracy.zip -d data/m5
```

The pipeline needs `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv`
in `data/m5/`. All other sources are downloaded automatically and need no API keys.

### 3. Run

```bash
pip install pytest && python -m pytest -q   # offline unit tests, seconds
python run_pipeline.py --smoke-test         # synthetic data end to end, ~5 min CPU
python run_pipeline.py                      # full run, 3 seeds → outputs_v3/  (~3× a single-seed run)
python run_pipeline.py --seeds 1            # one seed: ~2–4 h on a T4 GPU, but noisy comparisons
python run_pipeline.py --fast               # 3 origins, 150 items/store, 2 seeds
python run_pipeline.py --only-eval          # rebuild reports from saved predictions only
```

### On Google Colab

Open `notebooks/colab_run.ipynb` with a T4 runtime and run all cells. It mounts
Drive, installs dependencies, downloads M5 and runs with
`--out-dir /content/drive/MyDrive/tft_v3`. If Colab disconnects, re-run the same
cell and the run picks up where it stopped.

---

## Pipeline

```
M5 sales ─┐
weather ──┤                    ┌─ per origin (O1…O4) ───────────────────────┐
holidays ─┼─► base table ──►   │ helper models refit on train only          │──► predictions
EPU/GPR ──┤  (features.py)     │ (XGB weather elasticity, LSTM autoencoder) │    (preds/*.parquet)
macro ────┘                    │ train 9 variants (models.py)               │
                               └────────────────────────────────────────────┘
                                                    │
         conformal recalibration · clustered bootstrap / DM / sign tests ·
         16-scenario inventory cost grid · festival windows  (evaluate.py)
                                                    │
                                       paper_assets/ (LaTeX + figures)
```

1. **Base table.** Top-N items per store are ranked on training days only. External
   signals are joined with explicit publication lags: news indices lag 1 day and
   monthly macro data lags 35 days. Gaps are forward-filled only, never back-filled.
2. **Rolling origins.** Four non-overlapping 28-day test windows end on
   2016-05-22. Each origin uses an expanding training window plus the 28 days
   before the origin as validation.
3. **Helper models.** The XGBoost weather-elasticity multiplier and the LSTM-autoencoder
   anomaly score are refitted per origin. An assertion checks that their last
   training date is no later than the cut-off.
4. **Training.** One fit per origin and variant. Each fit is saved as soon as it
   finishes, so an interrupted run resumes.
5. **Evaluation.** Accuracy, quantile calibration, dependency-aware significance
   tests, inventory cost under 16 cost/lead-time scenarios, and accuracy in
   festival windows.

---

## Model variants (ablation)

Each matched pair differs in **exactly one thing**:

| Variant | Description | Deployable? |
|---|---|---|
| `seasonal_naive` | Repeats the last observed week; quantiles from weekly-naive residuals | ✅ |
| `xgboost_direct` | Direct multi-horizon quantile XGBoost on lags ≥ 28 days | ✅ |
| `tft_calendar` | TFT with calendar, events, SNAP, price and sales history | ✅ |
| `tft_weather` | + weather: observed in the encoder, climatology in the decoder | ✅ |
| `tft_weather_oracle` | as `tft_weather`, but **observed future** weather in the decoder | ❌ comparator |
| `tft_weather_news` | + EPU, GPR, macro, corroboration gate | ✅ |
| `tft_full` | + LSTM-autoencoder anomaly score | ✅ |
| `tft_full_oracle` | as `tft_full`, with observed future weather | ❌ comparator |
| `tft_full_price_unknown` | as `tft_full`, but price moved to encoder-only | ✅ |

The oracle variants are an *experimental comparator*, not an upper bound on accuracy.

---

## Command-line options

| Flag | Effect |
|---|---|
| `--smoke-test` | Tiny synthetic dataset, no network. Writes to `outputs_smoke/` |
| `--fast` | 3 origins, 150 items/store, 10 epochs |
| `--only-eval` | Skip training and rebuild all reports from `preds/` |
| `--out-dir PATH` | Output folder (default `outputs_v3/`; on Colab, use a Drive path) |
| `--origins N`, `--items N`, `--epochs N` | Override the sample size or training length |
| `--seeds N` | Training seeds per TFT/XGBoost variant (default 3). Existing seeds are reused |
| `--variants v1 v2 …` | Run only a subset of the variants above |
| `--no-weather`, `--no-news` | Drop a signal group |
| `--gdelt [--gdelt-mode files\|bigquery]` | Add GDELT state-level event tone (large download) |
| `--fred-key KEY` | Use the FRED API instead of the keyless CSV endpoint |
| `--force` | Reuse an `--out-dir` written with a different configuration |

To change hyper-parameters, cost scenarios, quantiles or stores, edit `src/config.py`.
Every field is documented there.

---

## Outputs

`<out-dir>/paper_assets/` is ready to upload to Overleaf next to the paper:

| File | Content |
|---|---|
| `paper_numbers.tex` | One `\newcommand` per number quoted in the paper |
| `tab_main.tex` | Pooled accuracy, raw and calibrated coverage, reference-scenario inventory |
| `tab_origins.tex` | WMAPE at each origin |
| `tab_sig.tex` | Paired comparisons with clustered intervals and four p-values |
| `tab_cost.tex` | Lowest-cost model in each of the 16 scenarios |
| `tab_seeds.tex` | Seed stability: seed-averaged Δ, range over seeds, how many seeds agree in sign |
| `tab_audit.tex`, `tab_availability.tex` | Leakage audit, covariate-availability registry |
| `tab_events.tex`, `tab_india.tex` | Festival-window accuracy, Indian availability registry |
| `fig_origins.png`, `fig_calibration.png`, `fig_cost_ranks.png`, `fig_variable_importance.png` | Figures |

Also in `<out-dir>`:

- `run_manifest.json`: resolved config, origin dates, audits, package versions, runtime
- `config_fingerprint.json`: blocks resuming into a folder made with different settings
- `base_table.parquet`: the cached joined feature table
- `preds/<origin>_<variant>[_s<seed>].parquet`: every validation and test prediction
  (the base seed 42 has no suffix)
- `test_predictions_calibrated.parquet`: test predictions with conformal quantiles
- `table_*.csv`: CSV versions of every table, including `table_seed_stability.csv`
  (WMAPE per variant and seed) and `table_seed_pairs.csv` (each comparison per seed)
- `audit/`: item-selection audit, per-origin helper audits, per-variant feature lists
- `checkpoints/`, `logs/`: Lightning checkpoints and training logs

---

## Data sources

| Signal | Endpoint | Key? | TFT role |
|---|---|---|---|
| Sales, prices, events, SNAP | Kaggle M5 | Kaggle login | target / decoder |
| Observed weather (ERA5) | `archive-api.open-meteo.com/v1/archive` | no | encoder only |
| Weather climatology 1991–2010 | same | no | decoder |
| Public holidays | `date.nager.at/api/v3/PublicHolidays/{year}/US` | no | decoder |
| Economic Policy Uncertainty | FRED `USEPUINDXD` | optional | encoder, lag 1 d |
| Geopolitical Risk (daily) | Caldara–Iacoviello `data_gpr_daily_recent.xls` | no | encoder, lag 1 d |
| GDELT state event tone (opt-in `--gdelt`) | `data.gdeltproject.org/events/` | no | encoder, lag 1 d |
| Gasoline price, state unemployment | FRED `GASREGW`, `CAUR` `TXUR` `WIUR` | optional | encoder, lag 35 d |

Every response is cached under `data/cache/`. Archive that folder with your outputs
to fix the data vintage.

---

## What changed in V3

Mapped to the priority actions from the second review:

| Review action | What the code now does | Where |
|---|---|---|
| 1. Untouched forecast origins | Rolling-origin backtest: 4 non-overlapping 28-day test windows, 3 of them never evaluated before | `features.make_origins` |
| 1. Store/time-aware uncertainty | Store×origin cluster bootstrap (primary), store×origin×week bootstrap, cell sign test, Diebold–Mariano with Newey–West. The old per-series Wilcoxon is kept only for contrast | `evaluate.paired_stats` |
| 1. Train-only item selection | Items ranked on training days only. The audit reports how many series the V2 full-period ranking would have changed | `sources/m5.py`, `audit/selection.json` |
| 1. Train-only helper models | XGBoost elasticity and LSTM autoencoder refitted **per origin**, with an assertion that the last training date is ≤ the cut-off | `features.attach_helpers`, `table_leakage_audit_helpers.csv` |
| 1. No backward fills | Forward-fill only. Price gaps use the training-window median | `features._hygiene`, `m5._standardise` |
| 2. Matched weather variants | `tft_weather_oracle` differs from `tft_weather` **only** in weather's role, and `tft_full_oracle` likewise for `tft_full` | `models.VARIANT_GROUPS` |
| 2. Oracle as comparator | Docs, tables and generated prose call it an experimental comparator, never a ceiling | `evaluate.py` |
| 3. Recalibrated quantiles | One-sided split-conformal per quantile, by 7-day lead bucket, fitted on each origin's validation window | `evaluate.conformal_adjust` |
| 3. Cost sensitivity | 16 scenarios: shortage/holding ratio {1, 3, 9, 19} × (perishable, or durable with lead time {0, 3, 7}), with ranking stability and clustered cost-difference intervals | `evaluate.cost_grid` |
| 3. Planned-price availability | Audit of how often price changes inside test windows, plus `tft_full_price_unknown` with price moved to encoder-only | `features.price_audit` |

---

## Indian-market extensions

| Addition | What it does | Where |
|---|---|---|
| Festival-window evaluation | Accuracy on event days and the two days before. Reported separately around M5's moving religious festivals (Lent, Purim, Easter, Pesach, Ramadan, Eid, Chanukah), the M5 analogue of Diwali or Eid | `evaluate.festival_analysis`, `tab_events.tex` |
| India adapter | Representative metros for 9 states, central and state gazetted holidays, festival-drift and state-heterogeneity analysis, ERA5 weather and monthly India EPU fetchers | `src/india.py` |
| Indian availability registry | Sources and decoder/encoder roles for an Indian deployment, module by module, including the IMD monsoon long-range forecast as a seasonal decoder tier | `tab_india.tex` |
| Currency-free business deltas | Cost, stock and fill-rate differences in percent, so results translate to rupees under any linear cost scale | `paper_numbers.tex` |

The India adapter is specified and unit-tested offline (`tests/test_offline.py`)
but **not evaluated**, because item-level Indian sales data are not public. The CEDA
Agmarknet archive is the suggested public testbed. Confirm its CSV schema before
writing a loader.

---

## Reproducibility

- **One config.** Every setting is in `src/config.py`, and its resolved values are
  written to `run_manifest.json`.
- **Hyper-parameters set in advance**, never tuned on test windows.
- **Multiple seeds, not one fixed seed.** GPU training is not bit-reproducible, so a
  fixed seed alone does not make a rerun match. Each TFT variant and XGBoost is trained
  with seeds 42, 43, 44 (`n_seeds` in `src/config.py`). All tables use the
  seed-averaged quantiles. `tab_seeds.tex` shows how far each comparison moves between
  seeds and how many seeds agree on its sign. Treat an effect that flips sign across
  seeds as not established.
- **Resumable and guarded.** Completed `(origin, variant)` fits are skipped on
  restart. A config fingerprint refuses to mix results from different settings.
  Evaluation-only settings such as bootstrap reps or the cost grid can change
  without retraining.
- **Frozen data vintage.** Archive `data/cache/` with the outputs.

---

## Known limitations

- M5 is US grocery retail, so conclusions are restricted to that setting.
- Store locations are not public, so each state's weather is a metro average.
- With 3 stores × 4 origins the cluster bootstrap has only 12 clusters. Intervals
  are wide, and the smallest attainable p-value is limited by the number of
  clusters, not the number of series.
- EPU and GPR are both built from newspapers, so they are not fully independent
  sources for the corroboration gate.
