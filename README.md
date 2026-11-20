# Multi-Signal TFT for Supply Chain Demand Planning

AMLBT project, Goa Institute of Management (PGDM BDA 2026–28), group 14A.

A Temporal Fusion Transformer (TFT) forecasts daily item-store demand on the
M5 (Walmart) dataset, enriched with weather, holidays, news-based uncertainty,
geopolitical risk, GDELT event tone and macro indicators — every one of them
pulled from a public web API and joined **without using information that would
not have existed at the forecast origin**.

## What runs

| Step | Module | Output |
|---|---|---|
| Fetch & cache signals | `src/sources/*` | `data/cache/` (re-runs are offline) |
| Master feature table | `src/features.py` | `master_feature_table.parquet` |
| Covariate availability | `features.availability_table()` | `table_feature_availability.{csv,tex}` |
| Helper models (train window only) | XGBoost weather elasticity, LSTM autoencoder | features `wx_mult_*`, `anomaly_*` |
| Ablation (7 models) | `src/models.py` | `preds_<variant>.csv` |
| Evaluation | `src/evaluate.py` | `table_ablation.{csv,tex}`, `table_by_lead.csv`, figures |
| Reproducibility | `run_pipeline.py` | `run_manifest.json` (config, split dates, package versions) |

## Data sources

| Signal | API | Key? | Coverage | TFT role |
|---|---|---|---|---|
| Sales, prices, events, SNAP | Kaggle M5 | Kaggle login | 2011–2016 | target / known |
| Observed weather (ERA5) | `archive-api.open-meteo.com/v1/archive` | no | 1940– | **encoder only** |
| Weather climatology | same, years 1991–2010 | no | pre-sample | known (all leads) |
| Live 16-day forecast | `api.open-meteo.com/v1/forecast` | no | live | production inference |
| Archived forecasts | `historical-forecast-api.open-meteo.com` | no | 2021/22– | true tier-1 backtest (post-2022 data) |
| Public holidays | `date.nager.at/api/v3/PublicHolidays/{year}/{cc}` | no | — | known |
| Economic Policy Uncertainty | FRED `USEPUINDXD` (daily) | optional | 1985– | encoder only, lag 1 day |
| Geopolitical Risk (daily) | matteoiacoviello.com `data_gpr_daily_recent.xls` | no | 1985– | encoder only, lag 1 day |
| GDELT state-level event tone | `data.gdeltproject.org/events/YYYYMMDD.export.CSV.zip` or BigQuery | no / GCP | 2013-04– | encoder only, lag 1 day |
| Gasoline price, state unemployment | FRED `GASREGW`, `CAUR` `TXUR` `WIUR` | optional | — | encoder only, lag 35 days |

Open-Meteo data are CC BY 4.0 and free for non-commercial use (10,000 calls/day).
Cite GDELT, Baker-Bloom-Davis (EPU) and Caldara-Iacoviello (GPR) when using their data.

## How the 90-day horizon is handled (Review-1 item 2)

At a forecast origin *t*, the decoder (days *t+1 … t+H*) may only see
covariates that a planner actually has on day *t*:

* **Known for every lead:** calendar, planned price, SNAP, holidays, and
  **weather climatology** (day-of-year means from 1991–2010, i.e. before the
  data window, so it cannot leak test information). The XGBoost weather
  multiplier is also scored on climatology for the decoder.
* **Encoder only:** observed weather and anomalies, all news / geopolitical /
  macro indices (shifted by their publication lag), the anomaly score, and
  sales history.
* **Oracle upper bound:** `tft_full_oracle_weather` feeds *observed* future
  weather to the decoder. It is reported only to bound the value of a perfect
  forecast — the gap between it and `tft_full` is the most a real 14-day
  forecast could add.
* **Production two-tier:** `weather.decoder_weather_for_origin()` uses the
  issued Open-Meteo forecast for leads 1–14 and climatology beyond, with a
  `weather_tier` flag. A leakage-free backtest of that design needs archived
  forecasts, which exist only from 2021/22 — so it applies to the Indian
  deployment data, not to M5.

## Run it

**Google Colab (recommended, GPU runtime):** open `notebooks/colab_run.ipynb` and run all cells.

In Colab, add the Kaggle API token as a Colab Secret named `KAGGLE_API_TOKEN`
(open the key icon in the left sidebar, enable notebook access). The notebook
reads the secret as an environment variable and does not embed or upload the
token.

**Locally:**
```bash
pip install -r requirements.txt
# Set KAGGLE_API_TOKEN, or place kaggle.json in ~/.kaggle/
export KAGGLE_API_TOKEN="<your Kaggle API token>"  # macOS/Linux
# Windows PowerShell: [Environment]::SetEnvironmentVariable("KAGGLE_API_TOKEN", "<your Kaggle API token>", "User")
# 1. accept the M5 rules: https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules
# 2. the pipeline downloads sales_train_evaluation.csv, calendar.csv, and sell_prices.csv
# 3. check the pipeline offline in ~2 minutes (synthetic data)
python run_pipeline.py --smoke-test
# 4. full run (28-day horizon, 600 series, 7 models)
python run_pipeline.py
# 90-day horizon + GDELT state-level news
python run_pipeline.py --horizon 90 --gdelt
```

Useful flags: `--items 100` (faster), `--epochs 10`, `--variants tft_calendar tft_full`,
`--fred-key <key>`, `--no-news`, `--gdelt-mode bigquery`.

## Evaluation

* Chronological split, one forecast origin per series: train decoders end at
  `max − 2H`, validation (early stopping) covers the next *H* days, test the final *H* days.
* Metrics: WMAPE (primary), MAPE on non-zero days, RMSE, MAE, bias, P10–P90
  coverage, mean pinball loss — overall and by lead bucket (1–14, 15–28, 29–90).
* Significance: Wilcoxon signed-rank test on per-series MAE vs. `tft_calendar`.
* Inventory (stated assumptions): stock to the P90 forecast each day, zero lead
  time, no carry-over; holding $0.05/unit/day, stockout $1.00/unit. Reports fill rate,
  excess units and cost.
* Corroboration gate: reports how many single-source alert days the two-source
  rule suppresses (`corroboration_gate_stats.csv`).

## Repository layout

```
run_pipeline.py            entry point / CLI
src/config.py              every experiment setting in one place
src/features.py            master table + feature registry (known vs encoder-only)
src/models.py              TFT variants, seasonal naive, XGBoost quantile baseline
src/evaluate.py            metrics, Wilcoxon test, inventory sim, LaTeX tables, figures
src/sources/               one client per API, all cached and retrying
notebooks/colab_run.ipynb  one-click Colab run
```

## Limitations

* M5 is a US retailer; conclusions are restricted to that validation setting.
* Store locations are not public, so state weather is an average of 2–3 metro areas.
* EPU and GPR both rely on major newspapers, so they are not fully independent sources
  for the corroboration gate; GDELT is the most independent third source.
* GPR and EPU values can be revised after first publication; the cached vintage is the one used.
* Top-N items per store were selected to reduce intermittency; slow movers are out of scope.
