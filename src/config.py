"""
Central configuration for the multi-signal TFT demand-planning pipeline (V3).

Everything that changes an experiment lives here, so a reviewer can reproduce
a run from (config + seed + data vintage) alone. The resolved values of every
field, the origin dates and the package versions are written to
<out_dir>/run_manifest.json on every run (default: outputs_v3/).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


# --------------------------------------------------------------------------
# Representative cities per M5 state. M5 does not publish store addresses,
# so each state's weather is the unweighted mean of its largest metro areas.
# --------------------------------------------------------------------------
STATE_LOCATIONS: dict[str, list[tuple[str, float, float, str]]] = {
    #        name            lat       lon        timezone
    "CA": [("Los Angeles", 34.0522, -118.2437, "America/Los_Angeles"),
           ("San Francisco", 37.7749, -122.4194, "America/Los_Angeles"),
           ("San Diego", 32.7157, -117.1611, "America/Los_Angeles")],
    "TX": [("Houston", 29.7604, -95.3698, "America/Chicago"),
           ("Dallas", 32.7767, -96.7970, "America/Chicago"),
           ("San Antonio", 29.4241, -98.4936, "America/Chicago")],
    "WI": [("Milwaukee", 43.0389, -87.9065, "America/Chicago"),
           ("Madison", 43.0731, -89.4012, "America/Chicago")],
}


@dataclass
class Config:
    # ---------------- paths ----------------
    m5_dir: Path = Path("data/m5")              # Kaggle M5 files go here
    cache_dir: Path = Path("data/cache")        # every API response is cached here
    out_dir: Path = Path("outputs_v3")

    # ---------------- M5 sample ----------------
    stores: tuple[str, ...] = ("CA_1", "TX_1", "WI_1")   # one store per state
    # Top-N items per store, ranked on TRAINING days only (before the oldest
    # origin's training cut-off). V2 ranked on the full period -- a selection leak.
    items_per_store: int = 200
    # GDELT 1.0 daily files start 2013-04-01; starting here gives every
    # news source full coverage over the modelling window.
    start_date: str = "2013-04-01"
    end_date: str = "2016-05-22"               # last day with sales in sales_train_evaluation.csv

    # ---------------- forecasting set-up ----------------
    prediction_length: int = 28                # M5 standard horizon (H)
    encoder_length: int = 84                   # 12 weeks of history per window
    # Rolling-origin backtest: n_origins non-overlapping H-day test windows that
    # end at end_date. Origin k: train decoders <= origin-H, validation = the H
    # days before the origin, test = the H days after it. Expanding window.
    n_origins: int = 4
    weather_forecast_days: int = 14            # tier-1 horizon in production (Open-Meteo gives up to 16)

    # Climatology is computed from years strictly BEFORE the modelling window,
    # so it can never contain information from any test period.
    climatology_years: tuple[int, int] = (1991, 2010)

    # News indices are compiled from the previous day's newspapers.
    news_publication_lag_days: int = 1
    # Monthly macro releases arrive ~1 month late; lag accordingly.
    macro_publication_lag_days: int = 35

    # Corroboration gate: a news shock "fires" only if >= gate_min_sources
    # independent indices exceed gate_z_threshold (trailing z-score) on the same day.
    gate_z_threshold: float = 2.0
    gate_min_sources: int = 2
    gate_window_days: int = 90                 # trailing window for z-scores (no look-ahead)

    # ---------------- sources on/off ----------------
    use_weather: bool = True
    use_holidays: bool = True
    use_epu: bool = True        # FRED daily Economic Policy Uncertainty (news-based)
    use_gpr: bool = True        # Caldara-Iacoviello daily Geopolitical Risk (news-based)
    use_gdelt: bool = False     # GDELT 1.0 state-level event tone (large download; opt-in)
    gdelt_mode: str = "files"   # "files" (no account) or "bigquery" (needs GCP project)
    use_macro: bool = True      # FRED gasoline price + state unemployment (lagged)
    fred_api_key: str | None = None   # optional; keyless CSV endpoint is used otherwise

    # ---------------- TFT hyper-parameters (fixed a priori, not tuned on test) ----------------
    hidden_size: int = 32
    attention_heads: int = 4
    dropout: float = 0.15
    hidden_continuous_size: int = 16
    learning_rate: float = 3e-3
    batch_size: int = 128
    max_epochs: int = 15
    limit_train_batches: int = 150             # batches per epoch
    # Background workers that build TFT training batches while the GPU trains
    # (identical batches; only speed changes). 1 on a 2-core Colab, up to 4 elsewhere.
    num_workers: int = min(4, max(0, (os.cpu_count() or 1) - 1))
    early_stop_patience: int = 3
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    seed: int = 42
    # Training seeds per learned model (TFT variants and XGBoost): seed, seed+1, ...
    # GPU training is not bit-reproducible, so one fit per variant mixes the effect
    # of a feature group with initialisation noise. Reports use the seed-averaged
    # quantiles and add a seed-stability table. The base seed keeps the old file
    # names, so a single-seed run is reused and only the extra seeds are trained.
    n_seeds: int = 3

    # ---------------- evaluation ----------------
    bootstrap_reps: int = 2000                 # cluster bootstrap replicates
    conformal_bucket_days: int = 7             # lead buckets for split-conformal (1-7, 8-14, ...)
    dm_hac_lag: int = 7                        # Newey-West lag for the Diebold-Mariano test

    # Inventory cost-sensitivity grid. Under linear costs only the RATIO
    # shortage/holding changes the policy (critical ratio b/(b+h)), so the grid
    # varies the ratio, the replenishment lead time and carry-over.
    holding_cost_per_unit_day: float = 0.05    # $ per unit per day (scale only; ratio drives ranking)
    cost_ratios: tuple[float, ...] = (1.0, 3.0, 9.0, 19.0)   # critical ratios 0.50, 0.75, 0.90, 0.95
    lead_times: tuple[int, ...] = (0, 3, 7)    # days, for the durable (carry-over) system

    # ---------------- ablation variants ----------------
    # Matched pairs differ in exactly one thing:
    #   tft_calendar  vs tft_weather         -> weather group added
    #   tft_weather   vs tft_weather_oracle  -> weather role only (observed future weather in decoder)
    #   tft_weather   vs tft_weather_news    -> news/macro group added
    #   tft_weather_news vs tft_full         -> anomaly detector added
    #   tft_full      vs tft_full_oracle     -> weather role only
    #   tft_full      vs tft_full_price_unknown -> planned price moved to encoder-only
    variants: tuple[str, ...] = (
        "seasonal_naive",
        "xgboost_direct",
        "tft_calendar",
        "tft_weather",
        "tft_weather_oracle",
        "tft_weather_news",
        "tft_full",
        "tft_full_oracle",
        "tft_full_price_unknown",
    )

    smoke_test: bool = False                   # synthetic data, no network, tiny model

    def __post_init__(self):
        self.out_dir = Path(self.out_dir)
        self.cache_dir = Path(self.cache_dir)
        self.m5_dir = Path(self.m5_dir)
        for p in (self.cache_dir, self.out_dir):
            p.mkdir(parents=True, exist_ok=True)

    @classmethod
    def smoke(cls) -> "Config":
        """Tiny offline configuration used to verify the pipeline end to end."""
        return cls(
            smoke_test=True, items_per_store=8, start_date="2014-01-01",
            encoder_length=42, prediction_length=28, n_origins=3, hidden_size=8,
            attention_heads=1, hidden_continuous_size=8, batch_size=64,
            max_epochs=2, limit_train_batches=8, bootstrap_reps=300, num_workers=0, n_seeds=2,
            out_dir=Path("outputs_smoke"),
        )

    @classmethod
    def fast(cls) -> "Config":
        """Shorter real-data run (~3-4 h on a Colab T4 with 2 seeds) if time is tight."""
        return cls(n_origins=3, items_per_store=150, max_epochs=10, limit_train_batches=100,
                   n_seeds=2)
