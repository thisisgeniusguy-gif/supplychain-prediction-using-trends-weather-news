"""
Central configuration for the multi-signal TFT demand-planning pipeline.

Everything that changes an experiment lives here, so a reviewer can reproduce
a run from (config + seed + data vintage) alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# --------------------------------------------------------------------------
# Representative cities per M5 state. M5 does not publish store addresses,
# so each state's weather is the unweighted mean of its largest metro areas.
# This is stated as an assumption in the paper (Section IV-A).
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
    out_dir: Path = Path("outputs")

    # ---------------- M5 sample ----------------
    stores: tuple[str, ...] = ("CA_1", "TX_1", "WI_1")   # one store per state
    items_per_store: int = 200                 # top-N items by total units (reduces intermittency)
    # GDELT 1.0 daily files start 2013-04-01; starting here gives every
    # news source full coverage over the modelling window.
    start_date: str = "2013-04-01"
    end_date: str = "2016-05-22"               # last day with sales in sales_train_evaluation.csv

    # ---------------- forecasting set-up ----------------
    prediction_length: int = 28                # M5 standard; set 90 for the long-horizon experiment
    encoder_length: int = 84                   # 12 weeks of history per window
    weather_forecast_days: int = 14            # tier-1 horizon in production (Open-Meteo gives up to 16)

    # Climatology is computed from years strictly BEFORE the modelling window,
    # so it can never contain information from the test period.
    climatology_years: tuple[int, int] = (1991, 2010)

    # News indices are compiled from the previous day's newspapers.
    # Lag every news-derived signal by this many days before it enters the model.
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

    # ---------------- TFT hyper-parameters ----------------
    hidden_size: int = 32
    attention_heads: int = 4
    dropout: float = 0.15
    hidden_continuous_size: int = 16
    learning_rate: float = 3e-3
    batch_size: int = 128
    max_epochs: int = 25
    limit_train_batches: int = 150             # batches per epoch (keeps a Colab T4 run < 15 min/variant)
    early_stop_patience: int = 4
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    seed: int = 42

    # ---------------- inventory simulation assumptions ----------------
    holding_cost_per_unit_day: float = 0.05    # $ per unit per day (assumed, stated in paper)
    stockout_cost_per_unit: float = 1.00       # $ per unit of unmet demand (assumed)

    # ---------------- ablation variants to run ----------------
    variants: tuple[str, ...] = (
        "seasonal_naive",
        "xgboost_direct",
        "tft_calendar",
        "tft_weather",
        "tft_weather_news",
        "tft_full",
        "tft_full_oracle_weather",
    )

    smoke_test: bool = False                   # synthetic data, no network, tiny model

    def __post_init__(self):
        for p in (self.cache_dir, self.out_dir):
            Path(p).mkdir(parents=True, exist_ok=True)

    @classmethod
    def smoke(cls) -> "Config":
        """Tiny offline configuration used to verify the pipeline end to end."""
        return cls(
            smoke_test=True, items_per_store=8, start_date="2014-01-01",
            encoder_length=42, prediction_length=28, hidden_size=8,
            attention_heads=1, hidden_continuous_size=8, batch_size=64,
            max_epochs=2, limit_train_batches=10, out_dir=Path("outputs_smoke"),
        )
