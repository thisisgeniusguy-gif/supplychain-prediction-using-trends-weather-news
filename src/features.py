"""Build the feature tables: one row per (item-store series, date).

V3 structure
  build_base_table()  -> sales + external signals + calendar/history features +
                         corroboration gate. Nothing in it is fitted to data.
  make_origins()      -> the rolling, non-overlapping forecast origins.
  attach_helpers()    -> per-origin XGBoost weather elasticity and LSTM anomaly
                         features, fitted on that origin's training window only,
                         with an audit record of the latest date each one saw.

Every feature is registered in FEATURE_REGISTRY with:
  - the source it comes from
  - whether TFT may see it in the DECODER (known) or ENCODER only (unknown)
  - the availability rule that justifies that choice

`availability_table()` turns this registry into the table reviewers asked for
("which inputs are known at each forecast origin over all forecast days").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .sources import holidays_events, m5, news_signals, weather

# --------------------------------------------------------------------------
# Feature registry  ->  (group, role, source, availability rule)
# role: "known" = decoder + encoder,  "unknown" = encoder only
# --------------------------------------------------------------------------
FEATURE_REGISTRY: dict[str, tuple[str, str, str, str]] = {
    # calendar / planned commercial inputs
    "dow": ("calendar", "known", "calendar", "deterministic"),
    "dom": ("calendar", "known", "calendar", "deterministic"),
    "month": ("calendar", "known", "calendar", "deterministic"),
    "weekofyear": ("calendar", "known", "calendar", "deterministic"),
    "is_weekend": ("calendar", "known", "calendar", "deterministic"),
    "days_to_month_end": ("calendar", "known", "calendar", "deterministic (pay-cycle proxy)"),
    "snap": ("calendar", "known", "M5 calendar", "SNAP schedule published in advance"),
    "log_price": ("calendar", "known", "M5 sell_prices", "planned shelf price, set before the week"),
    "price_rel_28": ("calendar", "known", "M5 sell_prices", "planned price vs trailing 28-day mean"),
    "is_holiday": ("calendar", "known", "Nager.Date API", "holiday calendar published years ahead"),
    "days_to_holiday": ("calendar", "known", "Nager.Date API", "holiday calendar published years ahead"),
    "days_since_holiday": ("calendar", "known", "Nager.Date API", "holiday calendar published years ahead"),
    # history (target-derived)
    "roll_mean_7": ("history", "unknown", "M5 sales", "computed from sales up to origin"),
    "roll_mean_28": ("history", "unknown", "M5 sales", "computed from sales up to origin"),
    "roll_std_28": ("history", "unknown", "M5 sales", "computed from sales up to origin"),
    # weather: climatology is known at every lead; observations are not
    "clim_tmean": ("weather", "known", "Open-Meteo ERA5 1991-2010", "pre-sample day-of-year mean"),
    "clim_tmax": ("weather", "known", "Open-Meteo ERA5 1991-2010", "pre-sample day-of-year mean"),
    "clim_precip": ("weather", "known", "Open-Meteo ERA5 1991-2010", "pre-sample day-of-year mean"),
    "wx_mult_clim": ("weather", "known", "XGBoost elasticity on climatology", "model fit on train window; climatology inputs"),
    "wx_obs_tmean": ("weather", "unknown", "Open-Meteo ERA5", "observed; known only up to origin"),
    "wx_obs_tmax": ("weather", "unknown", "Open-Meteo ERA5", "observed; known only up to origin"),
    "wx_obs_precip": ("weather", "unknown", "Open-Meteo ERA5", "observed; known only up to origin"),
    "wx_obs_snow": ("weather", "unknown", "Open-Meteo ERA5", "observed; known only up to origin"),
    "anom_tmean": ("weather", "unknown", "obs - climatology", "observed; known only up to origin"),
    "anom_tmax": ("weather", "unknown", "obs - climatology", "observed; known only up to origin"),
    "anom_precip": ("weather", "unknown", "obs - climatology", "observed; known only up to origin"),
    "heatwave_flag": ("weather", "unknown", "obs - climatology", "observed; known only up to origin"),
    "coldsnap_flag": ("weather", "unknown", "obs - climatology", "observed; known only up to origin"),
    "heavy_rain_flag": ("weather", "unknown", "Open-Meteo ERA5", "observed; known only up to origin"),
    "wx_mult_obs": ("weather", "unknown", "XGBoost elasticity on observed wx", "observed; known only up to origin"),
    # news / geopolitics (lagged by publication delay)
    "epu_log": ("news", "unknown", "FRED USEPUINDXD", "lagged 1 day (published next morning)"),
    "epu_z": ("news", "unknown", "FRED USEPUINDXD", "trailing 90-day z, lagged 1 day"),
    "gpr_log": ("news", "unknown", "Caldara-Iacoviello daily GPR", "lagged 1 day"),
    "gpr_z": ("news", "unknown", "Caldara-Iacoviello daily GPR", "trailing 90-day z, lagged 1 day"),
    "gdelt_tone_z": ("news", "unknown", "GDELT 1.0 events (state)", "trailing 90-day z, lagged 1 day"),
    "gdelt_events_z": ("news", "unknown", "GDELT 1.0 events (state)", "trailing 90-day z, lagged 1 day"),
    "news_sources_firing": ("news", "unknown", "corroboration gate", "derived from lagged z-scores"),
    "news_gate": ("news", "unknown", "corroboration gate", "derived from lagged z-scores"),
    "news_gate_severity": ("news", "unknown", "corroboration gate", "derived from lagged z-scores"),
    # macro (lagged by release delay)
    "gas_price": ("news", "unknown", "FRED GASREGW (weekly)", "lagged 35 days for release delay"),
    "unemp_rate": ("news", "unknown", "FRED {CA,TX,WI}UR (monthly)", "lagged 35 days for release delay"),
    # anomaly detector
    "anomaly_score": ("anomaly", "unknown", "LSTM autoencoder (store x dept)", "causal window ending at t"),
    "anomaly_flag": ("anomaly", "unknown", "LSTM autoencoder (store x dept)", "causal window ending at t"),
}

KNOWN_CATEGORICALS = ["event_name_1", "event_type_1"]
STATIC_CATEGORICALS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def availability_table() -> pd.DataFrame:
    rows = [{"feature": f, "group": g, "tft_role": r, "source": s, "availability_rule": a,
             "lead_1_14": "yes" if r == "known" else "no (encoder only)",
             "lead_15_90": "yes" if r == "known" else "no (encoder only)"}
            for f, (g, r, s, a) in FEATURE_REGISTRY.items()]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# External signals per (state, date)
# --------------------------------------------------------------------------
def _external_real(cfg: Config, states: list[str], dates: pd.DatetimeIndex) -> pd.DataFrame:
    start, end = str(dates.min().date()), str(dates.max().date())
    # pull ~1 extra year before start so trailing z-scores are warm at the first date
    warm = str((dates.min() - pd.Timedelta(days=400)).date())
    grid = pd.MultiIndex.from_product([states, dates], names=["state_id", "date"]).to_frame(index=False)

    if cfg.use_weather:
        print("  [weather] Open-Meteo archive (observed) + climatology", cfg.climatology_years)
        obs = weather.fetch_observed(warm, end, cfg.cache_dir)
        clim = weather.build_climatology(cfg.climatology_years, cfg.cache_dir)
        grid = grid.merge(weather.weather_features(obs, clim), on=["state_id", "date"], how="left")

    if cfg.use_holidays:
        print("  [holidays] Nager.Date")
        hol = holidays_events.fetch_holidays(range(dates.min().year - 1, dates.max().year + 2),
                                             states, cfg.cache_dir)
        grid = grid.merge(holidays_events.holiday_features(dates, states, hol),
                          on=["state_id", "date"], how="left")

    lag = cfg.news_publication_lag_days
    national = pd.DataFrame({"date": pd.date_range(warm, end, freq="D")})
    if cfg.use_epu:
        print("  [news] FRED USEPUINDXD (EPU)")
        national = national.merge(news_signals.fetch_epu(warm, end, cfg.cache_dir, cfg.fred_api_key),
                                  on="date", how="left")
    if cfg.use_gpr:
        print("  [news] Caldara-Iacoviello daily GPR")
        national = national.merge(news_signals.fetch_gpr(cfg.cache_dir)[["date", "gpr"]],
                                  on="date", how="left")
    if cfg.use_macro:
        print("  [macro] FRED GASREGW")
        gas = news_signals.fetch_fred("GASREGW", warm, end, cfg.cache_dir, cfg.fred_api_key)
        gas["date"] = gas["date"] + pd.Timedelta(days=cfg.macro_publication_lag_days)
        national = pd.merge_asof(national.sort_values("date"), gas.sort_values("date")
                                 .rename(columns={"GASREGW": "gas_price"}), on="date")

    national = national.sort_values("date").set_index("date")
    for c in ("epu", "gpr"):
        if c in national:
            national[c] = national[c].ffill().shift(lag)            # publication lag
            national[f"{c}_log"] = np.log1p(national[c])
            national[f"{c}_z"] = news_signals.trailing_z(national[f"{c}_log"], cfg.gate_window_days)
    grid = grid.merge(national.drop(columns=[c for c in ("epu", "gpr") if c in national])
                      .reset_index(), on="date", how="left")

    if cfg.use_gdelt:
        print("  [news] GDELT 1.0 state-level events (", cfg.gdelt_mode, ")")
        g = news_signals.fetch_gdelt_state(warm, end, states, cfg.cache_dir, cfg.gdelt_mode)
        parts = []
        for s, gs in g.groupby("state_id"):
            gs = gs.set_index("date").reindex(pd.date_range(warm, end, freq="D"))
            gs = gs.shift(lag)
            gs["gdelt_tone_z"] = -news_signals.trailing_z(gs["gdelt_tone"].ffill(), cfg.gate_window_days)
            gs["gdelt_events_z"] = news_signals.trailing_z(np.log1p(gs["gdelt_events"].fillna(0)),
                                                           cfg.gate_window_days)
            gs["state_id"] = s
            parts.append(gs[["state_id", "gdelt_tone_z", "gdelt_events_z"]]
                         .rename_axis("date").reset_index())
        grid = grid.merge(pd.concat(parts), on=["state_id", "date"], how="left")

    if cfg.use_macro:
        print("  [macro] FRED state unemployment")
        parts = []
        for s in states:
            u = news_signals.fetch_fred(f"{s}UR", warm, end, cfg.cache_dir, cfg.fred_api_key)
            u["date"] = u["date"] + pd.Timedelta(days=cfg.macro_publication_lag_days)
            u = pd.merge_asof(pd.DataFrame({"date": dates}), u.sort_values("date"), on="date")
            parts.append(u.rename(columns={f"{s}UR": "unemp_rate"}).assign(state_id=s))
        grid = grid.merge(pd.concat(parts), on=["state_id", "date"], how="left")

    return grid


def _external_synthetic(cfg: Config, states: list[str], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Offline stand-in with the same columns as _external_real (smoke tests only)."""
    rng = np.random.default_rng(cfg.seed)
    grid = pd.MultiIndex.from_product([states, dates], names=["state_id", "date"]).to_frame(index=False)
    doy = grid["date"].dt.dayofyear
    base = grid["state_id"].map({"CA": 18, "TX": 21, "WI": 8}).astype(float)
    grid["clim_tmean"] = base + 10 * np.sin(2 * np.pi * (doy - 110) / 365)
    grid["clim_tmax"] = grid["clim_tmean"] + 6
    grid["clim_precip"] = 2 + np.cos(2 * np.pi * doy / 365)
    grid["anom_tmean"] = rng.normal(0, 3, len(grid))
    grid["anom_tmax"] = grid["anom_tmean"] + rng.normal(0, 1, len(grid))
    grid["anom_precip"] = rng.exponential(2, len(grid)) - 2
    grid["wx_obs_tmean"] = grid["clim_tmean"] + grid["anom_tmean"]
    grid["wx_obs_tmax"] = grid["clim_tmax"] + grid["anom_tmax"]
    grid["wx_obs_precip"] = (grid["clim_precip"] + grid["anom_precip"]).clip(lower=0)
    grid["wx_obs_snow"] = np.where(grid["wx_obs_tmean"] < 0, grid["wx_obs_precip"] * 0.5, 0)
    grid["heatwave_flag"] = (grid["anom_tmax"] > 5).astype(int)
    grid["coldsnap_flag"] = (grid["anom_tmean"] < -5).astype(int)
    grid["heavy_rain_flag"] = (grid["wx_obs_precip"] > 20).astype(int)
    grid["is_holiday"] = ((grid["date"].dt.month == 7) & (grid["date"].dt.day == 4)).astype(int)
    grid["days_to_holiday"] = rng.integers(0, 30, len(grid))
    grid["days_since_holiday"] = rng.integers(0, 30, len(grid))
    nat = pd.DataFrame({"date": dates})
    nat["epu_log"] = np.log1p(np.abs(rng.normal(100, 40, len(nat))))
    nat["gpr_log"] = np.log1p(np.abs(rng.normal(100, 30, len(nat))))
    for c in ("epu", "gpr"):
        nat[f"{c}_z"] = news_signals.trailing_z(nat[f"{c}_log"], cfg.gate_window_days)
    nat["gas_price"] = 3 + 0.3 * np.sin(np.arange(len(nat)) / 60)
    grid = grid.merge(nat, on="date")
    grid["unemp_rate"] = 5.5
    return grid


# --------------------------------------------------------------------------
# Derived models (fit on the training window ONLY) -- each returns an audit dict
# --------------------------------------------------------------------------
def _weather_multiplier(df: pd.DataFrame, train_end: pd.Timestamp, seed: int
                        ) -> tuple[pd.DataFrame, dict]:
    """XGBoost weather elasticity: predicts the log-ratio of state x category demand
    to its own trailing 28-day mean from weather + calendar. Fit on the training
    window only, then scored twice: with observed weather (encoder feature) and with
    anomalies set to zero (climatology-consistent decoder feature)."""
    from xgboost import XGBRegressor

    agg = (df.groupby(["state_id", "cat_id", "date"], as_index=False)
             .agg(sales=("sales", "sum")))
    agg = agg.sort_values(["state_id", "cat_id", "date"])
    agg["base"] = agg.groupby(["state_id", "cat_id"])["sales"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=7).mean())
    agg["y"] = np.log1p(agg["sales"]) - np.log1p(agg["base"])
    wx_cols = ["clim_tmean", "clim_tmax", "clim_precip", "anom_tmean", "anom_tmax",
               "anom_precip", "heatwave_flag", "coldsnap_flag"]
    ext = df[["state_id", "date"] + [c for c in wx_cols if c in df]].drop_duplicates(["state_id", "date"])
    agg = agg.merge(ext, on=["state_id", "date"], how="left")
    agg["dow"] = agg["date"].dt.dayofweek
    agg["month"] = agg["date"].dt.month
    agg["cat_code"] = agg["cat_id"].astype("category").cat.codes
    agg["state_code"] = agg["state_id"].astype("category").cat.codes
    X_cols = [c for c in wx_cols if c in agg] + ["dow", "month", "cat_code", "state_code"]

    train = agg[(agg["date"] <= train_end) & agg["y"].notna()]
    model = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, random_state=seed, n_jobs=-1)
    model.fit(train[X_cols].fillna(0), train["y"])

    agg["wx_mult_obs"] = model.predict(agg[X_cols].fillna(0))
    clim_X = agg[X_cols].copy()
    for c in ("anom_tmean", "anom_tmax", "anom_precip", "heatwave_flag", "coldsnap_flag"):
        if c in clim_X:
            clim_X[c] = 0.0
    agg["wx_mult_clim"] = model.predict(clim_X.fillna(0))
    audit = {"xgb_elasticity_last_training_date": str(train["date"].max().date()),
             "xgb_elasticity_training_rows": int(len(train))}
    return agg[["state_id", "cat_id", "date", "wx_mult_obs", "wx_mult_clim"]], audit


def _lstm_anomaly(df: pd.DataFrame, train_end: pd.Timestamp, seed: int,
                  window: int = 28, epochs: int = 12) -> tuple[pd.DataFrame, dict]:
    """Causal LSTM autoencoder on store x dept daily log-sales.

    For each day t the model reconstructs the window [t-27, t]; the error at the
    last position is the anomaly score (no future data used). Scaling statistics,
    training windows and the error standardisation all use the training window only.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    agg = (df.groupby(["store_id", "dept_id", "date"], as_index=False)["sales"].sum()
             .sort_values(["store_id", "dept_id", "date"]).reset_index(drop=True))
    agg["ls"] = np.log1p(agg["sales"])

    class AE(nn.Module):
        def __init__(self, h=16):
            super().__init__()
            self.enc = nn.LSTM(1, h, batch_first=True)
            self.dec = nn.LSTM(h, h, batch_first=True)
            self.out = nn.Linear(h, 1)

        def forward(self, x):
            _, (hN, _) = self.enc(x)
            z = hN[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
            y, _ = self.dec(z)
            return self.out(y)

    series, windows, last_window_end = {}, [], pd.Timestamp.min
    for key, g in agg.groupby(["store_id", "dept_id"]):
        v = g["ls"].to_numpy(dtype=np.float32)
        d = g["date"].to_numpy()
        tr_mask = d <= np.datetime64(train_end)
        mu, sd = v[tr_mask].mean(), v[tr_mask].std() + 1e-6      # train-window scaling only
        z = (v - mu) / sd
        series[key] = (g.index.to_numpy(), d, z)
        n_train = int(tr_mask.sum())
        for i in range(window, n_train + 1, 3):
            windows.append(z[i - window:i])
            last_window_end = max(last_window_end, pd.Timestamp(d[i - 1]))
    X = torch.tensor(np.stack(windows))[..., None]
    model = AE()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for b in range(0, len(X), 256):
            xb = X[perm[b:b + 256]]
            loss = ((model(xb) - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()

    agg["anomaly_score"] = 0.0
    model.eval()
    with torch.no_grad():
        for key, (idx, dates, z) in series.items():
            W = np.stack([z[i - window + 1:i + 1] if i >= window - 1
                          else np.pad(z[:i + 1], (window - i - 1, 0), mode="edge")
                          for i in range(len(z))])
            Wt = torch.tensor(W, dtype=torch.float32)[..., None]
            err = ((model(Wt) - Wt)[:, -1, 0] ** 2).numpy()
            tr = dates <= np.datetime64(train_end)
            agg.loc[idx, "anomaly_score"] = (err - err[tr].mean()) / (err[tr].std() + 1e-6)
    agg["anomaly_flag"] = (agg["anomaly_score"] > 3).astype(int)
    audit = {"lstm_last_training_window_end": str(last_window_end.date()),
             "lstm_training_windows": int(len(X)),
             "lstm_scaling_and_error_stats_until": str(pd.Timestamp(train_end).date())}
    return agg[["store_id", "dept_id", "date", "anomaly_score", "anomaly_flag"]], audit


def _hygiene(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """TFT does not accept NaN. Forward-fill within series, then zero.
    No backward fill: V2 used ffill().bfill(), which could pull later values
    into earlier rows. Remaining NaNs are only warm-up rows at series starts."""
    cols = [c for c in cols if c in df]
    df[cols] = df[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    df[cols] = df.groupby("id")[cols].ffill().fillna(0.0)
    return df


# --------------------------------------------------------------------------
# Base table, origins, per-origin helpers
# --------------------------------------------------------------------------
def build_base_table(cfg: Config) -> tuple[pd.DataFrame, list[dict], dict]:
    print("[1/3] Loading sales (item selection on training days only)")
    sales, sel_audit = m5.synthetic_m5(cfg) if cfg.smoke_test else m5.load_m5(cfg)
    print(f"  selected {sel_audit['items_selected']} series; "
          f"{sel_audit['items_changed_by_fix']} differ from a full-period ranking")
    dates = pd.DatetimeIndex(sorted(sales["date"].unique()))
    states = sorted(sales["state_id"].unique())

    print("[2/3] Fetching external signals")
    ext = (_external_synthetic if cfg.smoke_test else _external_real)(cfg, states, dates)
    df = sales.merge(ext, on=["state_id", "date"], how="left")

    print("[3/3] Engineering features")
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    df["time_idx"] = (df["date"] - df["date"].min()).dt.days.astype(int)
    df["dow"] = df["date"].dt.dayofweek
    df["dom"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["days_to_month_end"] = df["date"].dt.days_in_month - df["dom"]
    df["log_price"] = np.log(df["sell_price"])
    df["price_rel_28"] = df["sell_price"] / df.groupby("id")["sell_price"].transform(
        lambda s: s.rolling(28, min_periods=1).mean()) - 1
    g = df.groupby("id")["sales"]
    df["roll_mean_7"] = g.transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["roll_mean_28"] = g.transform(lambda s: s.rolling(28, min_periods=1).mean())
    df["roll_std_28"] = g.transform(lambda s: s.rolling(28, min_periods=2).std())

    z_cols = [c for c in ("epu_z", "gpr_z", "gdelt_tone_z") if c in df]
    if z_cols:
        gate = news_signals.corroboration_gate(df[z_cols].fillna(0), cfg.gate_z_threshold,
                                               cfg.gate_min_sources)
        df = pd.concat([df, gate], axis=1)

    df = _hygiene(df, list(FEATURE_REGISTRY))
    for c in STATIC_CATEGORICALS + KNOWN_CATEGORICALS + ["id"]:
        df[c] = df[c].astype(str)
    df["sales"] = df["sales"].astype(float)
    return df, make_origins(df, cfg), sel_audit


def make_origins(df: pd.DataFrame, cfg: Config) -> list[dict]:
    """Non-overlapping H-day test windows ending at the last date, oldest first.

    For each origin: training decoders end at train_cut, validation decoder is
    (train_cut, val_cut], test decoder is (val_cut, test_end]. val_cut is the
    forecast origin -- the last day whose sales are observed.
    """
    H, max_idx, d0 = cfg.prediction_length, int(df["time_idx"].max()), df["date"].min()
    day = lambda i: (d0 + pd.Timedelta(days=int(i))).date()
    out = []
    for k in range(cfg.n_origins):
        val_cut = max_idx - (k + 1) * H
        o = {"train_cut": val_cut - H, "val_cut": val_cut, "test_end": val_cut + H,
             "previously_evaluated": k == 0}
        o.update({"train_end_date": pd.Timestamp(day(o["train_cut"])),
                  "origin_date": str(day(val_cut)),
                  "val_window": f"{day(o['train_cut'] + 1)} to {day(val_cut)}",
                  "test_window": f"{day(val_cut + 1)} to {day(o['test_end'])}"})
        out.append(o)
    out = out[::-1]
    for i, o in enumerate(out, start=1):
        o["k"] = i
        o["name"] = f"O{i}"
    return out


HELPER_COLS = ["wx_mult_obs", "wx_mult_clim", "anomaly_score", "anomaly_flag"]


def attach_helpers(base: pd.DataFrame, o: dict, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Fit both helper models on this origin's training window and attach their features."""
    train_end = o["train_end_date"]
    df = base.drop(columns=[c for c in HELPER_COLS if c in base]).copy()
    audit = {"origin": o["name"], "train_end": str(train_end.date()),
             "origin_date": o["origin_date"], "val_window": o["val_window"],
             "test_window": o["test_window"]}
    if {"anom_tmean", "clim_tmean"} <= set(df.columns):
        wx, a = _weather_multiplier(df, train_end, cfg.seed)
        df = df.merge(wx, on=["state_id", "cat_id", "date"], how="left"); audit.update(a)
    an, a = _lstm_anomaly(df, train_end, cfg.seed)
    df = df.merge(an, on=["store_id", "dept_id", "date"], how="left"); audit.update(a)
    df = _hygiene(df, HELPER_COLS)
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    # hard checks: no helper model may have seen a date after this origin's train cut
    for key in ("xgb_elasticity_last_training_date", "lstm_last_training_window_end",
                "lstm_scaling_and_error_stats_until"):
        if key in audit:
            assert pd.Timestamp(audit[key]) <= train_end, f"leak: {key}={audit[key]} > {train_end}"
    audit["helper_checks"] = "pass"
    return df, audit


def price_audit(base: pd.DataFrame, origins: list[dict]) -> pd.DataFrame:
    """How often does the planned price inside a test window differ from the
    price observed at the forecast origin? Measures what 'price known' assumes."""
    rows = []
    for o in origins:
        p0 = base.loc[base["time_idx"] == o["val_cut"]].set_index("id")["sell_price"]
        te = base[(base["time_idx"] > o["val_cut"]) & (base["time_idx"] <= o["test_end"])]
        ref = te["id"].map(p0).to_numpy()
        cur = te["sell_price"].to_numpy()
        changed = ~np.isclose(cur, ref, rtol=1e-6, atol=1e-6)
        per_series = pd.Series(changed, index=te.index).groupby(te["id"].to_numpy()).any()
        rows.append({"origin": o["name"], "test_window": o["test_window"],
                     "item_days_price_changed_pct": 100 * changed.mean(),
                     "series_with_any_change_pct": 100 * per_series.mean(),
                     "mean_abs_log_change": float(np.mean(np.abs(np.log(cur / ref))))})
    return pd.DataFrame(rows)
