"""Weather from Open-Meteo (free, no API key, CC BY 4.0).

Three products are used, each for a different forecast-origin role:

  Historical Weather API  archive-api.open-meteo.com/v1/archive
      ERA5 reanalysis from 1940. Gives (a) OBSERVED daily weather for the
      modelling window and (b) the CLIMATOLOGY years (1991-2010) that precede it.

  Weather Forecast API    api.open-meteo.com/v1/forecast
      Live forecast up to 16 days ahead. Used only at production inference.

  Historical Forecast API historical-forecast-api.open-meteo.com/v1/forecast
      Archived forecasts as issued, from 2021/2022 onward. Allows a true
      leakage-free "tier-1" weather backtest for post-2022 data (e.g. the Indian
      deployment). Not usable for M5 (2011-2016), which predates the archive.

How weather enters the TFT without future information (answers Review-1 item 2):

  weather_obs_*   observed weather            -> time_varying_UNKNOWN (encoder only)
  weather_anom_*  observed minus climatology  -> time_varying_UNKNOWN (encoder only)
  clim_*          day-of-year climatology     -> time_varying_KNOWN   (all 90 days)

Climatology is a deterministic function of calendar date and pre-sample years,
so it is legitimately "known" at every lead time. The oracle variant that puts
observed weather into the decoder is reported only as an upper bound on the
value of a perfect weather forecast.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import STATE_LOCATIONS
from .http import get_json

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
]
# Short names used inside the feature table
RENAME = {
    "temperature_2m_max": "tmax",
    "temperature_2m_min": "tmin",
    "temperature_2m_mean": "tmean",
    "precipitation_sum": "precip",
    "snowfall_sum": "snow",
    "wind_speed_10m_max": "wind",
}


def _fetch_city(url: str, lat: float, lon: float, tz: str, start: str, end: str,
                cache_dir: Path) -> pd.DataFrame:
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "daily": ",".join(DAILY_VARS),
        "timezone": tz,               # required whenever daily variables are requested
    }
    js = get_json(url, cache_dir, params)
    daily = js["daily"]
    df = pd.DataFrame(daily).rename(columns={"time": "date", **RENAME})
    df["date"] = pd.to_datetime(df["date"])
    return df


def _state_mean(frames: list[pd.DataFrame]) -> pd.DataFrame:
    stacked = pd.concat(frames)
    return stacked.groupby("date", as_index=False).mean(numeric_only=True)


def fetch_observed(start: str, end: str, cache_dir: Path) -> pd.DataFrame:
    """Daily ERA5 weather per M5 state, averaged over representative cities."""
    out = []
    for state, cities in STATE_LOCATIONS.items():
        frames = [_fetch_city(ARCHIVE_URL, lat, lon, tz, start, end, cache_dir)
                  for _, lat, lon, tz in cities]
        s = _state_mean(frames)
        s["state_id"] = state
        out.append(s)
    return pd.concat(out, ignore_index=True)


def build_climatology(years: tuple[int, int], cache_dir: Path,
                      smooth_days: int = 15) -> pd.DataFrame:
    """Day-of-year climatology per state from PRE-SAMPLE years only.

    A circular rolling mean (default 15 days) removes day-to-day noise so the
    known-future covariate is a smooth seasonal curve, not a memorised year.
    """
    start, end = f"{years[0]}-01-01", f"{years[1]}-12-31"
    hist = fetch_observed(start, end, cache_dir)
    hist["doy"] = hist["date"].dt.dayofyear.clip(upper=365)   # fold Feb-29 into day 365
    cols = list(RENAME.values())
    clim = hist.groupby(["state_id", "doy"])[cols].mean().reset_index()

    smoothed = []
    for state, g in clim.groupby("state_id"):
        g = g.sort_values("doy").reset_index(drop=True)
        # pad circularly so Dec/Jan smooth into each other
        pad = smooth_days
        padded = pd.concat([g.tail(pad), g, g.head(pad)])
        rolled = padded[cols].rolling(smooth_days, center=True, min_periods=1).mean()
        g[cols] = rolled.iloc[pad:-pad].to_numpy()
        smoothed.append(g)
    clim = pd.concat(smoothed, ignore_index=True)
    return clim.rename(columns={c: f"clim_{c}" for c in cols})


def fetch_live_forecast(state: str, cache_dir: Path, days: int = 16) -> pd.DataFrame:
    """Production inference only: today's forecast for the next `days` days."""
    frames = []
    for _, lat, lon, tz in STATE_LOCATIONS[state]:
        params = {"latitude": lat, "longitude": lon, "daily": ",".join(DAILY_VARS),
                  "timezone": tz, "forecast_days": days}
        js = get_json(FORECAST_URL, cache_dir / "live", params)  # separate cache dir: refresh daily
        df = pd.DataFrame(js["daily"]).rename(columns={"time": "date", **RENAME})
        df["date"] = pd.to_datetime(df["date"])
        frames.append(df)
    out = _state_mean(frames)
    out["state_id"] = state
    return out


def decoder_weather_for_origin(origin: pd.Timestamp, horizon: int, state: str,
                               clim: pd.DataFrame, forecast: pd.DataFrame | None,
                               tier1_days: int = 14) -> pd.DataFrame:
    """Two-tier decoder weather for ONE forecast origin (production use).

    Lead 1..tier1_days  -> issued forecast (if supplied)
    Lead tier1_days+1.. -> climatology
    A `weather_tier` flag (0 = forecast, 1 = climatology) is returned so a model
    trained with archived forecasts can learn to discount longer leads.
    """
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")
    df = pd.DataFrame({"date": dates, "state_id": state})
    df["lead"] = np.arange(1, horizon + 1)
    df["doy"] = df["date"].dt.dayofyear.clip(upper=365)
    df = df.merge(clim[clim["state_id"] == state], on=["state_id", "doy"], how="left")
    df["weather_tier"] = 1
    if forecast is not None:
        f = forecast.rename(columns={c: f"fc_{c}" for c in RENAME.values()})
        df = df.merge(f[["date"] + [f"fc_{c}" for c in RENAME.values()]], on="date", how="left")
        use_fc = (df["lead"] <= tier1_days) & df["fc_tmean"].notna()
        for c in RENAME.values():
            df[f"wx_{c}"] = np.where(use_fc, df[f"fc_{c}"], df[f"clim_{c}"])
        df.loc[use_fc, "weather_tier"] = 0
    return df


# --------------------------------------------------------------------------
# Feature construction
# --------------------------------------------------------------------------
def weather_features(obs: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    """Join observed weather with climatology and derive anomalies + event flags."""
    df = obs.copy()
    df["doy"] = df["date"].dt.dayofyear.clip(upper=365)
    df = df.merge(clim, on=["state_id", "doy"], how="left")

    for c in ["tmean", "tmax", "tmin", "precip"]:
        df[f"anom_{c}"] = df[c] - df[f"clim_{c}"]

    # Event flags relative to each state's own climate (heat in WI != heat in TX)
    df["heatwave_flag"] = (df["anom_tmax"] > 5).astype(int)
    df["coldsnap_flag"] = (df["anom_tmin"] < -5).astype(int)
    df["heavy_rain_flag"] = (df["precip"] > 20).astype(int)
    df["snow_flag"] = (df["snow"] > 1).astype(int)

    obs_cols = ["tmax", "tmin", "tmean", "precip", "snow", "wind"]
    df = df.rename(columns={c: f"wx_obs_{c}" for c in obs_cols})
    return df.drop(columns=["doy"])
