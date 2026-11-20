"""Public holidays: Nager.Date API (keyless) with the `holidays` package as fallback.

Holiday calendars are published years in advance, so every feature built here
is a legitimate KNOWN-future covariate over the whole forecast horizon.

Endpoint: https://date.nager.at/api/v3/PublicHolidays/{year}/{countryCode}
Each record carries `global` (nationwide) and `counties` (e.g. ["US-CA"]),
which lets us build state-specific flags.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .http import get_json

NAGER_URL = "https://date.nager.at/api/v3/PublicHolidays/{year}/{country}"


def fetch_holidays(years: range, states: list[str], cache_dir: Path,
                   country: str = "US") -> pd.DataFrame:
    """Return one row per (date, state_id) that is a public holiday."""
    rows = []
    try:
        for y in years:
            for h in get_json(NAGER_URL.format(year=y, country=country), cache_dir):
                if "Public" not in h.get("types", ["Public"]):
                    continue
                applies = states if h.get("global", True) or not h.get("counties") else [
                    c.split("-")[1] for c in h["counties"] if c.split("-")[1] in states]
                for s in applies:
                    rows.append({"date": h["date"], "state_id": s, "holiday_name": h["name"]})
    except Exception as e:  # network blocked -> offline package (also covers India: country="IN")
        print(f"  [holidays] Nager.Date unavailable ({e}); using `holidays` package")
        import holidays as hol
        for s in states:
            cal = hol.country_holidays(country, subdiv=s, years=list(years))
            rows += [{"date": d.isoformat(), "state_id": s, "holiday_name": n}
                     for d, n in cal.items()]
    df = pd.DataFrame(rows).drop_duplicates(["date", "state_id"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def holiday_features(dates: pd.DatetimeIndex, states: list[str],
                     hol: pd.DataFrame) -> pd.DataFrame:
    """is_holiday, days_to_next_holiday, days_since_last_holiday (capped at 30)."""
    out = []
    for s in states:
        hd = np.sort(hol.loc[hol["state_id"] == s, "date"].to_numpy())
        d = dates.to_numpy()
        idx_next = np.searchsorted(hd, d, side="left")
        idx_prev = np.searchsorted(hd, d, side="right") - 1
        nxt = np.where(idx_next < len(hd), (hd[np.minimum(idx_next, len(hd) - 1)] - d)
                       / np.timedelta64(1, "D"), 30)
        prv = np.where(idx_prev >= 0, (d - hd[np.maximum(idx_prev, 0)])
                       / np.timedelta64(1, "D"), 30)
        out.append(pd.DataFrame({
            "date": dates, "state_id": s,
            "is_holiday": np.isin(d, hd).astype(int),
            "days_to_holiday": np.clip(nxt, 0, 30),
            "days_since_holiday": np.clip(prv, 0, 30),
        }))
    return pd.concat(out, ignore_index=True)
