"""India deployment adapter (specified and unit-tested, NOT evaluated in the paper).

The M5 study is the validation setting. This module carries the same
availability discipline to the Indian market and computes the calendar facts
the paper quotes. Everything here runs offline except the two fetch helpers,
which reuse the tested Open-Meteo and FRED clients.

What it provides
  * INDIA_STATE_LOCATIONS  representative metros per state for weather joins
  * india_holidays()       central + state gazetted holidays (holidays package),
                           so state-specific festivals become decoder covariates
  * festival_drift()       how far major festivals move across Gregorian years
  * state_heterogeneity()  how much state holiday calendars differ
  * fetch_india_weather()  ERA5 via Open-Meteo for Indian states (same client)
  * fetch_india_epu()      India Economic Policy Uncertainty (FRED, MONTHLY)
  * INDIA_SOURCES          the availability registry for an Indian deployment
  * india_assets()         LaTeX table + macros for the paper

Not included: a loader for the CEDA Agmarknet archive. Its CSV schema should be
confirmed against a download before code is written against it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Representative metros (lat, lon). One timezone for India.
INDIA_STATE_LOCATIONS: dict[str, list[tuple[str, float, float, str]]] = {
    "MH": [("Mumbai", 19.0760, 72.8777, "Asia/Kolkata"), ("Pune", 18.5204, 73.8567, "Asia/Kolkata")],
    "KA": [("Bengaluru", 12.9716, 77.5946, "Asia/Kolkata")],
    "TN": [("Chennai", 13.0827, 80.2707, "Asia/Kolkata"), ("Coimbatore", 11.0168, 76.9558, "Asia/Kolkata")],
    "WB": [("Kolkata", 22.5726, 88.3639, "Asia/Kolkata")],
    "DL": [("New Delhi", 28.6139, 77.2090, "Asia/Kolkata")],
    "KL": [("Kochi", 9.9312, 76.2673, "Asia/Kolkata"),
           ("Thiruvananthapuram", 8.5241, 76.9366, "Asia/Kolkata")],
    "GJ": [("Ahmedabad", 23.0225, 72.5714, "Asia/Kolkata")],
    "UP": [("Lucknow", 26.8467, 80.9462, "Asia/Kolkata")],
    "RJ": [("Jaipur", 26.9124, 75.7873, "Asia/Kolkata")],
}

MAJOR_FESTIVALS = ("Diwali (Deepavali)", "Holi", "Dussehra", "Id-ul-Fitr")

# Availability registry for an Indian deployment: (module, source, role at origin, note)
INDIA_SOURCES = [
    ("Demand target", "Distributor secondary sales (ERP); public testbed: CEDA Agmarknet daily arrivals",
     "Target", "arrivals measure supply, not consumer demand"),
    ("Festivals", "Central and state gazetted lists, published a year ahead",
     "Decoder", "state-specific; dates drift across years"),
    ("Monsoon outlook", "IMD two-stage long-range forecast (mid-April, late May)",
     "Decoder after issue", "seasonal tier between daily forecast and climatology"),
    ("Daily weather", "IMD gridded data or ERA5 via Open-Meteo",
     "Encoder; climatology in decoder", "as in the M5 study"),
    ("Price", "Printed MRP (known); trade schemes (known only if planned)",
     "Decoder / encoder", "scheme calendar decides the role"),
    ("Policy, news", "GDELT India (daily); India EPU (monthly); DGFT, CBIC notices",
     "Encoder, lagged", "export bans and GST changes arrive at short notice"),
    ("Attention", "Wikimedia pageviews, English and Hindi",
     "Encoder", "independent third source for the gate"),
    ("Inventory", "Dairy, bakery: perishable; staples, personal care: durable",
     "Scenario", "plant-CFA-distributor chain favours $L\\geq7$"),
]


def india_holidays(years, states: list[str] | None = None) -> pd.DataFrame:
    """Gazetted holidays per state (or national when states is None)."""
    import holidays
    rows = []
    for st in (states or [None]):
        cal = holidays.country_holidays("IN", subdiv=st, years=list(years))
        rows += [{"date": pd.Timestamp(d), "state_id": st or "IN", "holiday_name": n}
                 for d, n in cal.items()]
    return pd.DataFrame(rows)


def festival_drift(years=range(2013, 2027), festivals=MAJOR_FESTIVALS) -> pd.DataFrame:
    """For each festival: earliest and latest Gregorian date and the day-of-year span."""
    h = india_holidays(years)
    out = []
    for f in festivals:
        d = h.loc[h["holiday_name"].str.contains(f, regex=False), "date"].drop_duplicates()
        if d.empty:
            continue
        doy = d.dt.dayofyear
        out.append({"festival": f, "years": d.dt.year.nunique(),
                    "earliest": d.loc[doy.idxmin()], "latest": d.loc[doy.idxmax()],
                    "span_days": int(doy.max() - doy.min())})
    return pd.DataFrame(out)


def state_heterogeneity(year: int = 2016, states=("MH", "TN", "KL", "WB")) -> pd.DataFrame:
    """Holiday counts per state and how many are absent from the national calendar."""
    nat = set(india_holidays([year])["holiday_name"])
    rows = []
    for st in states:
        names = set(india_holidays([year], [st])["holiday_name"])
        rows.append({"state": st, "holidays": len(names),
                     "state_only": len({n for n in names if n not in nat})})
    return pd.DataFrame(rows)


def fetch_india_weather(start: str, end: str, cache_dir: Path) -> pd.DataFrame:
    """ERA5 daily weather per Indian state, mean over representative metros."""
    from .sources import weather
    out = []
    for st, cities in INDIA_STATE_LOCATIONS.items():
        frames = [weather._fetch_city(weather.ARCHIVE_URL, lat, lon, tz, start, end, cache_dir)
                  for _, lat, lon, tz in cities]
        s = weather._state_mean(frames)
        s["state_id"] = st
        out.append(s)
    return pd.concat(out, ignore_index=True)


def fetch_india_epu(start: str, end: str, cache_dir: Path, api_key=None) -> pd.DataFrame:
    """India EPU is MONTHLY on FRED (INDEPUINDXM); lag it by its release delay before use."""
    from .sources import news_signals
    return news_signals.fetch_fred("INDEPUINDXM", start, end, cache_dir, api_key).rename(
        columns={"INDEPUINDXM": "epu_india"})


def _fmt_date(ts: pd.Timestamp) -> str:
    return f"{ts.day} {ts.strftime('%B')}"


def india_assets(assets: Path) -> dict[str, str]:
    """Write tab_india.tex and return macros quoted in the paper."""
    M: dict[str, str] = {}
    try:
        drift = festival_drift()
        het = state_heterogeneity()
    except Exception as e:                        # holidays package missing or changed
        print(f"  [india] calendar analysis skipped: {e}")
        drift, het = pd.DataFrame(), pd.DataFrame()
    if not drift.empty:
        d = drift.set_index("festival")
        M["driftYears"] = "2013--2026"
        if "Diwali (Deepavali)" in d.index:
            M["diwaliSpan"] = str(d.loc["Diwali (Deepavali)", "span_days"])
            M["diwaliEarliest"] = _fmt_date(d.loc["Diwali (Deepavali)", "earliest"])
            M["diwaliLatest"] = _fmt_date(d.loc["Diwali (Deepavali)", "latest"])
        if "Holi" in d.index:
            M["holiSpan"] = str(d.loc["Holi", "span_days"])
        if "Dussehra" in d.index:
            M["dussehraSpan"] = str(d.loc["Dussehra", "span_days"])
    if not het.empty:
        M["stateHolMin"], M["stateHolMax"] = str(het["holidays"].min()), str(het["holidays"].max())
        M["stateOnlyMin"], M["stateOnlyMax"] = str(het["state_only"].min()), str(het["state_only"].max())
        M["statesCompared"] = "Maharashtra, Tamil Nadu, Kerala and West Bengal"
    lines = [r"\begin{table}[t]", r"\caption{Availability registry for an Indian deployment}",
             r"\label{tab:india}", r"\centering\footnotesize",
             r"\begin{tabular}{>{\raggedright\arraybackslash}p{1.45cm}"
             r">{\raggedright\arraybackslash}p{3.95cm}>{\raggedright\arraybackslash}p{1.95cm}}",
             r"\toprule", r"Module & Indian source & Role at origin \\", r"\midrule"]
    for mod, src, role, _ in INDIA_SOURCES:
        lines.append(f"{mod} & {src} & {role} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\\[3pt]\raggedright\scriptsize "
              r"Specified and implemented in \texttt{src/india.py}; not evaluated in this paper.",
              r"\end{table}"]
    (Path(assets) / "tab_india.tex").write_text("\n".join(lines))
    return M
