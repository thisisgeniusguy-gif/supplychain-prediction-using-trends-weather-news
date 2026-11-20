"""News-derived signals and the corroboration gate.

Sources (each independently constructed from news text):

  EPU   Baker-Bloom-Davis daily US Economic Policy Uncertainty index, built from
        US newspapers. FRED series USEPUINDXD (daily, 1985-present).
  GPR   Caldara-Iacoviello daily Geopolitical Risk index (AER 2022), built from
        10 newspapers; updated weekly.
  GDELT GDELT 1.0 machine-coded events (daily files from 2013-04-01), aggregated
        to US-state level: event count, average tone, Goldstein conflict score.

Availability rule (no look-ahead): every news signal is shifted forward by
`news_publication_lag_days`, so the value used for day t was published by t-1.
News features enter the TFT as time_varying_UNKNOWN reals (encoder only):
we never pretend to know tomorrow's headlines.

Corroboration gate (the paper's novel component): a shock is "confirmed" on day
t only when >= `gate_min_sources` sources have a trailing z-score above
`gate_z_threshold`. Trailing statistics use data up to t only.
Caveat to state in the paper: EPU and GPR both rely on major newspapers, so
their errors are not fully independent; GDELT (open-web, machine-coded) is the
most independent third source.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .http import get_bytes, get_json

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API = "https://api.stlouisfed.org/fred/series/observations"
GPR_DAILY_XLS = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
GDELT_V1_DAILY = "http://data.gdeltproject.org/events/{yyyymmdd}.export.CSV.zip"

# GDELT 1.0 event file columns (schema for files dated 2013-04-01 onward, 58 cols)
GDELT_COLS = {1: "SQLDATE", 29: "QuadClass", 30: "GoldsteinScale", 33: "NumArticles",
              34: "AvgTone", 51: "ActionGeo_CountryCode", 52: "ActionGeo_ADM1Code"}


# --------------------------------------------------------------------------
# FRED (EPU + macro)
# --------------------------------------------------------------------------
def fetch_fred(series_id: str, start: str, end: str, cache_dir: Path,
               api_key: str | None = None) -> pd.DataFrame:
    """Return DataFrame[date, <series_id>]. Uses the API if a key is given,
    otherwise FRED's keyless graph CSV endpoint."""
    if api_key:
        js = get_json(FRED_API, cache_dir, {
            "series_id": series_id, "api_key": api_key, "file_type": "json",
            "observation_start": start, "observation_end": end})
        df = pd.DataFrame(js["observations"])[["date", "value"]]
    else:
        raw = get_bytes(FRED_CSV, cache_dir, {"id": series_id, "cosd": start, "coed": end},
                        suffix=".csv")
        df = pd.read_csv(io.BytesIO(raw))
        df.columns = ["date", "value"]           # header is DATE or observation_date
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")   # FRED uses "." for missing
    return df.rename(columns={"value": series_id})


def fetch_epu(start: str, end: str, cache_dir: Path, api_key=None) -> pd.DataFrame:
    df = fetch_fred("USEPUINDXD", start, end, cache_dir, api_key)
    return df.rename(columns={"USEPUINDXD": "epu"})


# --------------------------------------------------------------------------
# Geopolitical Risk (daily)
# --------------------------------------------------------------------------
def fetch_gpr(cache_dir: Path) -> pd.DataFrame:
    raw = get_bytes(GPR_DAILY_XLS, cache_dir, suffix=".xls")
    df = pd.read_excel(io.BytesIO(raw))          # needs `xlrd`
    cols = {c.lower(): c for c in df.columns}
    if "date" in cols and np.issubdtype(df[cols["date"]].dtype, np.datetime64):
        date = pd.to_datetime(df[cols["date"]])
    else:                                        # DAY stored as YYYYMMDD integer
        date = pd.to_datetime(df[cols.get("day", df.columns[0])].astype(str), format="%Y%m%d")
    gpr_col = cols.get("gprd", next(c for c in df.columns if str(c).upper().startswith("GPRD")))
    out = pd.DataFrame({"date": date, "gpr": pd.to_numeric(df[gpr_col], errors="coerce")})
    for sub in ("GPRD_ACT", "GPRD_THREAT"):
        if sub.lower() in cols:
            out[sub.lower()] = pd.to_numeric(df[cols[sub.lower()]], errors="coerce")
    return out


# --------------------------------------------------------------------------
# GDELT 1.0 (state level)
# --------------------------------------------------------------------------
def fetch_gdelt_state(start: str, end: str, states: list[str], cache_dir: Path,
                      mode: str = "files", bq_project: str | None = None) -> pd.DataFrame:
    """Daily per-state aggregates of events whose ActionGeo is in that state.

    files mode: downloads ~5-12 MB per day; ~1,100 files for 2013-2016. Each
    daily file is aggregated immediately and only the 3-row summary is kept.
    bigquery mode: one SQL query over `gdelt-bq.full.events` (needs a GCP project).
    """
    adm1 = {f"US{s}": s for s in states}
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    agg_path = Path(cache_dir) / f"gdelt_{start}_{end}_{'-'.join(states)}.parquet"
    if agg_path.exists():
        return pd.read_parquet(agg_path)

    if mode == "bigquery":
        from google.cloud import bigquery
        client = bigquery.Client(project=bq_project)
        sql = f"""
        SELECT PARSE_DATE('%Y%m%d', CAST(SQLDATE AS STRING)) AS date,
               ActionGeo_ADM1Code AS adm1,
               COUNT(*) AS gdelt_events, AVG(AvgTone) AS gdelt_tone,
               AVG(GoldsteinScale) AS gdelt_goldstein,
               SUM(IF(QuadClass IN (3,4), NumArticles, 0)) / SUM(NumArticles) AS gdelt_conflict_share
        FROM `gdelt-bq.full.events`
        WHERE SQLDATE BETWEEN {start.replace('-', '')} AND {end.replace('-', '')}
          AND ActionGeo_ADM1Code IN ({','.join(repr(a) for a in adm1)})
        GROUP BY 1, 2"""
        df = client.query(sql).to_dataframe()
        df["state_id"] = df["adm1"].map(adm1)
    else:
        rows = []
        for day in pd.date_range(start, end, freq="D"):
            url = GDELT_V1_DAILY.format(yyyymmdd=day.strftime("%Y%m%d"))
            try:
                blob = get_bytes(url, Path(cache_dir) / "gdelt_raw", suffix=".zip", timeout=120)
            except RuntimeError:
                continue                               # a few days are missing upstream
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                with z.open(z.namelist()[0]) as f:
                    ev = pd.read_csv(f, sep="\t", header=None, usecols=list(GDELT_COLS),
                                     names=None, dtype=str, on_bad_lines="skip")
            ev.columns = [GDELT_COLS[c] for c in sorted(GDELT_COLS)]
            ev = ev[ev["ActionGeo_ADM1Code"].isin(adm1)]
            for c in ("QuadClass", "GoldsteinScale", "NumArticles", "AvgTone"):
                ev[c] = pd.to_numeric(ev[c], errors="coerce")
            for code, g in ev.groupby("ActionGeo_ADM1Code"):
                art = g["NumArticles"].sum()
                rows.append({
                    # File date = day the events were PUBLISHED, which is what a
                    # planner would have seen; safer than SQLDATE for leakage.
                    "date": day, "state_id": adm1[code],
                    "gdelt_events": len(g), "gdelt_tone": g["AvgTone"].mean(),
                    "gdelt_goldstein": g["GoldsteinScale"].mean(),
                    "gdelt_conflict_share": g.loc[g["QuadClass"].isin([3, 4]), "NumArticles"].sum()
                    / max(art, 1),
                })
        df = pd.DataFrame(rows)

    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "state_id", "gdelt_events", "gdelt_tone", "gdelt_goldstein",
             "gdelt_conflict_share"]]
    df.to_parquet(agg_path)
    return df


# --------------------------------------------------------------------------
# Leakage-safe transforms + corroboration gate
# --------------------------------------------------------------------------
def trailing_z(s: pd.Series, window: int) -> pd.Series:
    """z-score of today's value against the PREVIOUS `window` days (excludes today)."""
    hist = s.shift(1).rolling(window, min_periods=max(10, window // 3))
    return ((s - hist.mean()) / hist.std()).fillna(0.0)


def corroboration_gate(z_frame: pd.DataFrame, z_threshold: float, min_sources: int
                       ) -> pd.DataFrame:
    """Return n_sources_firing, gate flag and a severity score (mean firing z)."""
    firing = z_frame > z_threshold
    n = firing.sum(axis=1)
    severity = z_frame.where(firing).mean(axis=1).fillna(0.0)
    return pd.DataFrame({
        "news_sources_firing": n,
        "news_gate": (n >= min_sources).astype(int),
        "news_gate_severity": np.where(n >= min_sources, severity, 0.0),
        # single-source alert, used to measure the gate's false-alarm reduction
        "news_single_source_alert": (n >= 1).astype(int),
    }, index=z_frame.index)
