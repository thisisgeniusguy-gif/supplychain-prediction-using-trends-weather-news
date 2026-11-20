"""M5 Forecasting (Walmart) loader + an offline synthetic generator for smoke tests.

Download once from Kaggle (competition: m5-forecasting-accuracy) into data/m5/:
    sales_train_evaluation.csv, calendar.csv, sell_prices.csv
"""
from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd

from ..config import Config


def download_m5(cfg: Config) -> None:
    """Download and extract M5 competition files using Kaggle credentials."""
    required = ("sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv")
    if all((cfg.m5_dir / name).is_file() for name in required):
        return

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise RuntimeError(
            "Kaggle support is not installed. Run `pip install kaggle`."
        ) from exc

    cfg.m5_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    # The Kaggle client accepts KAGGLE_API_TOKEN, ~/.kaggle/access_token,
    # ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY, and calls exit(1)
    # when none of them works - turn that into a readable error.
    try:
        api.authenticate()
    except SystemExit as exc:
        raise RuntimeError(
            "Kaggle authentication failed. Set KAGGLE_API_TOKEN, save the token to "
            "~/.kaggle/access_token, or place kaggle.json in ~/.kaggle/."
        ) from exc
    try:
        api.competition_download_files(
            "m5-forecasting-accuracy",
            path=str(cfg.m5_dir),
            quiet=False,
        )
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        if status == 403 or "403" in str(exc):
            raise RuntimeError(
                "Kaggle denied the M5 download (403). Accept the M5 competition "
                "rules at https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules "
                "and retry."
            ) from exc
        raise RuntimeError(f"Kaggle M5 download failed: {exc}") from exc

    archive = cfg.m5_dir / "m5-forecasting-accuracy.zip"
    if archive.is_file():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(cfg.m5_dir)
        archive.unlink()

    missing = [name for name in required if not (cfg.m5_dir / name).is_file()]
    if missing:
        raise RuntimeError(
            "Kaggle download completed but required M5 files are missing: "
            + ", ".join(missing)
        )


def load_m5(cfg: Config) -> pd.DataFrame:
    d = cfg.m5_dir
    sales = pd.read_csv(d / "sales_train_evaluation.csv")
    cal = pd.read_csv(d / "calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(d / "sell_prices.csv")

    sales = sales[sales["store_id"].isin(cfg.stores)]
    day_cols = [c for c in sales.columns if c.startswith("d_")]

    # keep the top-N items per store by total units: fewer all-zero series
    sales["total"] = sales[day_cols].sum(axis=1)
    sales = (sales.sort_values("total", ascending=False)
                  .groupby("store_id").head(cfg.items_per_store).drop(columns="total"))

    long = sales.melt(id_vars=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
                      value_vars=day_cols, var_name="d", value_name="sales")
    long = long.merge(cal, on="d", how="left")
    long = long[(long["date"] >= cfg.start_date) & (long["date"] <= cfg.end_date)]
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    return _standardise(long)


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    df["sell_price"] = df.groupby("id")["sell_price"].transform(lambda s: s.ffill().bfill())
    for c in ("event_name_1", "event_type_1"):
        df[c] = df[c].fillna("none").astype(str)
    df["snap"] = 0
    for st in ("CA", "TX", "WI"):
        if f"snap_{st}" in df:
            df.loc[df["state_id"] == st, "snap"] = df.loc[df["state_id"] == st, f"snap_{st}"]
    keep = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "date",
            "sales", "sell_price", "event_name_1", "event_type_1", "snap"]
    return df[keep]


def synthetic_m5(cfg: Config) -> pd.DataFrame:
    """M5-shaped synthetic data with weather & event effects (for offline tests)."""
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start_date, cfg.end_date, freq="D")
    doy = dates.dayofyear.to_numpy()
    rows = []
    cats = ["FOODS", "HOUSEHOLD", "HOBBIES"]
    for store in cfg.stores:
        state = store.split("_")[0]
        for i in range(cfg.items_per_store):
            cat = cats[i % 3]
            base = rng.uniform(3, 25)
            weekly = 1 + 0.25 * np.isin(dates.dayofweek, [5, 6])
            season = 1 + 0.2 * np.sin(2 * np.pi * (doy - 30) / 365)
            heat = 1 + (0.3 if cat == "FOODS" else 0.05) * (np.sin(2 * np.pi * (doy - 120) / 365) > 0.9)
            lam = base * weekly * season * heat
            rows.append(pd.DataFrame({
                "id": f"{cat}_{i}_{store}", "item_id": f"{cat}_{i}", "dept_id": f"{cat}_1",
                "cat_id": cat, "store_id": store, "state_id": state, "date": dates,
                "sales": rng.poisson(lam), "sell_price": round(rng.uniform(1, 10), 2),
                "event_name_1": np.where((dates.month == 12) & (dates.day == 25), "Christmas", "none"),
                "event_type_1": np.where((dates.month == 12) & (dates.day == 25), "National", "none"),
                "snap": (dates.day <= 10).astype(int),
            }))
    return pd.concat(rows, ignore_index=True)
