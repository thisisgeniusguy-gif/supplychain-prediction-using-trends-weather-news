"""M5 Forecasting (Walmart) loader + an offline synthetic generator for smoke tests.

Download once from Kaggle (competition: m5-forecasting-accuracy) into data/m5/:
    sales_train_evaluation.csv, calendar.csv, sell_prices.csv

Leakage controls (V3):
  * Items are ranked by volume on TRAINING days only: [start_date, cutoff], where
    cutoff is the oldest origin's training cut-off. V2 ranked on the full period,
    so test-window sales influenced which series were modelled. The audit returned
    by load_m5() quantifies how many items that leak would have changed.
  * Missing prices are forward-filled only; any remaining gap uses the item's
    median price over the training window. No backward fill from future prices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config


def selection_cutoff(cfg: Config) -> pd.Timestamp:
    """Last date usable for item selection = training cut-off of the OLDEST origin.

    Test windows are (T-(k+1)H, T-kH] for k = 0..n-1, origin_k = T-(k+1)H and
    train_cut_k = origin_k - H, so the oldest train cut is T - (n+1)H.
    """
    end = pd.Timestamp(cfg.end_date)
    return end - pd.Timedelta(days=(cfg.n_origins + 1) * cfg.prediction_length)


def _select(sales_wide: pd.DataFrame, day_cols_sel: list[str], day_cols_all: list[str],
            n: int) -> tuple[pd.DataFrame, dict]:
    w = sales_wide.copy()
    w["_tot_train"] = w[day_cols_sel].sum(axis=1)
    w["_tot_all"] = w[day_cols_all].sum(axis=1)
    top_train = w.sort_values("_tot_train", ascending=False).groupby("store_id").head(n)
    top_all = w.sort_values("_tot_all", ascending=False).groupby("store_id").head(n)
    ids_train, ids_all = set(top_train["id"]), set(top_all["id"])
    overlap = len(ids_train & ids_all)
    audit = {
        "items_selected": len(ids_train),
        "items_overlap_with_full_period_ranking": overlap,
        "items_changed_by_fix": len(ids_train) - overlap,
        "overlap_pct": 100.0 * overlap / max(len(ids_train), 1),
    }
    return top_train.drop(columns=["_tot_train", "_tot_all"]), audit


def load_m5(cfg: Config) -> tuple[pd.DataFrame, dict]:
    d = cfg.m5_dir
    sales = pd.read_csv(d / "sales_train_evaluation.csv")
    cal = pd.read_csv(d / "calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(d / "sell_prices.csv")

    sales = sales[sales["store_id"].isin(cfg.stores)]
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    date_of = dict(zip(cal["d"], cal["date"]))
    start, end, cut = pd.Timestamp(cfg.start_date), pd.Timestamp(cfg.end_date), selection_cutoff(cfg)
    sel_cols = [c for c in day_cols if start <= date_of[c] <= cut]
    all_cols = [c for c in day_cols if start <= date_of[c] <= end]

    sales, audit = _select(sales, sel_cols, all_cols, cfg.items_per_store)
    audit.update({"selection_window_start": str(start.date()),
                  "selection_window_end": str(cut.date())})

    long = sales.melt(id_vars=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
                      value_vars=day_cols, var_name="d", value_name="sales")
    long = long.merge(cal, on="d", how="left")
    long = long[(long["date"] >= start) & (long["date"] <= end)]
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    return _standardise(long, cut), audit


def _standardise(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    # causal fill: forward only; remaining gaps -> item median over the training window
    df["sell_price"] = df.groupby("id")["sell_price"].ffill()
    train_med = df[df["date"] <= cutoff].groupby("id")["sell_price"].median()
    df["sell_price"] = df["sell_price"].fillna(df["id"].map(train_med))
    df["sell_price"] = df["sell_price"].fillna(df.loc[df["date"] <= cutoff, "sell_price"].median())
    for c in ("event_name_1", "event_type_1"):
        df[c] = df[c].fillna("none").astype(str)
    df["snap"] = 0
    for st in ("CA", "TX", "WI"):
        if f"snap_{st}" in df:
            df.loc[df["state_id"] == st, "snap"] = df.loc[df["state_id"] == st, f"snap_{st}"]
    keep = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "date",
            "sales", "sell_price", "event_name_1", "event_type_1", "snap"]
    return df[keep]


# Synthetic calendar with M5-style moving religious festivals (so the festival-window
# analysis is exercised offline) plus fixed-date events.
SYN_EVENTS = {pd.Timestamp(d): ev for d, ev in {
    "2014-03-16": ("Purim End", "Religious"), "2014-04-20": ("Easter", "Cultural"),
    "2014-04-22": ("Pesach End", "Religious"), "2014-05-11": ("Mother's day", "Cultural"),
    "2015-03-05": ("Purim End", "Religious"), "2015-04-05": ("Easter", "Cultural"),
    "2015-04-11": ("Pesach End", "Religious"), "2015-05-10": ("Mother's day", "Cultural"),
    "2016-03-24": ("Purim End", "Religious"), "2016-03-27": ("Easter", "Cultural"),
    "2016-04-30": ("Pesach End", "Religious"), "2016-05-08": ("Mother's day", "Cultural"),
    "2014-12-25": ("Christmas", "National"), "2015-12-25": ("Christmas", "National"),
}.items()}
FEST_DATES = pd.DatetimeIndex(sorted(SYN_EVENTS))


def synthetic_m5(cfg: Config) -> tuple[pd.DataFrame, dict]:
    """M5-shaped synthetic data with weather, event and trend effects (offline tests).

    Generates 1.5x the requested items and applies the same train-only selection,
    so the selection code path and its audit are exercised offline.
    """
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start_date, cfg.end_date, freq="D")
    doy = dates.dayofyear.to_numpy()
    t = np.arange(len(dates)) / len(dates)
    cats = ["FOODS", "HOUSEHOLD", "HOBBIES"]
    wide_rows, longs = [], []
    n_gen = int(np.ceil(cfg.items_per_store * 1.5))
    for store in cfg.stores:
        state = store.split("_")[0]
        for i in range(n_gen):
            cat = cats[i % 3]
            base = rng.uniform(3, 25)
            trend = 1 + rng.normal(0, 0.6) * t                  # items rise/fall over time
            weekly = 1 + 0.25 * np.isin(dates.dayofweek, [5, 6])
            season = 1 + 0.2 * np.sin(2 * np.pi * (doy - 30) / 365)
            heat = 1 + (0.3 if cat == "FOODS" else 0.05) * (np.sin(2 * np.pi * (doy - 120) / 365) > 0.9)
            lam = np.clip(base * trend * weekly * season * heat, 0.1, None)
            sid = f"{cat}_{i}_{store}"
            pre_fest = np.isin(dates, FEST_DATES - pd.Timedelta(days=1)) | np.isin(dates, FEST_DATES)
            lam = lam * np.where(pre_fest & (cat == "FOODS"), 1.4, 1.0)   # pre-festival buying
            y = rng.poisson(lam)
            price = np.round(rng.uniform(1, 10), 2) * np.where(rng.random(len(dates)) < 0.02, 0.9, 1.0)
            longs.append(pd.DataFrame({
                "id": sid, "item_id": f"{cat}_{i}", "dept_id": f"{cat}_1",
                "cat_id": cat, "store_id": store, "state_id": state, "date": dates,
                "sales": y, "sell_price": price,
                "event_name_1": [SYN_EVENTS.get(d, ("none", "none"))[0] for d in dates],
                "event_type_1": [SYN_EVENTS.get(d, ("none", "none"))[1] for d in dates],
                "snap": (dates.day <= 10).astype(int),
            }))
    df = pd.concat(longs, ignore_index=True)
    cut = selection_cutoff(cfg)
    tot_tr = df[df["date"] <= cut].groupby(["store_id", "id"])["sales"].sum().reset_index()
    tot_all = df.groupby(["store_id", "id"])["sales"].sum().reset_index()
    top_tr = set(tot_tr.sort_values("sales", ascending=False).groupby("store_id").head(cfg.items_per_store)["id"])
    top_all = set(tot_all.sort_values("sales", ascending=False).groupby("store_id").head(cfg.items_per_store)["id"])
    ov = len(top_tr & top_all)
    audit = {"items_selected": len(top_tr), "items_overlap_with_full_period_ranking": ov,
             "items_changed_by_fix": len(top_tr) - ov, "overlap_pct": 100.0 * ov / len(top_tr),
             "selection_window_start": cfg.start_date, "selection_window_end": str(cut.date())}
    return df[df["id"].isin(top_tr)].reset_index(drop=True), audit
