"""Evaluation layer (V3).

  * pooled and per-origin accuracy metrics
  * dependency-aware paired inference: store x origin cluster bootstrap (primary),
    store x origin x week bootstrap, cell sign test, Diebold-Mariano with
    Newey-West variance, and the V2 per-series Wilcoxon kept only for contrast
  * one-sided split-conformal recalibration of every quantile, by lead bucket,
    fitted on each origin's validation window
  * inventory cost-sensitivity grid over shortage/holding ratio, lead time and
    carry-over, with ranking stability and clustered cost-difference intervals
  * leakage, price-availability and corroboration-gate audits
  * paper assets: LaTeX tables, figures and paper_numbers.tex (one macro per
    number quoted in the paper, so the manuscript never holds a hand-typed value)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

LABELS = {
    "seasonal_naive": "Seasonal naive",
    "xgboost_direct": "XGBoost direct",
    "tft_calendar": "TFT calendar+price (ref.)",
    "tft_weather": "TFT +weather",
    "tft_weather_oracle": "TFT +weather, oracle$^\\dagger$",
    "tft_weather_news": "TFT +weather +news",
    "tft_full": "TFT full",
    "tft_full_oracle": "TFT full, oracle$^\\dagger$",
    "tft_full_price_unknown": "TFT full, price unknown",
}
SHORT = {"seasonal_naive": "Naive", "xgboost_direct": "XGB", "tft_calendar": "Cal",
         "tft_weather": "Wx", "tft_weather_oracle": "Wx-or", "tft_weather_news": "News",
         "tft_full": "Full", "tft_full_oracle": "Full-or", "tft_full_price_unknown": "Full-PU"}
MACRO = {"seasonal_naive": "Naive", "xgboost_direct": "Xgb", "tft_calendar": "Cal",
         "tft_weather": "Wx", "tft_weather_oracle": "Wxor", "tft_weather_news": "News",
         "tft_full": "Full", "tft_full_oracle": "Fullor", "tft_full_price_unknown": "Pu"}

# (macro key, A, B, description) -- delta is always A minus B
PAIRS = [
    ("WxVsCal", "tft_weather", "tft_calendar", "Add weather"),
    ("WxorVsWx", "tft_weather_oracle", "tft_weather", "Weather role: observed future (oracle)"),
    ("NewsVsWx", "tft_weather_news", "tft_weather", "Add news, geopolitics, macro"),
    ("FullVsNews", "tft_full", "tft_weather_news", "Add LSTM anomaly detector"),
    ("FullVsCal", "tft_full", "tft_calendar", "All external signals"),
    ("FullorVsFull", "tft_full_oracle", "tft_full", "Weather role: oracle, full stack"),
    ("PuVsFull", "tft_full_price_unknown", "tft_full", "Planned price withheld"),
    ("CalVsXgb", "tft_calendar", "xgboost_direct", "TFT vs XGBoost"),
    ("CalVsNaive", "tft_calendar", "seasonal_naive", "TFT vs seasonal naive"),
]


def deployable(v: str) -> bool:
    return "oracle" not in v


# --------------------------------------------------------------------------
# Accuracy metrics
# --------------------------------------------------------------------------
def wmape(a, f):
    return 100 * np.abs(np.asarray(a) - np.asarray(f)).sum() / max(np.abs(a).sum(), 1e-9)


def pinball_vec(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def mean_pinball(y, q10, q50, q90):
    return (pinball_vec(y, q10, .1) + pinball_vec(y, q50, .5) + pinball_vec(y, q90, .9)) / 3


def metrics_frame(p: pd.DataFrame) -> dict:
    a, f = p["actual"].to_numpy(), p["q50"].to_numpy()
    out = {
        "WMAPE_%": wmape(a, f),
        "MAE": float(np.mean(np.abs(a - f))),
        "RMSE": float(np.sqrt(np.mean((a - f) ** 2))),
        "Bias_%": 100 * (f.sum() - a.sum()) / max(a.sum(), 1e-9),
        "Pinball": float(mean_pinball(a, p["q10"], p["q50"], p["q90"]).mean()),
        "Cov80_raw_%": 100 * np.mean((a >= p["q10"]) & (a <= p["q90"])),
        "Below90_raw_%": 100 * np.mean(a <= p["q90"]),
    }
    if "q90c" in p:
        out.update({
            "Pinball_cal": float(mean_pinball(a, p["q10c"], p["q50c"], p["q90c"]).mean()),
            "Cov80_cal_%": 100 * np.mean((a >= p["q10c"]) & (a <= p["q90c"])),
            "Below90_cal_%": 100 * np.mean(a <= p["q90c"]),
        })
    return out


# --------------------------------------------------------------------------
# Split-conformal recalibration (one-sided, per quantile, Mondrian by lead bucket)
# --------------------------------------------------------------------------
def conformal_adjust(val: pd.DataFrame, test: pd.DataFrame, bucket_days: int) -> pd.DataFrame:
    """For each quantile tau, shift the test quantile by the empirical tau-quantile of
    validation scores s = y - q_tau within the same lead bucket, using the
    finite-sample conservative order statistic. Then enforce non-crossing."""
    test = test.copy()
    vb = ((val["lead"] - 1) // bucket_days).to_numpy()
    tb = ((test["lead"] - 1) // bucket_days).to_numpy()
    for tau, c in ((0.1, "q10"), (0.5, "q50"), (0.9, "q90")):
        adj = np.zeros(len(test))
        for b in np.unique(tb):
            s = np.sort((val["actual"] - val[c]).to_numpy()[vb == b])
            n = len(s)
            if n == 0:
                continue
            k = min(n, int(np.ceil((n + 1) * tau))) if tau >= 0.5 else max(1, int(np.floor((n + 1) * tau)))
            adj[tb == b] = s[k - 1]
        test[c + "c"] = np.clip(test[c].to_numpy() + adj, 0, None)
    test[["q10c", "q50c", "q90c"]] = np.sort(test[["q10c", "q50c", "q90c"]].to_numpy(), axis=1)
    return test


def calibrate_all(preds: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = []
    for (v, o), g in preds.groupby(["variant", "origin"], sort=False):
        out.append(conformal_adjust(g[g["split"] == "val"], g[g["split"] == "test"],
                                    cfg.conformal_bucket_days))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------
# Dependency-aware paired inference
# --------------------------------------------------------------------------
def _boot_p(d: np.ndarray) -> float:
    B = len(d)
    return float(min(1.0, 2 * min((np.sum(d >= 0) + 1) / (B + 1), (np.sum(d <= 0) + 1) / (B + 1))))


def dm_hac(d: np.ndarray, lag: int) -> float:
    """Diebold-Mariano on a loss-differential series, Newey-West (Bartlett) variance."""
    from scipy.stats import t as tdist
    d = np.asarray(d, float); T = len(d)
    if T < 5 or np.allclose(d, d.mean()):
        return np.nan
    u = d - d.mean()
    lrv = u @ u / T
    for l in range(1, min(lag, T - 1) + 1):
        lrv += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / T
    if lrv <= 0:
        return np.nan
    stat = d.mean() / np.sqrt(lrv / T)
    return float(2 * tdist.sf(abs(stat), df=T - 1))


def paired_stats(pa: pd.DataFrame, pb: pd.DataFrame, store_of: dict, cfg: Config,
                 rng: np.random.Generator) -> dict:
    from scipy.stats import binomtest, wilcoxon
    m = pa.merge(pb, on=["origin", "id", "lead"], suffixes=("_a", "_b"))
    y = m["actual_a"].to_numpy()
    m["ae_a"] = np.abs(y - m["q50_a"]); m["ae_b"] = np.abs(y - m["q50_b"])
    m["pin_a"] = mean_pinball(y, m["q10_a"], m["q50_a"], m["q90_a"])
    m["pin_b"] = mean_pinball(y, m["q10_b"], m["q50_b"], m["q90_b"])
    m["y"] = y
    m["store"] = m["id"].map(store_of)
    m["week"] = (m["lead"] - 1) // 7
    sums = ["ae_a", "ae_b", "y", "pin_a", "pin_b"]

    def boot(cells: pd.DataFrame):
        v = {c: cells[c].to_numpy() for c in sums}
        idx = rng.integers(0, len(cells), size=(cfg.bootstrap_reps, len(cells)))
        Y = v["y"][idx].sum(1)
        dw = 100 * (v["ae_a"][idx].sum(1) - v["ae_b"][idx].sum(1)) / np.maximum(Y, 1e-9)
        dp = 100 * (v["pin_a"][idx].sum(1) - v["pin_b"][idx].sum(1)) / np.maximum(v["pin_b"][idx].sum(1), 1e-9)
        return dw, dp

    cA = m.groupby(["store", "origin"])[sums].sum()
    cB = m.groupby(["store", "origin", "week"])[sums].sum()
    dW = 100 * (cA["ae_a"].sum() - cA["ae_b"].sum()) / cA["y"].sum()
    dP = 100 * (cA["pin_a"].sum() - cA["pin_b"].sum()) / cA["pin_b"].sum()
    bwA, bpA = boot(cA)
    bwB, _ = boot(cB)
    cell_a, cell_b = cA["ae_a"] / cA["y"], cA["ae_b"] / cA["y"]
    wins = int((cell_a < cell_b).sum()); ties = int(np.isclose(cell_a, cell_b).sum())
    n_eff = len(cA) - ties
    sign_p = float(binomtest(wins, n_eff, 0.5).pvalue) if n_eff > 0 else np.nan
    daily = (m.assign(dd=m["ae_a"] - m["ae_b"]).groupby(["origin", "lead"])["dd"].mean()
               .sort_index().to_numpy())
    per_series = m.groupby(["origin", "id"])[["ae_a", "ae_b"]].mean()
    try:
        wil = float(wilcoxon(per_series["ae_a"], per_series["ae_b"]).pvalue)
    except ValueError:
        wil = np.nan
    lo, hi = np.percentile(bwA, [2.5, 97.5])
    plo, phi = np.percentile(bpA, [2.5, 97.5])
    return {
        "dWMAPE_pts": dW, "ci_lo": lo, "ci_hi": hi,
        "p_cluster_store_origin": _boot_p(bwA), "p_cluster_store_origin_week": _boot_p(bwB),
        "dPinball_%": dP, "pin_ci_lo": plo, "pin_ci_hi": phi,
        "cells_won": wins, "cells": len(cA), "p_sign": sign_p,
        "p_dm_hac": dm_hac(daily, cfg.dm_hac_lag), "p_naive_wilcoxon": wil,
        "n_rows": len(m),
    }


# --------------------------------------------------------------------------
# Inventory cost-sensitivity grid
# --------------------------------------------------------------------------
def scenarios(cfg: Config) -> list[tuple[str, int, float]]:
    s = [("perishable", 0, r) for r in cfg.cost_ratios]
    s += [("durable", L, r) for L in cfg.lead_times for r in cfg.cost_ratios]
    return s


def scen_name(s) -> str:
    carry, L, r = s
    return f"{carry}|L{L}|r{r:g}"


def simulate(D, mu, sig, h, b, L, perishable):
    """Daily-review policy. Order-up-to level for the protection period (L+1 days)
    = sum of median forecasts + z * sqrt(sum of variances), z = Phi^-1(b/(b+h)).
    Normal approximation with daily independence; forecasts beyond the horizon carry
    the last forecast day forward. Lost sales. Perishable: leftovers are discarded
    daily (newsvendor). Durable: leftovers carry over; orders arrive after L days."""
    from scipy.stats import norm
    n, H = D.shape
    z = norm.ppf(b / (b + h))
    if perishable:
        stock = np.maximum(mu + z * sig, 0)
        sales = np.minimum(stock, D)
        left = stock - sales
        return {"cost": h * left + b * (D - sales), "sales": sales, "inv": left}
    mu_e = np.concatenate([mu, np.repeat(mu[:, -1:], L + 1, 1)], 1)
    sg_e = np.concatenate([sig, np.repeat(sig[:, -1:], L + 1, 1)], 1)
    S = lambda t: np.maximum(mu_e[:, t:t + L + 1].sum(1)
                             + z * np.sqrt((sg_e[:, t:t + L + 1] ** 2).sum(1)), 0)
    on_hand = S(0)
    pipe = np.zeros((n, H + L + 2))
    cost, sales, inv = np.zeros((n, H)), np.zeros((n, H)), np.zeros((n, H))
    for t in range(H):
        on_hand = on_hand + pipe[:, t]
        s = np.minimum(on_hand, D[:, t])
        on_hand = on_hand - s
        cost[:, t] = h * on_hand + b * (D[:, t] - s)
        sales[:, t], inv[:, t] = s, on_hand
        if t + 1 < H:
            ip = on_hand + pipe[:, t + 1:t + 1 + L].sum(1)
            pipe[:, t + 1 + L] += np.maximum(S(t + 1) - ip, 0)
    return {"cost": cost, "sales": sales, "inv": inv}


def cost_grid(test: pd.DataFrame, store_of: dict, cfg: Config, calibrated: bool = True
              ) -> pd.DataFrame:
    """Returns one row per (scenario, variant, store, origin) cell with additive sums."""
    h = cfg.holding_cost_per_unit_day
    c10, c50, c90 = ("q10c", "q50c", "q90c") if calibrated else ("q10", "q50", "q90")
    rows = []
    for (v, o), g in test.groupby(["variant", "origin"], sort=False):
        g = g.sort_values(["id", "lead"])
        piv = lambda c: g.pivot(index="id", columns="lead", values=c).sort_index()
        Dp = piv("actual"); ids = Dp.index.to_numpy(); D = Dp.to_numpy()
        mu = piv(c50).to_numpy()
        sig = np.maximum((piv(c90).to_numpy() - piv(c10).to_numpy()) / 2.5631, 1e-6)
        stores = np.array([store_of[i] for i in ids])
        for sc in scenarios(cfg):
            carry, L, r = sc
            res = simulate(D, mu, sig, h, r * h, L, carry == "perishable")
            for st in np.unique(stores):
                k = stores == st
                rows.append({"scenario": scen_name(sc), "carry": carry, "L": L, "ratio": r,
                             "variant": v, "store": st, "origin": o,
                             "cost": res["cost"][k].sum(), "sales": res["sales"][k].sum(),
                             "demand": D[k].sum(), "inv": res["inv"][k].sum(),
                             "series_days": int(k.sum() * D.shape[1])})
    return pd.DataFrame(rows)


def summarise_costs(cells: pd.DataFrame, cfg: Config, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    agg = cells.groupby(["scenario", "carry", "L", "ratio", "variant"], sort=False)[
        ["cost", "sales", "demand", "inv", "series_days"]].sum().reset_index()
    agg["cost_per_sd"] = agg["cost"] / agg["series_days"]
    agg["fill_%"] = 100 * agg["sales"] / agg["demand"]
    agg["inv_per_sd"] = agg["inv"] / agg["series_days"]
    dep = agg[agg["variant"].map(deployable)].copy()
    dep["rank"] = dep.groupby("scenario")["cost_per_sd"].rank(method="min").astype(int)
    agg = agg.merge(dep[["scenario", "variant", "rank"]], on=["scenario", "variant"], how="left")

    # clustered interval for cost(full) - cost(calendar) in every scenario
    diffs = []
    for sc, g in cells.groupby("scenario", sort=False):
        a = g[g["variant"] == "tft_full"].set_index(["store", "origin"])
        b = g[g["variant"] == "tft_calendar"].set_index(["store", "origin"])
        if a.empty or b.empty:
            continue
        j = a[["cost", "series_days"]].join(b[["cost"]], rsuffix="_b", how="inner")
        idx = rng.integers(0, len(j), size=(cfg.bootstrap_reps, len(j)))
        da = j["cost"].to_numpy()[idx].sum(1) - j["cost_b"].to_numpy()[idx].sum(1)
        bd = da / j["series_days"].to_numpy()[idx].sum(1)
        pt = (j["cost"].sum() - j["cost_b"].sum()) / j["series_days"].sum()
        lo, hi = np.percentile(bd, [2.5, 97.5])
        diffs.append({"scenario": sc, "dcost_full_minus_cal": pt, "ci_lo": lo, "ci_hi": hi,
                      "p": _boot_p(bd)})
    return agg, pd.DataFrame(diffs)


# --------------------------------------------------------------------------
# Festival windows (the Indian-market question, asked of M5's moving festivals)
# --------------------------------------------------------------------------
MOVING_RELIGIOUS = ("lent", "purim", "easter", "pesach", "ramadan", "eid", "chanukah")


def festival_windows(calendar: pd.DataFrame, pre_days: int = 2) -> tuple[set, set]:
    """time_idx sets for (all event windows, moving-religious-festival windows).
    A window is the event day and the `pre_days` days before it (pre-festival buying)."""
    ev = calendar[calendar["event_name_1"].astype(str).str.lower() != "none"]
    mov = ev[ev["event_name_1"].astype(str).str.lower().str.contains("|".join(MOVING_RELIGIOUS))]
    grow = lambda idx: {int(t) - k for t in idx for k in range(pre_days + 1)}
    return grow(ev["time_idx"]), grow(mov["time_idx"])


def festival_analysis(test: pd.DataFrame, calendar: pd.DataFrame, variants: list[str],
                      store_of: dict, cfg: Config, rng) -> tuple[pd.DataFrame, dict, dict]:
    all_w, mov_w = festival_windows(calendar)
    t_all = set(test["time_idx"].unique())
    subsets = {"other": t_all - all_w, "event": t_all & all_w, "moving": t_all & mov_w}
    rows = []
    for v in variants:
        tv = test[test["variant"] == v]
        r = {"variant": v}
        for name, idx in subsets.items():
            sub = tv[tv["time_idx"].isin(idx)]
            r[f"WMAPE_{name}"] = wmape(sub["actual"], sub["q50"]) if len(sub) else np.nan
        rows.append(r)
    counts = {k: len(v) for k, v in subsets.items()}
    pairs = {}
    for key, a, b in (("FestFullVsCal", "tft_full", "tft_calendar"),
                      ("FestWxVsCal", "tft_weather", "tft_calendar"),
                      ("MovFullVsCal", "tft_full", "tft_calendar"),
                      ("MovCalVsXgb", "tft_calendar", "xgboost_direct")):
        idx = subsets["moving" if key.startswith("Mov") else "event"]
        if a in variants and b in variants and len(idx) >= 3:
            pa = test[(test["variant"] == a) & test["time_idx"].isin(idx)]
            pb = test[(test["variant"] == b) & test["time_idx"].isin(idx)]
            pairs[key] = paired_stats(pa, pb, store_of, cfg, rng)
    return pd.DataFrame(rows), counts, pairs


# --------------------------------------------------------------------------
# Seed stability: how much of each comparison is initialisation noise?
# --------------------------------------------------------------------------
def seed_stability(per_seed: pd.DataFrame, ens_test: pd.DataFrame, variants: list[str]
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test-window WMAPE per variant and seed, and every PAIRS delta per seed.

    Seed i of A is paired with seed i of B (a single-seed model is reused for every
    seed). `agree` counts seeds whose delta has the same sign as the seed-averaged
    (ensemble) delta reported in the main tables."""
    te = per_seed[per_seed["split"] == "test"]
    w = {(v, sd): wmape(g["actual"], g["q50"]) for (v, sd), g in te.groupby(["variant", "seed"])}
    ens = {v: wmape(g["actual"], g["q50"]) for v, g in ens_test.groupby("variant")}
    seeds_of = {v: sorted(sd for (vv, sd) in w if vv == v) for v in variants}
    rows = []
    for v in variants:
        x = np.array([w[(v, sd)] for sd in seeds_of[v]])
        rows.append({"variant": v, "n_seeds": len(x), "wmape_mean": x.mean(),
                     "wmape_sd": x.std(ddof=1) if len(x) > 1 else 0.0,
                     "wmape_min": x.min(), "wmape_max": x.max(), "wmape_ensemble": ens[v],
                     **{f"wmape_seed{sd}": w[(v, sd)] for sd in seeds_of[v]}})
    pairs = []
    for key, a, b, desc in PAIRS:
        if a not in variants or b not in variants:
            continue
        sa, sb = seeds_of[a], seeds_of[b]
        n = max(len(sa), len(sb))
        d = np.array([w[(a, sa[i % len(sa)])] - w[(b, sb[i % len(sb)])] for i in range(n)])
        d_ens = ens[a] - ens[b]
        pairs.append({"key": key, "A": a, "B": b, "comparison": desc, "d_ensemble": d_ens,
                      "d_mean": d.mean(), "d_sd": d.std(ddof=1) if n > 1 else 0.0,
                      "d_min": d.min(), "d_max": d.max(),
                      "agree": int((np.sign(d) == np.sign(d_ens)).sum()), "n_seeds": n})
    return pd.DataFrame(rows), pd.DataFrame(pairs)


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def _esc(s: str) -> str:
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _p(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "--"
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


def _pmath(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "$p$ n/a"
    return "$p<0.001$" if p < 1e-3 else f"$p={p:.3f}$"


def _sgn(x, d=2) -> str:
    return f"${x:+.{d}f}$".replace("+", "+") if not np.isnan(x) else "n/a"


def _verdict(lo, hi, better="improves accuracy", worse="worsens accuracy") -> str:
    if hi < 0:
        return f"reliably {better}"
    if lo > 0:
        return f"reliably {worse}"
    return "has no reliable effect on accuracy"


# --------------------------------------------------------------------------
# Paper assets
# --------------------------------------------------------------------------
def build_reports(preds: pd.DataFrame, origins: list[dict], store_of: dict, cfg: Config,
                  out: Path, audits: dict) -> dict:
    """Everything the paper needs, from the saved predictions alone."""
    out = Path(out); assets = out / "paper_assets"; assets.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    test = calibrate_all(preds, cfg)
    test.to_parquet(out / "test_predictions_calibrated.parquet")
    variants = [v for v in cfg.variants if v in set(test["variant"])]
    onames = [o["name"] for o in origins]
    M: dict[str, str] = {}

    # ---- pooled + per-origin metrics ----
    pooled = pd.DataFrame([{"variant": v, **metrics_frame(test[test["variant"] == v])}
                           for v in variants])
    by_origin = pd.DataFrame([{"variant": v, "origin": o, **metrics_frame(g)}
                              for (v, o), g in test.groupby(["variant", "origin"])])
    pooled.to_csv(out / "table_pooled_metrics.csv", index=False)
    by_origin.to_csv(out / "table_metrics_by_origin.csv", index=False)

    # ---- paired inference ----
    sig_rows = []
    for key, a, b, desc in PAIRS:
        if a in variants and b in variants:
            st = paired_stats(test[test["variant"] == a], test[test["variant"] == b], store_of, cfg, rng)
            sig_rows.append({"key": key, "A": a, "B": b, "comparison": desc, **st})
    sig = pd.DataFrame(sig_rows)
    sig.to_csv(out / "table_significance.csv", index=False)

    # ---- seed stability (multi-seed runs only) ----
    seed_var = seed_pairs = None
    if audits.get("seeds") is not None:
        seed_var, seed_pairs = seed_stability(audits["seeds"], test, variants)
        seed_var.to_csv(out / "table_seed_stability.csv", index=False)
        seed_pairs.to_csv(out / "table_seed_pairs.csv", index=False)

    # ---- cost grid (calibrated primary, raw for contrast) ----
    cells_cal = cost_grid(test, store_of, cfg, calibrated=True)
    cells_raw = cost_grid(test, store_of, cfg, calibrated=False)
    cost_cal, dcost = summarise_costs(cells_cal, cfg, rng)
    cost_raw, _ = summarise_costs(cells_raw, cfg, rng)
    cost_cal.to_csv(out / "table_cost_grid_calibrated.csv", index=False)
    cost_raw.to_csv(out / "table_cost_grid_raw.csv", index=False)
    dcost.to_csv(out / "table_cost_full_vs_calendar.csv", index=False)

    # ---- audits ----
    helper_audit = pd.DataFrame(audits["helpers"])
    helper_audit.to_csv(out / "table_leakage_audit_helpers.csv", index=False)
    price = audits["price"]; price.to_csv(out / "table_price_availability.csv", index=False)
    pd.DataFrame([audits["selection"]]).to_csv(out / "table_leakage_audit_selection.csv", index=False)

    # ---- festival windows + India deployment assets ----
    cal = audits.get("calendar")
    fest_tab, fest_n, fest_pairs = (festival_analysis(test, cal, variants, store_of, cfg, rng)
                                    if cal is not None else (pd.DataFrame(), {}, {}))
    if len(fest_tab):
        fest_tab.to_csv(out / "table_festival_windows.csv", index=False)
    from . import india
    M.update(india.india_assets(assets))

    # ================= LaTeX tables =================
    ref = "tft_calendar"
    base_sc = scen_name(("perishable", 0, 9.0))
    base_cost = cost_cal[cost_cal["scenario"] == base_sc].set_index("variant")

    # Table: main pooled results
    L_ = [r"\begin{table*}[t]",
          r"\caption{Pooled results over " + f"{len(onames)}" + r" rolling origins "
          r"(" + f"{test['id'].nunique()}" + r" series, " + f"{cfg.prediction_length}" +
          r"-day horizon). Accuracy uses each model's median; coverage before and after "
          r"split-conformal recalibration; inventory at the reference scenario.}",
          r"\label{tab:main}", r"\centering\footnotesize",
          r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
          r"Model & WMAPE\% & MAE & RMSE & Bias\% & Pinball & Cov.\ raw\% & Cov.\ cal.\% "
          r"& Fill\% & Cost \$ \\", r"\midrule"]
    best = pooled.loc[pooled["variant"].map(deployable), "WMAPE_%"].min()
    for _, r in pooled.iterrows():
        w = f"{r['WMAPE_%']:.2f}"
        if np.isclose(r["WMAPE_%"], best) and deployable(r.variant):
            w = r"\textbf{" + w + "}"
        bc = base_cost.loc[r.variant] if r.variant in base_cost.index else None
        L_.append(f"{LABELS.get(r.variant, _esc(r.variant))} & {w} & {r['MAE']:.3f} & "
                  f"{r['RMSE']:.3f} & ${r['Bias_%']:+.1f}$ & {r['Pinball']:.3f} & "
                  f"{r['Cov80_raw_%']:.1f} & {r.get('Cov80_cal_%', np.nan):.1f} & "
                  f"{bc['fill_%'] if bc is not None else np.nan:.2f} & "
                  f"{bc['cost_per_sd'] if bc is not None else np.nan:.3f} \\\\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\\[3pt]\raggedright\scriptsize",
           r"Cov.: share of actuals inside $[P_{10},P_{90}]$, nominal 80\%. Fill and cost: "
           r"perishable newsvendor with shortage/holding ratio 9 (critical ratio 0.90), "
           r"calibrated quantiles; cost per series-day at holding \$" +
           f"{cfg.holding_cost_per_unit_day:.2f}" + r"/unit-day. "
           r"$^\dagger$Experimental comparator supplied with observed future weather; not deployable.",
           r"\end{table*}"]
    (assets / "tab_main.tex").write_text("\n".join(L_))

    # Table: per-origin WMAPE
    keyv = [v for v in ["seasonal_naive", "xgboost_direct", "tft_calendar", "tft_weather",
                        "tft_full"] if v in variants]
    piv = by_origin.pivot(index="variant", columns="origin", values="WMAPE_%")
    L_ = [r"\begin{table}[t]", r"\caption{WMAPE (\%) at each forecast origin}",
          r"\label{tab:origins}", r"\centering\footnotesize",
          r"\begin{tabular}{l" + "r" * (len(onames) + 1) + "}", r"\toprule",
          "Model & " + " & ".join(o["name"] + (r"$^\ddagger$" if o["previously_evaluated"] else "")
                                  for o in origins) + r" & Pooled \\", r"\midrule"]
    for v in keyv:
        L_.append(f"{SHORT[v]} & " + " & ".join(f"{piv.loc[v, o]:.1f}" for o in onames)
                  + f" & {pooled.set_index('variant').loc[v, 'WMAPE_%']:.1f} \\\\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\\[3pt]\raggedright\scriptsize",
           "Origins (last observed day): " + "; ".join(f"{o['name']} {o['origin_date']}" for o in origins)
           + r". $^\ddagger$Test window already evaluated in the second review; all other "
           r"windows are untouched.", r"\end{table}"]
    (assets / "tab_origins.tex").write_text("\n".join(L_))

    # Table: paired inference
    L_ = [r"\begin{table*}[t]",
          r"\caption{Paired comparisons, $\Delta$ = A $-$ B in WMAPE points (negative favours A). "
          r"Interval and primary $p$ from a store$\times$origin cluster bootstrap ("
          + f"{cfg.bootstrap_reps}" + r" replicates); the per-series Wilcoxon used in the second "
          r"review is shown only to illustrate how independence assumptions inflate significance.}",
          r"\label{tab:sig}", r"\centering\footnotesize",
          r"\begin{tabular}{llrcrrrrr}", r"\toprule",
          r"Change (A vs.\ B) & A & $\Delta$WMAPE & 95\% CI & Cells won & $p_{\mathrm{clust}}$ "
          r"& $p_{\mathrm{DM}}$ & $p_{\mathrm{sign}}$ & $p_{\mathrm{naive}}$ \\", r"\midrule"]
    for _, r in sig.iterrows():
        L_.append(f"{_esc(r['comparison'])} & {SHORT[r['A']]} vs {SHORT[r['B']]} & "
                  f"${r['dWMAPE_pts']:+.2f}$ & [${r['ci_lo']:+.2f}$, ${r['ci_hi']:+.2f}$] & "
                  f"{r['cells_won']}/{r['cells']} & {_p(r['p_cluster_store_origin'])} & "
                  f"{_p(r['p_dm_hac'])} & {_p(r['p_sign'])} & {_p(r['p_naive_wilcoxon'])} \\\\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\\[3pt]\raggedright\scriptsize",
           r"Cells: store$\times$origin blocks; ``won'' counts blocks where A has the lower WMAPE. "
           r"$p_{\mathrm{DM}}$: Diebold--Mariano on the daily mean loss differential with "
           r"Newey--West variance (lag " + f"{cfg.dm_hac_lag}" + r"). $p_{\mathrm{sign}}$: exact "
           r"sign test over cells.", r"\end{table*}"]
    (assets / "tab_sig.tex").write_text("\n".join(L_))

    # Table: seed stability
    if seed_pairs is not None and len(seed_pairs):
        n_s = int(seed_pairs["n_seeds"].max())
        L_ = [r"\begin{table}[t]",
              r"\caption{Seed stability over " + f"{n_s}" + r" training seeds. $\Delta$WMAPE "
              r"(A $-$ B, points) for the seed-averaged forecasts used in the other tables, "
              r"the range over individual seeds, and how many seeds give the same sign.}",
              r"\label{tab:seeds}", r"\centering\footnotesize",
              r"\begin{tabular}{lrcc}", r"\toprule",
              r"Change (A vs.\ B) & $\Delta_{\mathrm{avg}}$ & Seed range & Same sign \\",
              r"\midrule"]
        for _, r in seed_pairs.iterrows():
            L_.append(f"{_esc(r['comparison'])} & ${r['d_ensemble']:+.2f}$ & "
                      f"[${r['d_min']:+.2f}$, ${r['d_max']:+.2f}$] & {r['agree']}/{r['n_seeds']} \\\\")
        sd_max = seed_var.loc[seed_var["variant"].str.startswith("tft"), "wmape_sd"].max()
        L_ += [r"\bottomrule", r"\end{tabular}", r"\\[3pt]\raggedright\scriptsize",
               r"Largest seed-to-seed standard deviation of a TFT variant's WMAPE: "
               + f"{sd_max:.2f}" + r" points.", r"\end{table}"]
        (assets / "tab_seeds.tex").write_text("\n".join(L_))

    # Table: cost-sensitivity winners
    systems = [("perishable", 0)] + [("durable", L) for L in cfg.lead_times]
    L_ = [r"\begin{table}[t]",
          r"\caption{Lowest-cost deployable model by scenario (calibrated quantiles). "
          r"Cell: winner, then the rank of TFT full among " +
          f"{cost_cal.loc[cost_cal['variant'].map(deployable), 'variant'].nunique()}" +
          r" deployable models.}", r"\label{tab:cost}", r"\centering\footnotesize",
          r"\begin{tabular}{l" + "c" * len(cfg.cost_ratios) + "}", r"\toprule",
          r"System \textbackslash{} $b/h$ & " + " & ".join(f"{r:g} ({r / (1 + r):.2f})"
                                                         for r in cfg.cost_ratios) + r" \\",
          r"\midrule"]
    for carry, L in systems:
        cells_txt = []
        for r in cfg.cost_ratios:
            g = cost_cal[(cost_cal["scenario"] == scen_name((carry, L, r))) & cost_cal["variant"].map(deployable)]
            win = g.sort_values("cost_per_sd").iloc[0]["variant"]
            fr = g.set_index("variant").loc["tft_full", "rank"] if "tft_full" in set(g["variant"]) else np.nan
            cells_txt.append(f"{SHORT[win]} ({int(fr)})")
        lab = "Perishable" if carry == "perishable" else f"Durable, $L={L}$"
        L_.append(f"{lab} & " + " & ".join(cells_txt) + r" \\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\\[3pt]\raggedright\scriptsize",
           r"Column header: shortage/holding cost ratio (critical ratio). Order-up-to policy with "
           r"daily review, lost sales, normal approximation from calibrated $P_{10}$/$P_{50}$/$P_{90}$.",
           r"\end{table}"]
    (assets / "tab_cost.tex").write_text("\n".join(L_))

    # Table: leakage audit
    sel = audits["selection"]
    ha = helper_audit
    L_ = [r"\begin{table}[t]", r"\caption{Leakage audit}", r"\label{tab:audit}",
          r"\centering\footnotesize",
          r"\begin{tabular}{>{\raggedright\arraybackslash}p{1.7cm}>{\raggedright\arraybackslash}p{5.9cm}}",
          r"\toprule", r"Check & Result \\", r"\midrule",
          r"Item selection & Ranked on " + f"{sel['selection_window_start']} to {sel['selection_window_end']}"
          + r" only; " + f"{sel['items_changed_by_fix']} of {sel['items_selected']}"
          + r" series differ from the full-period ranking used before. \\",
          r"Helper models & Refitted per origin; last training date $\leq$ cut-off at all " + f"{len(ha)}"
          + r" origins (asserted). \\",
          r"Missing values & Forward-fill only; no backward fill. \\",
          r"Weather & Climatology 1991--2010; observed weather encoder-only. \\",
          r"News, macro & Lagged 1 and 35 days; $z$-scores exclude the current day. \\",
          r"Recalibration & Validation window, disjoint from test. \\",
          r"Test windows & " + f"{len(origins)}" + r" non-overlapping; " +
          f"{sum(not o['previously_evaluated'] for o in origins)}" + r" never evaluated before. \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (assets / "tab_audit.tex").write_text("\n".join(L_))

    # Table: festival windows
    if len(fest_tab):
        fv = [v for v in ["seasonal_naive", "xgboost_direct", "tft_calendar", "tft_weather", "tft_full"]
              if v in set(fest_tab["variant"])]
        F = fest_tab.set_index("variant")
        fmt = lambda x: "--" if pd.isna(x) else f"{x:.1f}"
        L_ = [r"\begin{table}[t]", r"\caption{WMAPE (\%) around calendar events in the test windows}",
              r"\label{tab:events}", r"\centering\footnotesize", r"\begin{tabular}{lrrr}", r"\toprule",
              f"Model & Other ({fest_n['other']} d) & Events ({fest_n['event']} d) & "
              f"Moving ({fest_n['moving']} d) \\\\", r"\midrule"]
        for v in fv:
            L_.append(f"{SHORT[v]} & {fmt(F.loc[v, 'WMAPE_other'])} & {fmt(F.loc[v, 'WMAPE_event'])} & "
                      f"{fmt(F.loc[v, 'WMAPE_moving'])} \\\\")
        L_ += [r"\bottomrule", r"\end{tabular}", r"\\[3pt]\raggedright\scriptsize "
               r"Window: event day and the two days before. Moving: religious festivals whose "
               r"Gregorian date shifts every year (Lent, Purim, Easter, Pesach, Ramadan, Eid, "
               r"Chanukah), the M5 analogue of Diwali, Holi or Eid in India.", r"\end{table}"]
        (assets / "tab_events.tex").write_text("\n".join(L_))

    # ================= figures =================
    _figures(pooled, by_origin, cost_cal, test, variants, origins, assets)

    # ================= paper_numbers.tex =================
    P = pooled.set_index("variant")
    M["nSeries"] = str(test["id"].nunique())
    M["nOrigins"] = str(len(onames))
    M["nStores"] = str(len(set(store_of.values())))
    M["horizonDays"] = str(cfg.prediction_length)
    M["itemsPerStore"] = str(cfg.items_per_store)
    M["testDays"] = str(len(onames) * cfg.prediction_length)
    M["nCells"] = str(len(set(store_of.values())) * len(onames))
    M["bootReps"] = f"{cfg.bootstrap_reps:,}"
    M["originDates"] = ", ".join(o["origin_date"] for o in origins)
    M["firstTestWindow"] = origins[0]["test_window"]
    M["lastTestWindow"] = origins[-1]["test_window"]
    M["nUntouched"] = str(sum(not o["previously_evaluated"] for o in origins))
    n_seed_used = int(seed_pairs["n_seeds"].max()) if seed_pairs is not None and len(seed_pairs) else 1
    M["nSeeds"] = str(n_seed_used)
    M["tftFits"] = str(sum(1 for v in variants if v.startswith("tft")) * len(onames) * n_seed_used)
    if seed_pairs is not None and len(seed_pairs):
        tft_sd = seed_var.loc[seed_var["variant"].str.startswith("tft"), "wmape_sd"]
        M["seedSdMax"] = f"{tft_sd.max():.2f}"
        for _, r in seed_pairs.iterrows():
            M[f"seedAgree{r['key']}"] = f"{r['agree']}/{r['n_seeds']}"
            M[f"seedRange{r['key']}"] = f"[{r['d_min']:+.2f}, {r['d_max']:+.2f}]"
    for v in variants:
        mk = MACRO[v]
        M[f"wmape{mk}"] = f"{P.loc[v, 'WMAPE_%']:.2f}"
        M[f"mae{mk}"] = f"{P.loc[v, 'MAE']:.3f}"
        M[f"pin{mk}"] = f"{P.loc[v, 'Pinball']:.3f}"
        M[f"bias{mk}"] = f"{P.loc[v, 'Bias_%']:+.1f}"
        M[f"covRaw{mk}"] = f"{P.loc[v, 'Cov80_raw_%']:.1f}"
        M[f"covCal{mk}"] = f"{P.loc[v, 'Cov80_cal_%']:.1f}"
        M[f"belowNinetyRaw{mk}"] = f"{P.loc[v, 'Below90_raw_%']:.1f}"
        M[f"belowNinetyCal{mk}"] = f"{P.loc[v, 'Below90_cal_%']:.1f}"
    tft_dep = [v for v in variants if v.startswith("tft") and deployable(v)]
    if tft_dep:
        M["covRawMin"] = f"{P.loc[tft_dep, 'Cov80_raw_%'].min():.1f}"
        M["covRawMax"] = f"{P.loc[tft_dep, 'Cov80_raw_%'].max():.1f}"
        M["covCalMin"] = f"{P.loc[tft_dep, 'Cov80_cal_%'].min():.1f}"
        M["covCalMax"] = f"{P.loc[tft_dep, 'Cov80_cal_%'].max():.1f}"
    if {"tft_calendar", "tft_full"} <= set(variants):
        beats = sum(by_origin.set_index(["variant", "origin"]).loc[("tft_full", o), "WMAPE_%"]
                    < by_origin.set_index(["variant", "origin"]).loc[("tft_calendar", o), "WMAPE_%"]
                    for o in onames)
        M["originsFullBeatsCal"] = f"{beats} of {len(onames)}"
        rel = 100 * (P.loc["tft_full", "MAE"] - P.loc["tft_calendar", "MAE"]) / P.loc["tft_calendar", "MAE"]
        M["extRelMAE"] = f"{abs(rel):.1f}"; M["extRelDir"] = "lower" if rel < 0 else "higher"
    if {"seasonal_naive", "tft_full"} <= set(variants):
        rel = 100 * (P.loc["tft_full", "MAE"] - P.loc["seasonal_naive", "MAE"]) / P.loc["seasonal_naive", "MAE"]
        M["naiveRelMAE"] = f"{abs(rel):.1f}"; M["naiveRelDir"] = "lower" if rel < 0 else "higher"
    # matched oracle comparator -- a sentence that stays true whichever way the data fall
    if {"tft_calendar", "tft_weather", "tft_weather_oracle"} <= set(variants):
        g_clim = P.loc["tft_calendar", "WMAPE_%"] - P.loc["tft_weather", "WMAPE_%"]
        g_orc = P.loc["tft_calendar", "WMAPE_%"] - P.loc["tft_weather_oracle", "WMAPE_%"]
        M["gainClimAbs"] = f"{abs(g_clim):.2f}"; M["gainOracleAbs"] = f"{abs(g_orc):.2f}"
        if g_orc > 0.05 and g_clim > 0:
            M["captureSentence"] = (f"the deployable climatology variant recovers "
                                    f"{100 * min(g_clim / g_orc, 9.99):.0f}\\% of the gain the oracle "
                                    f"comparator obtains over the calendar reference")
        elif g_orc > 0.05:
            M["captureSentence"] = ("the oracle comparator improves on the calendar reference but the "
                                    "deployable climatology variant does not, so none of that gain is "
                                    "recovered without future weather")
        else:
            M["captureSentence"] = ("even the oracle comparator does not improve on the calendar "
                                    "reference, so no capture ratio is defined")
    for _, r in sig.iterrows():
        k = r["key"]
        M[f"d{k}"] = _sgn(r["dWMAPE_pts"])
        M[f"absd{k}"] = f"{abs(r['dWMAPE_pts']):.2f}"
        M[f"dir{k}"] = "lower" if r["dWMAPE_pts"] < 0 else "higher"
        M[f"ci{k}"] = f"[${r['ci_lo']:+.2f}$, ${r['ci_hi']:+.2f}$]"
        M[f"p{k}"] = _pmath(r["p_cluster_store_origin"])
        M[f"pdm{k}"] = _pmath(r["p_dm_hac"])
        M[f"pnaive{k}"] = _pmath(r["p_naive_wilcoxon"])
        M[f"wins{k}"] = f"{r['cells_won']} of {r['cells']}"
        M[f"dpin{k}"] = _sgn(r["dPinball_%"], 1)
        M[f"verdict{k}"] = _verdict(r["ci_lo"], r["ci_hi"])
    # festival windows
    if len(fest_tab):
        M["festDaysOther"] = str(fest_n["other"]); M["festDaysEvent"] = str(fest_n["event"])
        M["festDaysMoving"] = str(fest_n["moving"])
        F = fest_tab.set_index("variant")
        for v in F.index:
            for col, tag in (("WMAPE_other", "Other"), ("WMAPE_event", "Event"), ("WMAPE_moving", "Moving")):
                val = F.loc[v, col]
                M[f"wmape{tag}{MACRO[v]}"] = "n/a" if pd.isna(val) else f"{val:.1f}"
    for k, r in fest_pairs.items():
        M[f"d{k}"] = _sgn(r["dWMAPE_pts"]); M[f"absd{k}"] = f"{abs(r['dWMAPE_pts']):.2f}"
        M[f"ci{k}"] = f"[${r['ci_lo']:+.2f}$, ${r['ci_hi']:+.2f}$]"
        M[f"p{k}"] = _pmath(r["p_cluster_store_origin"]); M[f"wins{k}"] = f"{r['cells_won']} of {r['cells']}"
        M[f"verdict{k}"] = _verdict(r["ci_lo"], r["ci_hi"])
    # cost grid
    dep_cost = cost_cal[cost_cal["variant"].map(deployable)]
    winners = dep_cost.loc[dep_cost.groupby("scenario")["cost_per_sd"].idxmin(), ["scenario", "variant"]]
    wc = winners["variant"].value_counts()
    M["costScenarios"] = str(winners["scenario"].nunique())
    M["costDistinctWinners"] = str(len(wc))
    M["costWinnerList"] = ", ".join(f"{_esc(LABELS[v]).replace(' (ref.)', '')} ({n})" for v, n in wc.items())
    M["costWinsFull"] = str(int(wc.get("tft_full", 0)))
    M["costRankingStable"] = ("the same model is cheapest in every scenario" if len(wc) == 1
                              else "the cheapest model changes with the scenario")
    if not dcost.empty:
        M["costFullBeatsCal"] = str(int((dcost["dcost_full_minus_cal"] < 0).sum()))
        M["costFullBeatsCalSig"] = str(int((dcost["ci_hi"] < 0).sum()))
        M["costCalBeatsFullSig"] = str(int((dcost["ci_lo"] > 0).sum()))
    fr = dep_cost[dep_cost["variant"] == "tft_full"]["rank"]
    if len(fr):
        M["fullRankBest"] = str(int(fr.min())); M["fullRankWorst"] = str(int(fr.max()))
    raw_w = cost_raw[cost_raw["variant"].map(deployable)]
    raw_w = raw_w.loc[raw_w.groupby("scenario")["cost_per_sd"].idxmin(), ["scenario", "variant"]]
    agree = (winners.set_index("scenario")["variant"] == raw_w.set_index("scenario")["variant"]).sum()
    M["costWinnerAgreeRaw"] = f"{int(agree)} of {winners['scenario'].nunique()}"
    for v in ("tft_full", "seasonal_naive", "tft_calendar"):
        if v in base_cost.index:
            M[f"fillBase{MACRO[v]}"] = f"{base_cost.loc[v, 'fill_%']:.2f}"
            M[f"costBase{MACRO[v]}"] = f"{base_cost.loc[v, 'cost_per_sd']:.3f}"
            M[f"invBase{MACRO[v]}"] = f"{base_cost.loc[v, 'inv_per_sd']:.2f}"
    # currency-free business deltas at the reference scenario (percent, with direction)
    for a_, b_, tag in (("tft_full", "seasonal_naive", "FullNaive"), ("tft_full", "tft_calendar", "FullCal")):
        if a_ in base_cost.index and b_ in base_cost.index:
            for col, nm in (("cost_per_sd", "cost"), ("inv_per_sd", "inv")):
                rel = 100 * (base_cost.loc[a_, col] - base_cost.loc[b_, col]) / max(base_cost.loc[b_, col], 1e-9)
                M[f"{nm}Rel{tag}"] = f"{abs(rel):.1f}"
                M[f"{nm}Rel{tag}Dir"] = "lower" if rel < 0 else "higher"
            M[f"fillDiff{tag}"] = f"{abs(base_cost.loc[a_, 'fill_%'] - base_cost.loc[b_, 'fill_%']):.2f}"
            M[f"fillDiff{tag}Dir"] = ("higher" if base_cost.loc[a_, "fill_%"] >= base_cost.loc[b_, "fill_%"]
                                      else "lower")
    # audits
    M["selChanged"] = str(sel["items_changed_by_fix"])
    M["selTotal"] = str(sel["items_selected"])
    M["selOverlapPct"] = f"{sel['overlap_pct']:.1f}"
    M["selWindow"] = f"{sel['selection_window_start']} to {sel['selection_window_end']}"
    M["priceItemDaysChanged"] = f"{price['item_days_price_changed_pct'].mean():.1f}"
    M["priceSeriesChanged"] = f"{price['series_with_any_change_pct'].mean():.1f}"
    g = audits.get("gate")
    if g:
        M["gateDays"] = str(g["days"]); M["gateSingle"] = str(g["single_source_alert_days"])
        M["gateCorrob"] = str(g["corroborated_days"])
        M["gateReduction"] = (f"{g['alert_reduction_pct']:.0f}" if g["alert_reduction_pct"] is not None
                              else "n/a")
        M["gateSources"] = str(g["n_sources"])
    imp = audits.get("importance")
    if imp is not None and len(imp):
        dec = imp[imp["part"] == "decoder"].nlargest(3, "importance_pct")
        M["decTopThree"] = ", ".join(f"\\texttt{{{_esc(v)}}}" for v in dec["variable"])
        wx = imp[(imp["part"] == "decoder") & imp["variable"].str.contains("clim|wx_mult")]
        M["decWxShare"] = f"{wx['importance_pct'].sum():.1f}"

    # fallbacks: the paper must compile even if a run skipped a source or a variant
    defaults = {"gateDays": "n/a", "gateSingle": "n/a", "gateCorrob": "n/a",
                "gateReduction": "n/a", "gateSources": "0", "decTopThree": "n/a",
                "decWxShare": "n/a", "captureSentence": "the oracle comparison was not run",
                "gainClimAbs": "n/a", "gainOracleAbs": "n/a", "extRelMAE": "n/a",
                "extRelDir": "", "naiveRelMAE": "n/a", "naiveRelDir": "",
                "originsFullBeatsCal": "n/a", "costFullBeatsCal": "n/a",
                "costFullBeatsCalSig": "n/a", "costCalBeatsFullSig": "n/a",
                "fullRankBest": "n/a", "fullRankWorst": "n/a"}
    for tag in ("FullNaive", "FullCal"):
        for nm in ("cost", "inv"):
            defaults[f"{nm}Rel{tag}"] = "n/a"; defaults[f"{nm}Rel{tag}Dir"] = ""
        defaults[f"fillDiff{tag}"] = "n/a"; defaults[f"fillDiff{tag}Dir"] = ""
    for k in ("festDaysOther", "festDaysEvent", "festDaysMoving", "driftYears", "diwaliSpan",
              "diwaliEarliest", "diwaliLatest", "holiSpan", "dussehraSpan", "stateHolMin",
              "stateHolMax", "stateOnlyMin", "stateOnlyMax", "statesCompared"):
        defaults[k] = "n/a"
    for key in ("FestFullVsCal", "FestWxVsCal", "MovFullVsCal", "MovCalVsXgb"):
        for pre in ("d", "absd", "ci", "p", "wins"):
            defaults[f"{pre}{key}"] = "n/a"
        defaults[f"verdict{key}"] = "could not be evaluated (too few festival days)"
    for v in MACRO.values():
        for tag in ("Other", "Event", "Moving"):
            defaults[f"wmape{tag}{v}"] = "n/a"
    for key, *_ in PAIRS:
        for pre in ("d", "absd", "dir", "ci", "p", "pdm", "pnaive", "wins", "dpin"):
            defaults[f"{pre}{key}"] = "n/a"
        defaults[f"verdict{key}"] = "was not evaluated"
        defaults[f"seedAgree{key}"] = "n/a"
        defaults[f"seedRange{key}"] = "n/a"
    defaults["seedSdMax"] = "n/a"
    for v in MACRO.values():
        for pre in ("wmape", "mae", "pin", "bias", "covRaw", "covCal", "belowNinetyRaw",
                    "belowNinetyCal", "fillBase", "costBase", "invBase"):
            defaults[f"{pre}{v}"] = "n/a"
    for k, v in defaults.items():
        M.setdefault(k, v)

    lines = ["% Auto-generated by run_pipeline.py -- do not edit by hand.",
             "% Every number quoted in the paper comes from this file."]
    for k, v in M.items():
        assert k.isalpha(), k
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (assets / "paper_numbers.tex").write_text("\n".join(lines) + "\n")
    return {"pooled": pooled, "sig": sig, "cost": cost_cal, "macros": M}


def _figures(pooled, by_origin, cost, test, variants, origins, assets: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    ink, accent, muted = "#2b2b2b", "#2f6db5", "#9aa5b1"
    pal = {"seasonal_naive": "#9aa5b1", "xgboost_direct": "#7f8c99", "tft_calendar": "#2b2b2b",
           "tft_weather": "#2f6db5", "tft_weather_oracle": "#2f6db5", "tft_full": "#c0782f",
           "tft_full_oracle": "#c0782f", "tft_weather_news": "#6a8f3f",
           "tft_full_price_unknown": "#8a5a9e"}

    # Fig: WMAPE by origin
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    names = [o["name"] for o in origins]
    for v in [v for v in ["seasonal_naive", "xgboost_direct", "tft_calendar", "tft_weather",
                          "tft_weather_oracle", "tft_full"] if v in variants]:
        g = by_origin[by_origin["variant"] == v].set_index("origin").loc[names]
        ax.plot(names, g["WMAPE_%"], marker="o", ms=3, lw=1.2, color=pal[v],
                ls="--" if "oracle" in v else "-", label=SHORT[v])
    ax.set_ylabel("WMAPE (%)"); ax.legend(fontsize=6, frameon=False, ncol=3, loc="upper center",
                                          bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout(); fig.savefig(assets / "fig_origins.png", dpi=300); plt.close(fig)

    # Fig: coverage raw vs calibrated
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    vv = [v for v in variants if deployable(v)]
    x = np.arange(len(vv)); P = pooled.set_index("variant")
    ax.bar(x - 0.18, P.loc[vv, "Cov80_raw_%"], 0.36, color=muted, label="raw")
    ax.bar(x + 0.18, P.loc[vv, "Cov80_cal_%"], 0.36, color=accent, label="conformal")
    ax.axhline(80, color=ink, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([SHORT[v] for v in vv], rotation=30, ha="right")
    ax.set_ylabel("P10-P90 coverage (%)"); ax.set_ylim(50, 100)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(assets / "fig_calibration.png", dpi=300); plt.close(fig)

    # Fig: cost-rank heatmap
    dep = cost[cost["variant"].map(deployable)]
    piv = dep.pivot(index="variant", columns="scenario", values="rank")
    order_s = list(dict.fromkeys(cost["scenario"]))
    piv = piv[order_s].loc[[v for v in variants if v in piv.index]]
    fig, ax = plt.subplots(figsize=(7.0, 2.0))
    im = ax.imshow(piv.to_numpy(), cmap="Blues_r", aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.iat[i, j]
            ax.text(j, i, int(val), ha="center", va="center", fontsize=6,
                    color="white" if val <= 2 else ink)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([SHORT[v] for v in piv.index])
    lab = [s.replace("perishable", "P").replace("durable", "D").replace("|", " ") for s in order_s]
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=45, ha="right", fontsize=6)
    ax.set_title("Cost rank by scenario (1 = cheapest; P/D = perishable/durable, L = lead time, "
                 "r = shortage/holding)", fontsize=7, loc="left")
    fig.tight_layout(); fig.savefig(assets / "fig_cost_ranks.png", dpi=300); plt.close(fig)


def importance_figure(imp: pd.DataFrame, out: Path, top: int = 12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, part in zip(axes, ("encoder", "decoder")):
        g = imp[imp["part"] == part].nlargest(top, "importance_pct").iloc[::-1]
        colors = ["#2f6db5" if any(k in v for k in ("wx", "clim", "anom", "heat", "cold", "rain"))
                  else "#c0782f" if any(k in v for k in ("epu", "gpr", "gdelt", "news", "gas", "unemp"))
                  else "#9aa5b1" for v in g["variable"]]
        ax.barh(g["variable"], g["importance_pct"], color=colors)
        ax.set_title(f"{part} variable selection weight (%)", fontsize=8, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "blue = weather   orange = news/macro   grey = calendar/history/price",
             fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(Path(out) / "fig_variable_importance.png", dpi=300); plt.close(fig)


def availability_latex(avail: pd.DataFrame, path: Path):
    """Compact IEEE-column table: which inputs the decoder may see over the horizon."""
    names = {"calendar": "Calendar, price, SNAP, holidays", "history": "Sales history",
             "weather": "Weather", "news": "News, geopolitics, macro", "anomaly": "LSTM anomaly"}
    lines = [r"\begin{table}[t]", r"\caption{Covariate availability at the forecast origin}",
             r"\label{tab:availability}", r"\centering\footnotesize",
             r"\begin{tabular}{>{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{3.5cm}"
             r">{\raggedright\arraybackslash}p{1.7cm}}", r"\toprule",
             r"Group & Source & TFT role \\", r"\midrule"]
    for (grp, role), g in avail.groupby(["group", "tft_role"], sort=False):
        src = {("calendar", "known"): "M5 calendar \\& planned prices; Nager.Date",
               ("history", "unknown"): "M5 sales",
               ("weather", "known"): "ERA5 1991--2010 climatology; XGBoost multiplier",
               ("weather", "unknown"): "ERA5 observed (Open-Meteo); anomalies",
               ("news", "unknown"): "FRED EPU, daily GPR, GDELT (lag 1\\,d); FRED macro (lag 35\\,d)",
               ("anomaly", "unknown"): "LSTM autoencoder"}.get((grp, role), grp)
        mark = "Decoder" if role == "known" else "Encoder only"
        label = names.get(grp, grp) + (" (climatology)" if grp == "weather" and role == "known"
                                       else " (observed)" if grp == "weather" else "")
        lines.append(f"{label} & {src} & {mark} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\\[3pt]\raggedright\scriptsize "
              r"Decoder: known for every lead $1..H$. Oracle variants move observed weather to the "
              r"decoder; the price-unknown variant moves planned price to encoder-only.", r"\end{table}"]
    path.write_text("\n".join(lines))
