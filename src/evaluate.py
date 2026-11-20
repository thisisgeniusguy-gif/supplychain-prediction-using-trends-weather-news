"""Metrics, significance tests, inventory simulation, paper-ready tables and figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


# --------------------------------------------------------------------------
# Accuracy metrics
# --------------------------------------------------------------------------
def wmape(a, f):
    return 100 * np.abs(a - f).sum() / max(np.abs(a).sum(), 1e-9)


def pinball(a, q, tau):
    d = a - q
    return np.mean(np.maximum(tau * d, (tau - 1) * d))


def metrics_frame(p: pd.DataFrame) -> dict:
    a, f = p["actual"].to_numpy(), p["q50"].to_numpy()
    nz = a > 0
    return {
        "WMAPE_%": wmape(a, f),
        "MAPE_nonzero_%": 100 * np.mean(np.abs(a[nz] - f[nz]) / a[nz]) if nz.any() else np.nan,
        "RMSE": float(np.sqrt(np.mean((a - f) ** 2))),
        "MAE": float(np.mean(np.abs(a - f))),
        "Bias_%": 100 * (f.sum() - a.sum()) / max(a.sum(), 1e-9),
        "Coverage_P10_P90_%": 100 * np.mean((a >= p["q10"]) & (a <= p["q90"])),
        "Pinball_mean": float(np.mean([pinball(a, p["q10"], .1), pinball(a, p["q50"], .5),
                                       pinball(a, p["q90"], .9)])),
    }


def lead_buckets(H: int, tier1: int) -> list[tuple[str, int, int]]:
    b = [(f"lead 1-{min(tier1, H)}", 1, min(tier1, H))]
    if H > tier1:
        b.append((f"lead {tier1 + 1}-{min(28, H)}", tier1 + 1, min(28, H)))
    if H > 28:
        b.append((f"lead 29-{H}", 29, H))
    return b


# --------------------------------------------------------------------------
# Significance: paired Wilcoxon signed-rank on per-series absolute error
# --------------------------------------------------------------------------
def paired_test(p_a: pd.DataFrame, p_b: pd.DataFrame) -> float:
    from scipy.stats import wilcoxon
    ea = p_a.assign(e=lambda x: (x.actual - x.q50).abs()).groupby("id")["e"].mean()
    eb = p_b.assign(e=lambda x: (x.actual - x.q50).abs()).groupby("id")["e"].mean()
    j = pd.concat([ea, eb], axis=1, keys=["a", "b"]).dropna()
    if len(j) < 10 or np.allclose(j.a, j.b):
        return np.nan
    return float(wilcoxon(j.a, j.b).pvalue)


# --------------------------------------------------------------------------
# Inventory simulation (assumptions stated explicitly for the paper)
# --------------------------------------------------------------------------
def inventory_sim(p: pd.DataFrame, cfg: Config, level: str = "q90") -> dict:
    """Daily order-up-to policy with zero lead time and no carry-over
    (perishable / fresh-replenishment assumption). Stock each day = forecast level."""
    stock, a = p[level].to_numpy(), p["actual"].to_numpy()
    served = np.minimum(stock, a)
    over, short = np.maximum(stock - a, 0), np.maximum(a - stock, 0)
    return {
        "FillRate_%": 100 * served.sum() / max(a.sum(), 1e-9),
        "Excess_units_per_series_day": over.mean(),
        "Cost_$_per_series_day": (cfg.holding_cost_per_unit_day * over
                                  + cfg.stockout_cost_per_unit * short).mean(),
    }


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------
LABELS = {
    "seasonal_naive": "Seasonal naive (7-day)",
    "xgboost_direct": "XGBoost direct (quantile)",
    "tft_calendar": "TFT: calendar + price",
    "tft_weather": "TFT: + weather (strict)",
    "tft_weather_news": "TFT: + news/geo/macro",
    "tft_full": "TFT: full multi-signal",
    "tft_full_oracle_weather": "TFT: full + oracle weather$^\\dagger$",
}


def build_reports(all_preds: dict[str, pd.DataFrame], cfg: Config, out: Path,
                  gate_stats: dict | None = None) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    ref = "tft_calendar" if "tft_calendar" in all_preds else next(iter(all_preds))
    rows, by_lead = [], []
    for v, p in all_preds.items():
        r = {"variant": v, **metrics_frame(p), **inventory_sim(p, cfg),
             "p_vs_" + ref: paired_test(p, all_preds[ref]) if v != ref else np.nan}
        rows.append(r)
        for name, lo, hi in lead_buckets(cfg.prediction_length, cfg.weather_forecast_days):
            sub = p[(p["lead"] >= lo) & (p["lead"] <= hi)]
            by_lead.append({"variant": v, "bucket": name, **metrics_frame(sub)})
    table = pd.DataFrame(rows)
    lead_tbl = pd.DataFrame(by_lead)
    table.to_csv(out / "table_ablation.csv", index=False)
    lead_tbl.to_csv(out / "table_by_lead.csv", index=False)
    _latex_ablation(table, out / "table_ablation.tex", ref)
    _figures(table, lead_tbl, all_preds, out)
    if gate_stats:
        pd.DataFrame([gate_stats]).to_csv(out / "corroboration_gate_stats.csv", index=False)
    return table


def _latex_ablation(t: pd.DataFrame, path: Path, ref: str):
    lines = [
        r"\begin{table}[t]", r"\caption{Ablation on M5 test window (single origin per series)}",
        r"\label{tab:ablation}", r"\centering\footnotesize", r"\begin{tabular}{lrrrrr}",
        r"\toprule", r"Model & WMAPE\% & RMSE & Cov.\% & Fill\% & $p$ \\", r"\midrule"]
    best = t.loc[~t.variant.str.contains("oracle"), "WMAPE_%"].min()
    for _, r in t.iterrows():
        w = f"{r['WMAPE_%']:.1f}"
        if np.isclose(r["WMAPE_%"], best):
            w = r"\textbf{" + w + "}"
        p = r.get("p_vs_" + ref, np.nan)
        ps = "--" if pd.isna(p) else ("$<$0.001" if p < 1e-3 else f"{p:.3f}")
        lines.append(f"{LABELS.get(r.variant, r.variant)} & {w} & {r['RMSE']:.2f} & "
                     f"{r['Coverage_P10_P90_%']:.1f} & {r['FillRate_%']:.1f} & {ps} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\\[2pt]\raggedright\scriptsize Cov.: share of actuals inside P10--P90. "
              r"Fill: fill rate when stocking to P90 (zero lead time, no carry-over). "
              rf"$p$: Wilcoxon signed-rank on per-series MAE vs.\ {LABELS.get(ref, ref)}. "
              r"$^\dagger$Upper bound: uses observed future weather; not deployable.",
              r"\end{table}"]
    path.write_text("\n".join(lines))


def _figures(t: pd.DataFrame, lead_tbl: pd.DataFrame, preds: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    ink, accent, muted = "#2b2b2b", "#2f6db5", "#9aa5b1"

    # Fig A: ablation WMAPE
    fig, ax = plt.subplots(figsize=(6, 3))
    order = t.sort_values("WMAPE_%", ascending=False)
    colors = [muted if "oracle" in v else (accent if v == order.loc[~order.variant.str.contains(
        "oracle"), "variant"].iloc[-1] else "#7f8c99") for v in order.variant]
    ax.barh([LABELS.get(v, v).replace("$^\\dagger$", " (upper bound)") for v in order.variant],
            order["WMAPE_%"], color=colors)
    for y, val in enumerate(order["WMAPE_%"]):
        ax.text(val, y, f" {val:.1f}", va="center", color=ink, fontsize=8)
    ax.set_xlabel("WMAPE (%) - lower is better")
    fig.tight_layout(); fig.savefig(out / "fig_ablation_wmape.png", dpi=200); plt.close(fig)

    # Fig B: accuracy by lead bucket (shows weather value decaying with lead)
    fig, ax = plt.subplots(figsize=(6, 3))
    for v, g in lead_tbl.groupby("variant", sort=False):
        ax.plot(g["bucket"], g["WMAPE_%"], marker="o", lw=1.5,
                label=LABELS.get(v, v).replace("$^\\dagger$", " (UB)"))
    ax.set_ylabel("WMAPE (%)"); ax.legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(out / "fig_wmape_by_lead.png", dpi=200); plt.close(fig)

    # Fig C: example forecasts with P10-P90 band for the best deployable model
    best = t.loc[~t.variant.str.contains("oracle")].sort_values("WMAPE_%").variant.iloc[0]
    p = preds[best]
    ids = p.groupby("id")["actual"].sum().sort_values(ascending=False).index[:3]
    fig, axes = plt.subplots(3, 1, figsize=(6, 5.5), sharex=True)
    for ax, sid in zip(axes, ids):
        g = p[p["id"] == sid]
        ax.fill_between(g["lead"], g["q10"], g["q90"], color=accent, alpha=.2, lw=0, label="P10-P90")
        ax.plot(g["lead"], g["q50"], color=accent, lw=1.6, label="P50")
        ax.plot(g["lead"], g["actual"], color=ink, lw=1, ls="--", label="actual")
        ax.set_title(sid, fontsize=8, loc="left"); ax.set_ylabel("units")
    axes[0].legend(fontsize=7, frameon=False, ncol=3)
    axes[-1].set_xlabel("forecast lead (days)")
    fig.tight_layout(); fig.savefig(out / "fig_example_forecasts.png", dpi=200); plt.close(fig)


def importance_figure(imp: pd.DataFrame, out: Path, top: int = 12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.5))
    for ax, part in zip(axes, ("encoder", "decoder")):
        g = imp[imp["part"] == part].nlargest(top, "importance_pct").iloc[::-1]
        colors = ["#2f6db5" if any(k in v for k in ("wx", "clim", "anom", "heat", "cold", "rain"))
                  else "#c0782f" if any(k in v for k in ("epu", "gpr", "gdelt", "news", "gas", "unemp"))
                  else "#9aa5b1" for v in g["variable"]]
        ax.barh(g["variable"], g["importance_pct"], color=colors)
        ax.set_title(f"{part} variable selection weight (%)", fontsize=8, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "blue = weather   orange = news/macro   grey = calendar/history",
             fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_variable_importance.png", dpi=200); plt.close(fig)


def availability_latex(avail: pd.DataFrame, path: Path):
    """Compact IEEE-column table: which inputs the decoder may see over the horizon."""
    names = {"calendar": "Calendar, price, SNAP, holidays", "history": "Sales history",
             "weather": "Weather", "news": "News, geopolitics, macro", "anomaly": "LSTM anomaly"}
    lines = [r"\begin{table}[t]", r"\caption{Covariate availability at the forecast origin}",
             r"\label{tab:availability}", r"\centering\footnotesize",
             r"\begin{tabular}{p{2.1cm}p{1.9cm}cc}", r"\toprule",
             r"Group & Source & Lead 1--14 & Lead 15--H \\", r"\midrule"]
    for (grp, role), g in avail.groupby(["group", "tft_role"], sort=False):
        src = {("calendar", "known"): "M5 calendar \\& prices; Nager.Date",
               ("history", "unknown"): "M5 sales",
               ("weather", "known"): "ERA5 1991--2010 climatology; XGBoost multiplier",
               ("weather", "unknown"): "ERA5 observed (Open-Meteo); anomalies",
               ("news", "unknown"): "FRED EPU, daily GPR, GDELT; FRED macro (lagged)",
               ("anomaly", "unknown"): "LSTM autoencoder"}.get((grp, role), grp)
        mark = "known" if role == "known" else "encoder only"
        label = names.get(grp, grp) + (" (climatology)" if grp == "weather" and role == "known"
                                       else " (observed)" if grp == "weather" else "")
        lines.append(f"{label} & {src} & {mark} & {mark} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines))
