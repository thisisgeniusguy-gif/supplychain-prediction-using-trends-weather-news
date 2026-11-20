"""End-to-end pipeline: fetch signals -> build features -> run ablation -> write paper tables.

Examples
--------
# offline check that everything runs (synthetic data, ~2 minutes on CPU)
python run_pipeline.py --smoke-test

# full M5 run on Colab GPU (default config)
python run_pipeline.py

# 90-day horizon experiment, with GDELT state-level news
python run_pipeline.py --horizon 90 --gdelt

# only some variants
python run_pipeline.py --variants seasonal_naive tft_calendar tft_full
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, replace

import pandas as pd

from src import evaluate, features, models
from src.config import Config
from src.sources import m5


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke-test", action="store_true", help="synthetic data, no network")
    ap.add_argument("--horizon", type=int, help="forecast horizon in days (default 28)")
    ap.add_argument("--items", type=int, help="items per store (default 200)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--variants", nargs="+")
    ap.add_argument("--gdelt", action="store_true", help="add GDELT 1.0 state-level tone")
    ap.add_argument("--gdelt-mode", choices=["files", "bigquery"])
    ap.add_argument("--fred-key", help="optional FRED API key")
    ap.add_argument("--no-weather", action="store_true")
    ap.add_argument("--no-news", action="store_true")
    return ap.parse_args()


def main():
    a = parse_args()
    cfg = Config.smoke() if a.smoke_test else Config()
    over = {}
    if a.horizon: over["prediction_length"] = a.horizon
    if a.items: over["items_per_store"] = a.items
    if a.epochs: over["max_epochs"] = a.epochs
    if a.variants: over["variants"] = tuple(a.variants)
    if a.gdelt: over["use_gdelt"] = True
    if a.gdelt_mode: over["gdelt_mode"] = a.gdelt_mode
    if a.fred_key: over["fred_api_key"] = a.fred_key
    if a.no_weather: over["use_weather"] = False
    if a.no_news: over.update(use_epu=False, use_gpr=False, use_gdelt=False, use_macro=False)
    cfg = replace(cfg, **over)
    if not cfg.smoke_test:
        m5.download_m5(cfg)
    out = cfg.out_dir
    t0 = time.time()

    # ---------------- features ----------------
    df, split = features.build_master_table(cfg)
    df.to_parquet(out / "master_feature_table.parquet")
    avail = features.availability_table()
    avail = avail[avail["feature"].isin(df.columns)]
    avail.to_csv(out / "table_feature_availability.csv", index=False)
    evaluate.availability_latex(avail, out / "table_feature_availability.tex")
    print(f"\nMaster table: {len(df):,} rows, {df['id'].nunique()} series, "
          f"{df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"Split: train decoders <= {split['train_end_date'].date()}, "
          f"val = next {cfg.prediction_length} days, test = last {cfg.prediction_length} days")

    # corroboration-gate statistics over the training window (for the paper)
    gate_stats = None
    if "news_gate" in df:
        tr = df[df["time_idx"] <= split["train_cut"]].drop_duplicates("date")
        single, gated = int(tr["news_single_source_alert"].sum()), int(tr["news_gate"].sum())
        gate_stats = {"days": len(tr), "single_source_alert_days": single,
                      "corroborated_days": gated,
                      "alert_reduction_%": 100 * (1 - gated / single) if single else None}
        print("Corroboration gate:", gate_stats)

    # ---------------- ablation ----------------
    all_preds, meta = {}, {}
    for v in cfg.variants:
        print(f"\n=== {v} ===")
        if v == "seasonal_naive":
            all_preds[v] = models.seasonal_naive(df, split, cfg)
        elif v == "xgboost_direct":
            all_preds[v] = models.xgboost_direct(df, split, cfg)
        else:
            model, test_dl, preds, info = models.train_tft(df, split, cfg, v, out)
            all_preds[v], meta[v] = preds, info
            if v == "tft_full":
                imp = models.variable_importance(model, test_dl)
                imp.to_csv(out / "table_variable_importance.csv", index=False)
                evaluate.importance_figure(imp, out)
        all_preds[v].to_csv(out / f"preds_{v}.csv", index=False)
        print(f"  WMAPE {evaluate.wmape(all_preds[v]['actual'], all_preds[v]['q50']):.2f}%")

    table = evaluate.build_reports(all_preds, cfg, out, gate_stats)

    # ---------------- run manifest (reproducibility) ----------------
    import lightning, pytorch_forecasting, torch, xgboost
    manifest = {
        "config": {k: (str(v) if not isinstance(v, (int, float, bool, type(None), list, tuple))
                       else v) for k, v in asdict(cfg).items()},
        "split": {k: str(v) for k, v in split.items()},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "pytorch_forecasting": pytorch_forecasting.__version__,
                     "lightning": lightning.__version__, "xgboost": xgboost.__version__,
                     "pandas": pd.__version__},
        "variant_features": meta,
        "runtime_min": round((time.time() - t0) / 60, 1),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    pd.set_option("display.width", 160)
    print("\n" + table[["variant", "WMAPE_%", "RMSE", "Bias_%", "Coverage_P10_P90_%",
                        "FillRate_%"]].round(2).to_string(index=False))
    print(f"\nAll outputs in ./{out}/  (LaTeX table: table_ablation.tex)")


if __name__ == "__main__":
    main()
