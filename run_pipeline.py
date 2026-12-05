"""V3 pipeline: rolling-origin backtest -> matched ablation -> calibrated, clustered,
cost-robust evaluation -> paper assets.

Examples
--------
# offline check that everything runs (synthetic data, ~5 minutes on CPU)
python run_pipeline.py --smoke-test

# full M5 run on a Colab GPU (4 origins x 9 variants x 3 seeds; ~3x a single-seed run)
# an existing single-seed out-dir is reused: only seeds 43 and 44 are trained
python run_pipeline.py --out-dir /content/drive/MyDrive/tft_v3

# shorter run if time is tight (3 origins, 150 items/store, fewer epochs, 2 seeds)
python run_pipeline.py --fast --out-dir /content/drive/MyDrive/tft_v3_fast

# re-run only the evaluation from saved predictions (no training)
python run_pipeline.py --only-eval --out-dir /content/drive/MyDrive/tft_v3

The run is RESUMABLE: every (origin, variant) prediction file is saved as it
finishes, and a restart with the same --out-dir skips completed work. Point
--out-dir at Google Drive so a Colab disconnect loses nothing.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from src import evaluate, features, models
from src.config import Config


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--smoke-test", action="store_true", help="synthetic data, no network")
    ap.add_argument("--fast", action="store_true", help="3 origins, 150 items/store, 10 epochs")
    ap.add_argument("--only-eval", action="store_true", help="rebuild reports from saved predictions")
    ap.add_argument("--out-dir", help="output folder (use Google Drive on Colab)")
    ap.add_argument("--origins", type=int, help="number of rolling origins (default 4)")
    ap.add_argument("--items", type=int, help="items per store (default 200)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seeds", type=int, help="training seeds per TFT/XGBoost variant (default 3)")
    ap.add_argument("--variants", nargs="+")
    ap.add_argument("--gdelt", action="store_true", help="add GDELT 1.0 state-level tone")
    ap.add_argument("--gdelt-mode", choices=["files", "bigquery"])
    ap.add_argument("--fred-key", help="optional FRED API key")
    ap.add_argument("--no-weather", action="store_true")
    ap.add_argument("--no-news", action="store_true")
    ap.add_argument("--force", action="store_true", help="reuse an out-dir despite a config change")
    return ap.parse_args()


FINGERPRINT_SKIP = {"variants", "out_dir", "cache_dir", "m5_dir", "fred_api_key", "bootstrap_reps",
                    "cost_ratios", "lead_times", "holding_cost_per_unit_day", "conformal_bucket_days",
                    "dm_hac_lag", "num_workers", "n_seeds"}   # evaluation-only / speed-only settings may change without retraining


def seeded(variant: str) -> bool:
    """Learned models get one fit per seed; the seasonal naive is deterministic."""
    return variant != "seasonal_naive"


def pred_path(out: Path, origin: str, variant: str, seed: int, cfg: Config) -> Path:
    """Base seed keeps the original name, so earlier single-seed runs are reused."""
    suffix = "" if seed == cfg.seed else f"_s{seed}"
    return out / "preds" / f"{origin}_{variant}{suffix}.parquet"


def seed_average(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Average each quantile over seeds (a mean of sorted quantiles stays sorted)."""
    keys = ["variant", "origin", "split", "id", "time_idx", "lead"]
    return (per_seed.groupby(keys, sort=False, as_index=False)
                    [["actual", "q10", "q50", "q90"]].mean())


def main():
    a = parse_args()
    cfg = Config.smoke() if a.smoke_test else (Config.fast() if a.fast else Config())
    over = {}
    if a.out_dir: over["out_dir"] = Path(a.out_dir)
    if a.origins: over["n_origins"] = a.origins
    if a.items: over["items_per_store"] = a.items
    if a.epochs: over["max_epochs"] = a.epochs
    if a.seeds: over["n_seeds"] = a.seeds
    if a.variants: over["variants"] = tuple(a.variants)
    if a.gdelt: over["use_gdelt"] = True
    if a.gdelt_mode: over["gdelt_mode"] = a.gdelt_mode
    if a.fred_key: over["fred_api_key"] = a.fred_key
    if a.no_weather: over["use_weather"] = False
    if a.no_news: over.update(use_epu=False, use_gpr=False, use_gdelt=False, use_macro=False)
    cfg = replace(cfg, **over)
    out = cfg.out_dir
    (out / "preds").mkdir(parents=True, exist_ok=True)
    (out / "audit").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---------------- guard against resuming with a different config ----------------
    fp = json.dumps({k: str(v) for k, v in asdict(cfg).items() if k not in FINGERPRINT_SKIP},
                    sort_keys=True, indent=1)
    fp_path = out / "config_fingerprint.json"
    if fp_path.exists() and fp_path.read_text() != fp and not a.force:
        raise SystemExit(f"{out} holds results from a different configuration. "
                         "Use a new --out-dir, or --force if you know the change is harmless.")
    fp_path.write_text(fp)

    # ---------------- base table (cached) ----------------
    base_path, sel_path = out / "base_table.parquet", out / "audit" / "selection.json"
    if base_path.exists() and sel_path.exists():
        print("Loading cached base table")
        base = pd.read_parquet(base_path)
        origins = features.make_origins(base, cfg)
        sel_audit = json.loads(sel_path.read_text())
    else:
        base, origins, sel_audit = features.build_base_table(cfg)
        base.to_parquet(base_path)
        sel_path.write_text(json.dumps(sel_audit, indent=2))
    store_of = dict(base.drop_duplicates("id")[["id", "store_id"]].itertuples(index=False))

    avail = features.availability_table()
    avail = avail[avail["feature"].isin(base.columns) | avail["group"].isin(["anomaly"])
                  | avail["feature"].str.startswith("wx_mult")]
    avail.to_csv(out / "table_feature_availability.csv", index=False)
    (out / "paper_assets").mkdir(exist_ok=True)
    evaluate.availability_latex(avail, out / "paper_assets" / "tab_availability.tex")
    price = features.price_audit(base, origins)

    print(f"\nBase table: {len(base):,} rows, {base['id'].nunique()} series, "
          f"{base['date'].min().date()} -> {base['date'].max().date()}")
    for o in origins:
        print(f"  {o['name']}: train <= {o['train_end_date'].date()} | val {o['val_window']} | "
              f"test {o['test_window']}{'  (V2 window)' if o['previously_evaluated'] else ''}")

    # ---------------- corroboration gate over the latest training window ----------------
    gate = None
    if "news_gate" in base:
        tr = base[base["date"] <= origins[-1]["train_end_date"]]
        tr = tr.drop_duplicates(["state_id", "date"] if "gdelt_tone_z" in base else ["date"])
        single, gated = int(tr["news_single_source_alert"].sum()), int(tr["news_gate"].sum())
        n_src = sum(c in base and base[c].nunique() > 1 for c in ("epu_z", "gpr_z", "gdelt_tone_z"))
        gate = {"days": len(tr), "single_source_alert_days": single, "corroborated_days": gated,
                "alert_reduction_pct": 100 * (1 - gated / single) if single else None,
                "n_sources": n_src}
        print("Corroboration gate:", gate)

    # ---------------- rolling-origin ablation (resumable) ----------------
    seeds = [cfg.seed + i for i in range(max(1, cfg.n_seeds))]
    jobs = [(v, s) for v in cfg.variants for s in (seeds if seeded(v) else [cfg.seed])]
    n_tft = sum(v.startswith("tft") for v, _ in jobs)
    print(f"\nPlan: {len(origins)} origins x {len(cfg.variants)} variants, {len(seeds)} seed(s) "
          f"({n_tft * len(origins)} TFT fits). Completed work is skipped on restart.")
    helper_audits, imp_path = [], out / "table_variable_importance.csv"
    for o in origins:
        need = [(v, s) for v, s in jobs if not pred_path(out, o["name"], v, s, cfg).exists()]
        a_path = out / "audit" / f"helpers_{o['name']}.json"
        if not need and a_path.exists():
            helper_audits.append(json.loads(a_path.read_text()))
            continue
        if a.only_eval:
            raise SystemExit(f"--only-eval: missing predictions for {o['name']}: {need}")
        print(f"\n=== {o['name']}  (origin {o['origin_date']}) ===")
        df_o, h_audit = features.attach_helpers(base, o, cfg)
        a_path.write_text(json.dumps(h_audit, indent=2)); helper_audits.append(h_audit)
        for v, s in need:
            t1 = time.time()
            if v == "seasonal_naive":
                val, te = models.seasonal_naive(df_o, o, cfg)
            elif v == "xgboost_direct":
                val, te = models.xgboost_direct(df_o, o, cfg, seed=s)
            else:
                model, val, te, test_dl, info = models.train_tft(df_o, o, cfg, v, out, seed=s)
                tag = pred_path(out, o["name"], v, s, cfg).stem
                (out / "audit" / f"features_{tag}.json").write_text(json.dumps(info, indent=1))
                if v == "tft_full" and o is origins[-1] and s == cfg.seed:
                    imp = models.variable_importance(model, test_dl)
                    imp.to_csv(imp_path, index=False)
                    evaluate.importance_figure(imp, out / "paper_assets")
            frame = pd.concat([val.assign(split="val"), te.assign(split="test")], ignore_index=True)
            frame = frame.assign(variant=v, origin=o["name"])
            frame.to_parquet(pred_path(out, o["name"], v, s, cfg))
            print(f"  {v:<24} seed {s}  test WMAPE {evaluate.wmape(te['actual'], te['q50']):6.2f}%   "
                  f"({(time.time() - t1) / 60:.1f} min)")

    per_seed = pd.concat([pd.read_parquet(pred_path(out, o["name"], v, s, cfg)).assign(seed=s)
                          for o in origins for v, s in jobs], ignore_index=True)
    preds = seed_average(per_seed)
    calendar = base[["time_idx", "date", "event_name_1", "event_type_1"]].drop_duplicates("time_idx")
    audits = {"seeds": per_seed if len(seeds) > 1 else None, "selection": sel_audit, "helpers": helper_audits, "price": price, "gate": gate,
              "calendar": calendar,
              "importance": pd.read_csv(imp_path) if imp_path.exists() else None}
    print("\nBuilding reports (conformal recalibration, clustered inference, cost grid)...")
    rep = evaluate.build_reports(preds, origins, store_of, cfg, out, audits)

    # ---------------- run manifest (reproducibility) ----------------
    import lightning, pytorch_forecasting, torch, xgboost
    manifest = {
        "config": {k: str(v) for k, v in asdict(cfg).items() if k != "fred_api_key"},
        "origins": [{k: str(v) for k, v in o.items()} for o in origins],
        "selection_audit": sel_audit,
        "helper_audits": helper_audits,
        "corroboration_gate": gate,
        "data_vintage_note": "External series are cached under cache_dir on first fetch; "
                             "archive that folder with these outputs to fix the vintage.",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "pytorch_forecasting": pytorch_forecasting.__version__,
                     "lightning": lightning.__version__, "xgboost": xgboost.__version__,
                     "pandas": pd.__version__},
        "seeds": seeds,
        "runtime_min": round((time.time() - t0) / 60, 1),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    pd.set_option("display.width", 170)
    print("\n" + rep["pooled"][["variant", "WMAPE_%", "MAE", "Bias_%", "Pinball", "Cov80_raw_%",
                                "Cov80_cal_%"]].round(2).to_string(index=False))
    print("\n" + rep["sig"][["key", "dWMAPE_pts", "ci_lo", "ci_hi", "cells_won", "cells",
                             "p_cluster_store_origin", "p_naive_wilcoxon"]].round(4).to_string(index=False))
    print(f"\nPaper assets (upload this folder to Overleaf): {out / 'paper_assets'}")


if __name__ == "__main__":
    main()
