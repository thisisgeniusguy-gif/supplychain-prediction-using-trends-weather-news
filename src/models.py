"""TFT variants (matched ablation grid) and baselines, for one forecast origin.

Every function takes an origin dict from features.make_origins() and returns
predictions for BOTH the validation window (used for split-conformal
recalibration) and the test window.

Oracle variants move OBSERVED weather into the decoder. They are experimental
comparators -- the value of perfect weather foreknowledge for this architecture,
horizon and dataset -- not a ceiling on every possible weather model.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .features import FEATURE_REGISTRY, KNOWN_CATEGORICALS, STATIC_CATEGORICALS

VARIANT_GROUPS = {
    "tft_calendar": ["calendar", "history"],
    "tft_weather": ["calendar", "history", "weather"],
    "tft_weather_oracle": ["calendar", "history", "weather"],
    "tft_weather_news": ["calendar", "history", "weather", "news"],
    "tft_full": ["calendar", "history", "weather", "news", "anomaly"],
    "tft_full_oracle": ["calendar", "history", "weather", "news", "anomaly"],
    "tft_full_price_unknown": ["calendar", "history", "weather", "news", "anomaly"],
}
ORACLE_TO_KNOWN = ["wx_obs_tmean", "wx_obs_tmax", "wx_obs_precip", "wx_obs_snow", "anom_tmean",
                   "anom_tmax", "anom_precip", "heatwave_flag", "coldsnap_flag",
                   "heavy_rain_flag", "wx_mult_obs"]
PRICE_FEATURES = ["log_price", "price_rel_28"]


def variant_features(variant: str, df: pd.DataFrame) -> tuple[list[str], list[str]]:
    groups = VARIANT_GROUPS[variant]
    known = [f for f, (g, r, *_) in FEATURE_REGISTRY.items()
             if g in groups and r == "known" and f in df]
    unknown = [f for f, (g, r, *_) in FEATURE_REGISTRY.items()
               if g in groups and r == "unknown" and f in df]
    if "oracle" in variant:                       # observed weather -> decoder
        moved = [f for f in ORACLE_TO_KNOWN if f in unknown]
        unknown = [f for f in unknown if f not in moved]
        known = known + moved
    if variant.endswith("price_unknown"):         # planned price -> encoder only
        moved = [f for f in PRICE_FEATURES if f in known]
        known = [f for f in known if f not in moved]
        unknown = unknown + moved
    # drop constant columns (e.g. a source switched off) - they carry no signal
    known = [f for f in known if df[f].nunique() > 1]
    unknown = [f for f in unknown if df[f].nunique() > 1]
    return known, unknown


# --------------------------------------------------------------------------
# TFT
# --------------------------------------------------------------------------
def make_datasets(df: pd.DataFrame, o: dict, cfg: Config, variant: str):
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer

    known, unknown = variant_features(variant, df)
    H = cfg.prediction_length
    training = TimeSeriesDataSet(
        df[df["time_idx"] <= o["train_cut"]],
        time_idx="time_idx",
        target="sales",
        group_ids=["id"],
        min_encoder_length=cfg.encoder_length // 2,
        max_encoder_length=cfg.encoder_length,
        min_prediction_length=H,
        max_prediction_length=H,
        static_categoricals=STATIC_CATEGORICALS,
        time_varying_known_categoricals=KNOWN_CATEGORICALS,
        time_varying_known_reals=["time_idx"] + known,
        time_varying_unknown_reals=["sales"] + unknown,
        target_normalizer=GroupNormalizer(groups=["id"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )
    # validation: one window per series whose decoder is (train_cut, val_cut]
    validation = TimeSeriesDataSet.from_dataset(
        training, df[df["time_idx"] <= o["val_cut"]], predict=True, stop_randomization=True)
    # test: one window per series whose decoder is (val_cut, test_end]
    test = TimeSeriesDataSet.from_dataset(
        training, df[df["time_idx"] <= o["test_end"]], predict=True, stop_randomization=True)
    return training, validation, test, known, unknown


def train_tft(df, o: dict, cfg: Config, variant: str, out_dir: Path, seed: int | None = None):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from pytorch_forecasting import QuantileLoss, TemporalFusionTransformer

    seed = cfg.seed if seed is None else seed
    pl.seed_everything(seed, workers=True)
    tag = f"{o['name']}_{variant}" + ("" if seed == cfg.seed else f"_s{seed}")
    training, validation, test, known, unknown = make_datasets(df, o, cfg, variant)
    print(f"  [{o['name']}] {variant}: {len(known)} known reals, {len(unknown)} unknown reals, "
          f"{len(training):,} training windows")

    # Batches are built in background workers so the GPU never waits for the CPU.
    # Sampling stays in the main process, so the batch sequence is unchanged.
    w = cfg.num_workers
    train_dl = training.to_dataloader(train=True, batch_size=cfg.batch_size, num_workers=w,
                                      persistent_workers=w > 0, pin_memory=w > 0)
    val_dl = validation.to_dataloader(train=False, batch_size=cfg.batch_size * 4, num_workers=0)
    test_dl = test.to_dataloader(train=False, batch_size=cfg.batch_size * 4, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=cfg.learning_rate,
        hidden_size=cfg.hidden_size,
        attention_head_size=cfg.attention_heads,
        dropout=cfg.dropout,
        hidden_continuous_size=cfg.hidden_continuous_size,
        loss=QuantileLoss(quantiles=list(cfg.quantiles)),
        log_interval=-1,
        reduce_on_plateau_patience=2,
    )
    ck_dir = out_dir / "checkpoints" / tag
    shutil.rmtree(ck_dir, ignore_errors=True)        # no stale "best" from earlier runs
    ckpt = ModelCheckpoint(dirpath=ck_dir, monitor="val_loss", mode="min", save_top_k=1,
                           filename="best")
    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs,
        accelerator="auto",
        gradient_clip_val=0.1,
        limit_train_batches=cfg.limit_train_batches,
        callbacks=[EarlyStopping(monitor="val_loss", patience=cfg.early_stop_patience, mode="min"),
                   ckpt],
        logger=CSVLogger(out_dir / "logs", name=tag),
        enable_model_summary=False,
        log_every_n_steps=10,
        deterministic=False,
    )
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)

    best = tft
    if ckpt.best_model_path:
        try:
            best = TemporalFusionTransformer.load_from_checkpoint(ckpt.best_model_path)
        except Exception as e:     # Lightning >=2.6 weights_only quirks: fall back to last epoch
            print(f"  (checkpoint reload failed: {e}; using final weights)")

    out = {}
    for name, dl in (("val", val_dl), ("test", test_dl)):
        # build trainer_kwargs fresh each call: predict() appends its callback to the
        # dict in place, so a reused dict makes the second call return a raw list
        pred = best.predict(dl, mode="quantiles", return_index=True, return_y=True,
                            trainer_kwargs=dict(accelerator="auto", logger=False,
                                                enable_progress_bar=False))
        q = pred.output.detach().cpu().numpy()             # (n_series, H, n_quantiles)
        y = pred.y[0].detach().cpu().numpy()               # (n_series, H)
        out[name] = _to_long(pred.index.reset_index(drop=True), q, y)
    shutil.rmtree(ck_dir, ignore_errors=True)            # keep disk use flat across 30+ fits
    return best, out["val"], out["test"], test_dl, {
        "known": known, "unknown": unknown, "epochs_run": trainer.current_epoch}


def _to_long(idx: pd.DataFrame, q: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    H = q.shape[1]
    lead = np.tile(np.arange(1, H + 1), len(idx))
    out = pd.DataFrame({
        "id": np.repeat(idx["id"].to_numpy(), H),
        "time_idx": np.repeat(idx["time_idx"].to_numpy(), H) + lead - 1,
        "lead": lead,
        "actual": y.reshape(-1),
        "q10": q[..., 0].reshape(-1),
        "q50": q[..., q.shape[2] // 2].reshape(-1),
        "q90": q[..., -1].reshape(-1),
    })
    for c in ("q10", "q50", "q90"):
        out[c] = out[c].clip(lower=0)
    return out


def variable_importance(model, test_dl) -> pd.DataFrame:
    raw = model.predict(test_dl, mode="raw", return_x=True,
                        trainer_kwargs=dict(accelerator="auto", logger=False,
                                            enable_progress_bar=False))
    interp = model.interpret_output(raw.output, reduction="sum")
    rows = []
    for part, names in (("static", model.static_variables),
                        ("encoder", model.encoder_variables),
                        ("decoder", model.decoder_variables)):
        w = interp[f"{part}_variables"].detach().cpu().numpy()
        w = 100 * w / w.sum()
        rows += [{"part": part, "variable": n, "importance_pct": float(v)}
                 for n, v in zip(names, w)]
    return pd.DataFrame(rows).sort_values(["part", "importance_pct"], ascending=[True, False])


# --------------------------------------------------------------------------
# Baselines (same origin protocol as the TFT)
# --------------------------------------------------------------------------
def _seasonal_naive_from(df: pd.DataFrame, origin: int, resid_cut: int, H: int) -> pd.DataFrame:
    """Repeat the last observed week from `origin`; quantiles from the series' own
    weekly-naive residuals up to `resid_cut` (empirical 10th / 90th percentiles)."""
    rows = []
    for sid, g in df.groupby("id"):
        s = g.set_index("time_idx")["sales"]
        point = np.resize(s.loc[origin - 6:origin].to_numpy(), H)
        tr = s.loc[:resid_cut]
        resid = (tr - tr.shift(7)).dropna().to_numpy()
        lo, hi = np.percentile(resid, [10, 90]) if len(resid) else (0, 0)
        rows.append(pd.DataFrame({"id": sid, "time_idx": np.arange(origin + 1, origin + H + 1),
                                  "lead": np.arange(1, H + 1),
                                  "actual": s.loc[origin + 1:origin + H].to_numpy(),
                                  "q10": np.clip(point + lo, 0, None), "q50": point,
                                  "q90": np.clip(point + hi, 0, None)}))
    return pd.concat(rows, ignore_index=True)


def seasonal_naive(df: pd.DataFrame, o: dict, cfg: Config):
    H = cfg.prediction_length
    return (_seasonal_naive_from(df, o["train_cut"], o["train_cut"], H),
            _seasonal_naive_from(df, o["val_cut"], o["train_cut"], H))


def xgboost_direct(df: pd.DataFrame, o: dict, cfg: Config, seed: int | None = None):
    """Direct multi-horizon XGBoost with quantile objective, fitted on targets up to
    train_cut. Only lags >= H are used, so every feature is known at the origin."""
    from xgboost import XGBRegressor

    H = cfg.prediction_length
    d = df.sort_values(["id", "time_idx"]).copy()
    g = d.groupby("id")["sales"]
    lag_cols = []
    for L in (H, H + 7, H + 14, 2 * H):
        d[f"lag_{L}"] = g.shift(L); lag_cols.append(f"lag_{L}")
    d["lagroll7"] = g.transform(lambda s: s.shift(H).rolling(7, min_periods=1).mean())
    d["lagroll28"] = g.transform(lambda s: s.shift(H).rolling(28, min_periods=1).mean())
    for c in ("item_id", "store_id", "cat_id", "dept_id"):
        d[c + "_code"] = d[c].astype("category").cat.codes
    X_cols = lag_cols + ["lagroll7", "lagroll28", "dow", "dom", "month", "weekofyear", "snap",
                         "log_price", "price_rel_28", "item_id_code", "store_id_code",
                         "cat_id_code", "dept_id_code"]
    X_cols = [c for c in X_cols if c in d]
    tr = d[(d["time_idx"] <= o["train_cut"]) & d[lag_cols[-1]].notna()]
    model = XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(cfg.quantiles),
                         n_estimators=500, max_depth=7, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, tree_method="hist",
                         random_state=cfg.seed if seed is None else seed, n_jobs=-1)
    model.fit(tr[X_cols], tr["sales"])

    def _pred(lo, hi):
        te = d[(d["time_idx"] > lo) & (d["time_idx"] <= hi)]
        q = np.sort(np.clip(model.predict(te[X_cols]), 0, None), axis=1)  # no quantile crossing
        return pd.DataFrame({"id": te["id"].to_numpy(), "time_idx": te["time_idx"].to_numpy(),
                             "lead": te["time_idx"].to_numpy() - lo,
                             "actual": te["sales"].to_numpy(),
                             "q10": q[:, 0], "q50": q[:, len(cfg.quantiles) // 2], "q90": q[:, -1]})

    return _pred(o["train_cut"], o["val_cut"]), _pred(o["val_cut"], o["test_end"])
