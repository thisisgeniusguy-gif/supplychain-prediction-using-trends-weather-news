"""Fast offline checks (no network, no GPU). Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd

from src import evaluate, india
from src.sources.news_signals import corroboration_gate, trailing_z


def test_wmape_and_pinball():
    a = np.array([10.0, 0.0, 5.0])
    assert evaluate.wmape(a, a) == 0
    assert np.isclose(evaluate.wmape(a, a + 1), 100 * 3 / 15)
    # pinball at tau=0.9: under-forecast costs 0.9/unit, over-forecast 0.1/unit
    assert np.allclose(evaluate.pinball_vec(np.array([2.0, 0.0]), np.array([1.0, 1.0]), 0.9), [0.9, 0.1])


def test_conformal_adjust_is_non_crossing_and_non_negative():
    rng = np.random.default_rng(0)
    n = 280

    def frame():
        q50 = rng.uniform(0, 10, n)
        return pd.DataFrame({"lead": np.tile(np.arange(1, 29), n // 28),
                             "actual": q50 + rng.normal(0, 3, n),
                             "q10": q50 - 1, "q50": q50, "q90": q50 + 1})

    out = evaluate.conformal_adjust(frame(), frame(), bucket_days=7)
    q = out[["q10c", "q50c", "q90c"]].to_numpy()
    assert (q >= 0).all()
    assert (np.diff(q, axis=1) >= 0).all()
    # intervals that were too narrow (+-1 vs noise sd 3) must widen
    assert (out["q90c"] - out["q10c"]).mean() > 2


def test_trailing_z_uses_no_future_information():
    s = pd.Series(np.r_[np.zeros(50), 100.0, np.zeros(10)])
    z = trailing_z(s, window=30)
    assert (z.iloc[:50] == 0).all()   # the spike cannot leak backwards


def test_corroboration_gate_needs_two_sources():
    z = pd.DataFrame({"epu_z": [3.0, 3.0, 0.0], "gpr_z": [0.0, 2.5, 0.0]})
    g = corroboration_gate(z, z_threshold=2.0, min_sources=2)
    assert g["news_single_source_alert"].tolist() == [1, 1, 0]
    assert g["news_gate"].tolist() == [0, 1, 0]


def test_india_calendar_helpers():
    drift = india.festival_drift(years=range(2015, 2020))
    assert not drift.empty and (drift["span_days"] > 0).all()   # festivals move across years
    het = india.state_heterogeneity(2016, states=("MH", "TN"))
    assert (het["holidays"] > 0).all()


def _toy_preds(variant, seed, bias):
    n = 56
    y = np.arange(n, dtype=float) % 7 + 1
    return pd.DataFrame({"variant": variant, "origin": "O1", "split": "test", "id": "a",
                         "time_idx": np.arange(n), "lead": np.arange(n) % 28 + 1, "actual": y,
                         "q10": y + bias - 1, "q50": y + bias, "q90": y + bias + 1, "seed": seed})


def test_seed_average_and_stability():
    from run_pipeline import seed_average
    per_seed = pd.concat([_toy_preds("tft_calendar", 42, 1.0), _toy_preds("tft_calendar", 43, -1.0),
                          _toy_preds("tft_weather", 42, 0.5), _toy_preds("tft_weather", 43, 0.5)])
    avg = seed_average(per_seed)
    cal = avg[avg["variant"] == "tft_calendar"]
    assert len(cal) == 56 and np.allclose(cal["q50"], cal["actual"])   # +1 and -1 cancel
    var, pairs = evaluate.seed_stability(per_seed, avg, ["tft_calendar", "tft_weather"])
    row = pairs.set_index("key").loc["WxVsCal"]
    # each seed: weather misses by 0.5, calendar by 1 -> weather better (delta < 0);
    # but the calendar seed-average is perfect -> ensemble delta > 0, so no seed agrees
    assert row["n_seeds"] == 2 and row["d_ensemble"] > 0
    assert row["d_max"] < 0 and row["agree"] == 0
    assert var.set_index("variant").loc["tft_calendar", "wmape_sd"] == 0
