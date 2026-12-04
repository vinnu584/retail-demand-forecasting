"""Basic checks for the data pipeline and features (run with: pytest)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import FEATURES, add_features  # noqa: E402
from train import bias, wape  # noqa: E402


def toy_panel():
    weeks = pd.date_range("2011-01-03", periods=12, freq="7D")
    return pd.DataFrame(
        {
            "StockCode": ["A"] * 12 + ["B"] * 12,
            "week": list(weeks) * 2,
            "demand": list(range(1, 13)) + [0, 5] * 6,
            "avg_price": 2.0,
            "n_customers": 3,
        }
    )


def test_features_exist():
    df = add_features(toy_panel())
    assert set(FEATURES).issubset(df.columns)


def test_lag_uses_only_past():
    df = add_features(toy_panel())
    a = df[df["StockCode"] == "A"].reset_index(drop=True)
    # lag_1 at week t must equal demand at week t-1, never the current week
    assert np.isnan(a.loc[0, "lag_1"])
    assert (a["lag_1"].iloc[1:].values == a["demand"].iloc[:-1].values).all()
    # rolling mean at week 4 = mean of weeks 0..3
    assert a.loc[4, "roll_mean_4"] == a["demand"].iloc[0:4].mean()


def test_lags_do_not_cross_products():
    df = add_features(toy_panel())
    b = df[df["StockCode"] == "B"].reset_index(drop=True)
    assert np.isnan(b.loc[0, "lag_1"])


def test_metrics():
    y = np.array([10, 20, 30])
    assert wape(y, y) == 0
    assert np.isclose(wape(y, np.array([0, 20, 30])), 10 / 60)
    assert bias(y, y * 1.1) > 0


def test_future_demand_never_changes_past_features():
    panel = toy_panel()
    base = add_features(panel)
    shocked = panel.copy()
    cut = panel["week"].sort_values().unique()[8]
    shocked.loc[shocked["week"] >= cut, "demand"] *= 100
    shocked.loc[shocked["week"] >= cut, "avg_price"] *= 3
    after = add_features(shocked)
    lag_cols = [c for c in FEATURES if c.startswith(("lag_", "roll_", "zero_share", "product_mean", "price_ratio"))]
    mask = base["week"] == cut
    pd.testing.assert_frame_equal(
        base.loc[mask, lag_cols].reset_index(drop=True), after.loc[mask, lag_cols].reset_index(drop=True)
    )


def test_outlier_cap_is_per_product():
    from train import clip_outliers

    train = pd.DataFrame({"StockCode": ["A"] * 100 + ["B"] * 100, "demand": [1.0] * 99 + [1000.0] + [50.0] * 100})
    capped = clip_outliers(train)
    assert capped.iloc[99] < 1000  # bulk order of product A is capped
    assert (capped.iloc[100:] == 50).all()  # product B untouched
