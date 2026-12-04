"""Feature engineering for one-week-ahead demand forecasting.

Every feature for week t only uses information available at the end of week t-1,
so there is no leakage from the future.
"""

import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 4, 8]
WINDOWS = [4, 8]


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    g = df.groupby("StockCode")["demand"]

    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(1)
    for w in WINDOWS:
        df[f"roll_mean_{w}"] = shifted.groupby(df["StockCode"]).transform(lambda s, w=w: s.rolling(w).mean())
        df[f"roll_std_{w}"] = shifted.groupby(df["StockCode"]).transform(lambda s, w=w: s.rolling(w).std())
    # share of the last 8 weeks with zero sales: captures intermittent demand
    df["zero_share_8"] = shifted.eq(0).groupby(df["StockCode"]).transform(lambda s: s.rolling(8).mean())
    # long-run product level, using only the past (expanding mean)
    df["product_mean"] = shifted.groupby(df["StockCode"]).transform(lambda s: s.expanding().mean())

    # last week's price relative to the product's typical price (promotions / price changes)
    price_prev = df.groupby("StockCode")["avg_price"].shift(1)
    # (the reference price is the median of past weeks only, so future prices never leak in)
    past_median = price_prev.groupby(df["StockCode"]).transform(lambda s: s.expanding().median())
    df["price_ratio"] = price_prev / past_median
    df["customers_lag_1"] = df.groupby("StockCode")["n_customers"].shift(1)

    # calendar
    df["week_of_year"] = df["week"].dt.isocalendar().week.astype(int)
    df["month"] = df["week"].dt.month
    df["weeks_to_christmas"] = (
        (pd.to_datetime(df["week"].dt.year.astype(str) + "-12-25") - df["week"]).dt.days // 7
    ).clip(lower=0)
    df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)
    return df


FEATURES = (
    [f"lag_{k}" for k in LAGS]
    + [f"roll_mean_{w}" for w in WINDOWS]
    + [f"roll_std_{w}" for w in WINDOWS]
    + [
        "zero_share_8",
        "product_mean",
        "price_ratio",
        "customers_lag_1",
        "month",
        "weeks_to_christmas",
        "week_sin",
        "week_cos",
    ]
)
