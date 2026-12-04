"""Rolling-origin backtest of weekly demand forecasting models.

For each of the last N weeks, every model is trained only on earlier weeks and then
forecasts that week (one step ahead). This mirrors how a planner would use the model.

Models compared:
    - Naive: next week = last week
    - Moving average: next week = mean of the last 4 weeks
    - Linear Regression and Ridge on log-demand
    - LightGBM (gradient-boosted trees) with a Tweedie loss on raw demand
    - Ensemble: average of Ridge and LightGBM

Usage:
    python src/train.py
"""

import json
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_transactions, weekly_demand  # noqa: E402
from features import FEATURES, add_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
MODELS = ROOT / "models"
N_TEST_WEEKS = 8
MIN_HISTORY = 8  # weeks of history a row needs before it is used for training
RANDOM_STATE = 42


# ---------- metrics ----------
def wape(y, yhat):
    """Weighted absolute percentage error: total absolute error / total actual demand."""
    return np.abs(y - yhat).sum() / np.abs(y).sum()


def bias(y, yhat):
    """Positive = over-forecasting, negative = under-forecasting (as a share of demand)."""
    return (yhat - y).sum() / np.abs(y).sum()


# ---------- models ----------
# Demand-scale features are log-transformed so linear models see roughly linear relationships
# with the log-demand target (otherwise a single bulk order produces absurd extrapolations).
LOG_FEATURES = [f for f in FEATURES if f.startswith(("lag_", "roll_", "product_mean", "customers_"))]


def model_matrix(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES].clip(lower=0))
    return X


def make_models():
    linear = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
    # Tweedie loss models the raw (non-negative, zero-heavy) demand directly, avoiding the
    # downward bias you get when back-transforming log predictions.
    gbm = lgb.LGBMRegressor(
        objective="tweedie",
        tweedie_variance_power=1.3,
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    return {"Linear Regression": linear, "Ridge": ridge, "LightGBM": gbm}


def clip_outliers(train: pd.DataFrame) -> pd.Series:
    """Cap each product's training demand at its 99th percentile.

    The data contains a few one-off bulk orders (e.g. 74,000 units in one week) that would
    otherwise dominate the fit. Caps are computed from training rows only.
    """
    caps = train.groupby("StockCode")["demand"].transform(lambda s: s.quantile(0.99))
    return train["demand"].clip(upper=caps)


def backtest(df: pd.DataFrame) -> pd.DataFrame:
    weeks = sorted(df["week"].unique())
    test_weeks = weeks[-N_TEST_WEEKS:]
    usable = df[df.groupby("StockCode").cumcount() >= MIN_HISTORY]
    rows = []
    for t in test_weeks:
        train = usable[usable["week"] < t]
        test = df[df["week"] == t].copy()
        y_clip = clip_outliers(train)
        X_train, X_test = model_matrix(train[FEATURES]), model_matrix(test[FEATURES])

        test["Naive"] = test["lag_1"].fillna(0)
        test["Moving average (4w)"] = test["roll_mean_4"].fillna(test["lag_1"]).fillna(0)
        for name, model in make_models().items():
            if name == "LightGBM":  # trained on raw demand with Tweedie loss
                model.fit(X_train, y_clip)
                test[name] = np.clip(model.predict(X_test), 0, None)
            else:  # linear models trained on log-demand
                model.fit(X_train, np.log1p(y_clip))
                test[name] = np.clip(np.expm1(model.predict(X_test)), 0, None)
        # simple average: Ridge is accurate but under-forecasts, LightGBM is nearly unbiased
        test["Ensemble (Ridge + LightGBM)"] = (test["Ridge"] + test["LightGBM"]) / 2
        rows.append(test)
        print(f"  backtest week {pd.Timestamp(t).date()} done")
    return pd.concat(rows)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    print("Loading and preparing data ...")
    panel = weekly_demand(load_transactions())
    df = add_features(panel)
    print(f"Panel: {panel['StockCode'].nunique()} products x {panel['week'].nunique()} weeks")

    print("Running rolling-origin backtest ...")
    preds = backtest(df)
    model_names = [
        "Naive",
        "Moving average (4w)",
        "Linear Regression",
        "Ridge",
        "LightGBM",
        "Ensemble (Ridge + LightGBM)",
    ]
    y = preds["demand"].values
    results = {
        m: {
            "WAPE": round(float(wape(y, preds[m].values)), 4),
            "MAE": round(float(np.mean(np.abs(y - preds[m].values))), 2),
            "Bias": round(float(bias(y, preds[m].values)), 4),
        }
        for m in model_names
    }
    best = min(results, key=lambda m: results[m]["WAPE"])
    naive_wape = results["Naive"]["WAPE"]
    summary = {
        "test_weeks": [str(pd.Timestamp(w).date()) for w in sorted(preds["week"].unique())],
        "n_products": int(panel["StockCode"].nunique()),
        "results": results,
        "best_model": best,
        "wape_improvement_vs_naive": round(1 - results[best]["WAPE"] / naive_wape, 4),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2))
    preds[["StockCode", "week", "demand"] + model_names].to_csv(REPORTS / "backtest_predictions.csv", index=False)

    print(pd.DataFrame(results).T.to_string())
    print(f"Best model: {best} ({summary['wape_improvement_vs_naive']:.0%} lower WAPE than naive)")

    # ---------- figures ----------
    order = sorted(model_names, key=lambda m: results[m]["WAPE"], reverse=True)
    colors = ["#2a6f97" if m == best else "#a9c5d9" for m in order]
    plt.figure(figsize=(8, 4))
    plt.barh(order, [results[m]["WAPE"] for m in order], color=colors)
    for i, m in enumerate(order):
        plt.text(results[m]["WAPE"] + 0.005, i, f"{results[m]['WAPE']:.1%}", va="center")
    plt.xlim(0, max(results[m]["WAPE"] for m in order) * 1.15)
    plt.xlabel("WAPE (lower is better)")
    plt.title(f"Backtest over the last {N_TEST_WEEKS} weeks")
    plt.tight_layout()
    plt.savefig(FIGS / "model_comparison.png", dpi=150)
    plt.close()

    total = preds.groupby("week")[["demand"] + model_names].sum()
    plt.figure(figsize=(8, 4))
    plt.plot(total.index, total["demand"], "k-o", label="Actual", linewidth=2)
    for m, style in [("Naive", "--"), ("LightGBM", ":"), (best, "-")]:
        plt.plot(total.index, total[m], style, label=m)
    plt.ylabel("Units (all 200 products)")
    plt.title("Total weekly demand: actual vs one-week-ahead forecasts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGS / "forecast_vs_actual.png", dpi=150)
    plt.close()

    # ---------- final model on all data ----------
    usable = df[df.groupby("StockCode").cumcount() >= MIN_HISTORY]
    final = make_models()["LightGBM"].fit(model_matrix(usable[FEATURES]), clip_outliers(usable))
    imp = pd.Series(final.booster_.feature_importance("gain"), index=FEATURES).sort_values()
    imp = imp / imp.sum()
    plt.figure(figsize=(7, 5))
    imp.plot.barh(color="#2a6f97")
    plt.title("LightGBM feature importance (share of total gain)")
    plt.tight_layout()
    plt.savefig(FIGS / "feature_importance.png", dpi=150)
    plt.close()
    with open(MODELS / "lightgbm_weekly_demand.pkl", "wb") as f:
        pickle.dump(
            {"model": final, "features": FEATURES, "target": "weekly units (tweedie)", "log_features": LOG_FEATURES}, f
        )
    print("Saved model, metrics and figures.")


if __name__ == "__main__":
    main()
