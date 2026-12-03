# 📦 Retail Demand Forecasting: from linear regression to gradient boosting

![CI](https://github.com/vinnu584/retail-demand-forecasting/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/python-3.11-blue) ![LightGBM](https://img.shields.io/badge/LightGBM-4.x-informational) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Forecasts **next week's demand for 200 products** of a UK online retailer, and compares simple baselines, linear models, LightGBM and an ensemble in a realistic **rolling-origin backtest**.

![Model comparison](reports/figures/model_comparison.png)

## Business question

A planner has to decide every week how many units of each product to stock. Ordering too much ties up cash and warehouse space; ordering too little loses sales. **How much better than "same as last week" can a model forecast next week's demand per product?**

## Data

- [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail): 541,909 transactions from a UK online gift retailer, Dec 2010 – Dec 2011. The script downloads it automatically from a public mirror.
- Cleaning: removed cancellations, returns, zero-price rows and non-product codes (postage, fees, manual adjustments).
- Aggregated to a **product × week panel**: the top 200 products by revenue × 53 weeks = 10,600 rows. Weeks without sales are filled with 0.
- Demand is **volatile and intermittent**: the median product-week sells 72 units, but a single bulk order reached 74,215 units.

## Approach

**1. Features (all leakage-free: week *t* only uses data up to week *t-1*)**
- Lags (1, 2, 3, 4, 8 weeks) and rolling mean/std (4 and 8 weeks)
- Share of zero-sales weeks (captures intermittent demand) and the product's long-run average
- Price relative to the product's usual price, and last week's number of buying customers
- Calendar: month, cyclical week-of-year, weeks until Christmas

**2. Models**

| Model | Idea |
|---|---|
| Naive | next week = last week (the baseline to beat) |
| Moving average | mean of the last 4 weeks |
| Linear Regression / Ridge | linear models on log-demand with log-scaled lag features; Ridge adds L2 regularisation |
| LightGBM | gradient-boosted trees with a **Tweedie loss**, suited to zero-heavy, non-negative counts |
| Ensemble | average of Ridge and LightGBM |

**3. Evaluation: rolling-origin backtest.** For each of the last 8 weeks, every model is retrained only on earlier weeks and forecasts that week. Bulk-order outliers are capped at each product's 99th percentile, using training data only.

**Metrics:** **WAPE** (total absolute error ÷ total demand, so a 5-unit error counts the same for every product) and **bias** (do we systematically over- or under-forecast?).

## Results (8-week backtest, 200 products)

| Model | WAPE ↓ | MAE (units) | Bias |
|---|---|---|---|
| Naive | 61.3% | 147.0 | +0.1% |
| Moving average (4w) | 52.6% | 126.2 | −4.8% |
| Linear Regression | 49.5% | 118.8 | −23.8% |
| Ridge | 49.5% | 118.6 | −22.8% |
| LightGBM (Tweedie) | 51.3% | 123.0 | −6.8% |
| **Ensemble (Ridge + LightGBM)** | **49.0%** | **117.6** | −14.8% |

The ensemble cuts forecast error by **20% versus the naive baseline**.

![Forecast vs actual](reports/figures/forecast_vs_actual.png)

### What I learned

- **Accuracy vs bias is a real trade-off.** The linear models have the lowest error, but they under-forecast by about 23%. They're trained on log-demand, and back-transforming log predictions systematically underestimates the mean. For stock planning that means lost sales. LightGBM with a Tweedie loss models raw demand and is almost unbiased. Averaging the two gives the best WAPE with half the bias.
- **Recent history dominates.** Rolling means and last week's demand carry most of the signal (see the feature importance chart). With only one year of data, yearly seasonality can't be learned, so a Christmas-distance feature stands in for it.
- **Feature scaling matters for linear models.** With raw lag features, linear regression exploded (WAPE > 9,000%) because one bulk order dominated the fit. Log-scaling the demand features fixed it.
- **A backtest beats a random split.** A random train/test split would leak future weeks into training and overstate accuracy.

![Feature importance](reports/figures/feature_importance.png)

## Project structure

```
├── src/
│   ├── data.py       # download, clean, aggregate to product x week panel
│   ├── features.py   # lag, rolling, price and calendar features
│   └── train.py      # rolling-origin backtest, metrics, figures, final model
├── tests/            # unit tests (leakage checks, metrics)
├── reports/          # metrics.json, backtest_predictions.csv, figures/
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
python src/train.py      # downloads data (~45 MB), runs the backtest (~10 s), writes reports/
pytest                   # runs the tests
```

## Next steps

- Probabilistic forecasts (quantile LightGBM) to set safety stock for a target service level
- Hierarchical forecasting (product → category → total) and multi-week horizons
- Serve the model behind an API with monitoring (planned as a separate MLOps project)

## Licence

MIT. See [`LICENSE`](LICENSE). Data sources and their licences are listed in [`data/README.md`](data/README.md).

---

**Vinay Kumar Dachepalli** · M.Sc. Data Science & Business Intelligence, ISM Munich · [LinkedIn](https://linkedin.com/in/vinay-kumar-dachepalli-653278287)
