"""Load the UCI Online Retail data and turn transactions into weekly demand per product."""
from pathlib import Path
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "online_retail.csv"
# Public mirror of the UCI "Online Retail" dataset (Dec 2010 - Dec 2011, UK online gift retailer)
SOURCE_URL = ("https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/"
              "master/data/retail-data/all/online-retail-dataset.csv")


def download(path: Path = RAW_PATH) -> Path:
    """Download the raw CSV once (about 45 MB)."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading data to {path} ...")
        urllib.request.urlretrieve(SOURCE_URL, path)
    return path


def load_transactions(path: Path = RAW_PATH) -> pd.DataFrame:
    """Read and clean raw transactions.

    Removes cancellations (invoice starts with 'C'), returns/adjustments (quantity <= 0),
    zero prices and non-product codes such as postage or manual adjustments.
    """
    df = pd.read_csv(download(path), encoding="latin-1",
                     dtype={"InvoiceNo": str, "StockCode": str})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df = df[~df["InvoiceNo"].str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    non_products = {"POST", "D", "M", "DOT", "BANK CHARGES", "AMAZONFEE", "CRUK", "PADS", "C2"}
    df = df[~df["StockCode"].isin(non_products)]
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    return df


def weekly_demand(df: pd.DataFrame, top_n: int = 200) -> pd.DataFrame:
    """Aggregate to a complete product x week panel for the top-N products by revenue.

    Weeks with no sales get demand 0, so every product has the same weekly calendar.
    The last, incomplete week of the data is dropped.
    """
    top = df.groupby("StockCode")["Revenue"].sum().nlargest(top_n).index
    df = df[df["StockCode"].isin(top)].copy()
    df["week"] = df["InvoiceDate"].dt.to_period("W-SUN").dt.start_time

    agg = (df.groupby(["StockCode", "week"])
             .agg(demand=("Quantity", "sum"),
                  avg_price=("UnitPrice", "mean"),
                  n_customers=("CustomerID", "nunique"))
             .reset_index())

    last_full_week = df["week"].max() - pd.Timedelta(weeks=1)
    weeks = pd.date_range(df["week"].min(), last_full_week, freq="7D")
    grid = pd.MultiIndex.from_product([top, weeks], names=["StockCode", "week"]).to_frame(index=False)
    panel = grid.merge(agg, on=["StockCode", "week"], how="left")
    panel["demand"] = panel["demand"].fillna(0)
    panel["n_customers"] = panel["n_customers"].fillna(0)
    # carry the last known price forward; weeks before the first sale use the product median
    panel["avg_price"] = (panel.groupby("StockCode")["avg_price"]
                               .transform(lambda s: s.ffill().fillna(s.median())))
    return panel.sort_values(["StockCode", "week"]).reset_index(drop=True)
