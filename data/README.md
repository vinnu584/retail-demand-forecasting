# Data

| | |
|---|---|
| **Dataset** | Online Retail (UCI Machine Learning Repository, ID 352) |
| **Source** | Daqing Chen, Sai Liang Sain & Kun Guo (2012), *Data mining for the online retail industry*. [UCI page](https://archive.ics.uci.edu/dataset/352/online+retail) |
| **Licence** | CC BY 4.0 |
| **Content** | 541,909 transactions of a UK-based online gift retailer, 01 Dec 2010 – 09 Dec 2011 |
| **Size** | ~45 MB (CSV) |

The raw file is **not committed** because of its size. `src/data.py` downloads it automatically into `data/raw/` on the first run, from a public mirror of the UCI file.

## Columns (raw)

| Column | Description |
|---|---|
| InvoiceNo | Invoice number; starts with `C` for cancellations |
| StockCode | Product code |
| Description | Product name |
| Quantity | Units per line (negative = return) |
| InvoiceDate | Date and time of the transaction |
| UnitPrice | Price per unit in GBP |
| CustomerID | Customer identifier (missing for ~25% of rows) |
| Country | Customer country |

## Processing

1. Remove cancellations, returns, zero prices and non-product codes (postage, fees, adjustments).
2. Keep the 200 products with the highest revenue.
3. Aggregate to weekly demand per product (Monday-start weeks), and fill weeks without sales with 0.
4. Drop the last, incomplete week.
