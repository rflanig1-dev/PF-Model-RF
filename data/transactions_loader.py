import pandas as pd
import numpy as np

def load_transactions():
    """
    Loads the transactions CSV file from /data/transactions.csv.
    Expects columns: date, ticker, quantity, price
    """
    df = pd.read_csv("data/transactions.csv", parse_dates=["date"])
    df = df.sort_values("date")
    return df


def build_weight_timeseries(transactions, prices):
    """
    Create a daily weight timeseries:
      - Full 5-year price history retained
      - Stocks contribute 0 weight until purchased
      - IPO stocks simply have prices NaN before IPO (OK)
    """

    # Ensure full price matrix covers all dates for all tickers
    prices = prices.copy().ffill()   # IMPORTANT FIX — avoids truncating history

    dates = prices.index
    tickers = transactions["ticker"].unique()

    # Empty share-quantity matrix
    qty_df = pd.DataFrame(0.0, index=dates, columns=tickers)

    # Assign quantities AFTER purchase date only
    for _, row in transactions.iterrows():
        t = row["ticker"]
        d = row["date"]
        q = row["quantity"]

        # Add shares from purchase date forward
        qty_df.loc[d:, t] += q

    # Portfolio dollar value each day
    portfolio_value = (qty_df * prices).sum(axis=1)

    # Daily weights = (shares * price) / total portfolio value
    weights_df = (qty_df * prices).div(portfolio_value, axis=0)

    # Before any positions existed → all weights = 0
    weights_df = weights_df.fillna(0)

    return weights_df


