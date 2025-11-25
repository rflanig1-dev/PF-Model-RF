import yfinance as yf
import pandas as pd

def load_portfolio():
    import json
    with open("portfolio.json", "r") as f:
        return json.load(f)

def get_prices(tickers, period="5y"):
    raw = yf.download(tickers, period=period)["Close"]

    # 1. Forward-fill missing data
    filled = raw.ffill()

    # 2. Drop columns with *extremely* limited history (e.g., < 60 days)
    min_days = 60
    cleaned = filled.dropna(thresh=min_days, axis=1)

    # 3. Report dropped tickers
    dropped = set(tickers) - set(cleaned.columns)
    if dropped:
        print("Tickers dropped due to insufficient price history:", dropped)

    return cleaned

def calc_returns(price_df):
    returns = price_df.pct_change()
    return returns.dropna()
