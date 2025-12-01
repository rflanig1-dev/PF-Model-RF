import yfinance as yf
import pandas as pd

def get_prices(tickers, period="5y"):
    raw = yf.download(list(tickers), period=period)["Close"]

    # Forward fill missing data
    filled = raw.ffill()

    # Drop extremely short-history tickers (< 60 days)
    min_days = 60
    cleaned = filled.dropna(thresh=min_days, axis=1)

    dropped = set(tickers) - set(cleaned.columns)
    if dropped:
        print("Tickers dropped due to insufficient price history:", dropped)

    return cleaned


def calc_returns(price_df):
    returns = price_df.pct_change()
    return returns.dropna()
                                                   

