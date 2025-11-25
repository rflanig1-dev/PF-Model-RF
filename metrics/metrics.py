#Annualized Return

import numpy as np
import pandas as pd
import yfinance as yf

# Risk Free Rate - 3-year treasury yield
def get_risk_free_rate():
    df = yf.download("^IRX", period="1d")
    close_series = df["Close"]
    value = close_series.iloc[-1]

    # FIX — strip all index and metadata
    rfr = float(value.item()) / 100
    return rfr

def annualized_return(returns):
    mean_daily = returns.mean()
    ann_return = mean_daily * 252
    return ann_return
    #Calculate annualized return from daily returns

def annualized_volatility(returns):
  # Calculate annualized volatility from daily returns
  daily_vol = returns.std()
  ann_vol = daily_vol * np.sqrt(252)
  return ann_vol

#Sharpe Ratio
def sharpe_ratio(returns):
    rfr = get_risk_free_rate()
    ann_ret = annualized_return(returns)
    ann_vol = annualized_volatility(returns)
    sharpe = (ann_ret - rfr) / ann_vol
    return sharpe
    #Calculate Sharpe ratio given daily returns and risk-free rate
    #Consider allowing user to input RFR in JSON.

# --- Sortino Ratio ---
def sortino_ratio(returns):
    """
    Computes sortino ratio using live RFR as the minimum acceptable return

    returns dail return series (or dataframe column)"""

    rfr = get_risk_free_rate()
    daily_rfr = rfr / 252 #convert to daily

    # excess daily returns vs. MAR
    excess = returns - daily_rfr

    #downside only
    downside = excess[excess < 0]

    #if no downside, sortino is effectively infinite
    if downside.empty:
        return np.nan
    
    #downside deviation (daily, annualized))
    downside_std = downside.std()
    downside_std_annual = downside_std * np.sqrt(252)
    ann_ret = annualized_return(returns)
    
    sortino = (ann_ret - rfr) / downside_std_annual
    return sortino

# --- Rolling metrics ---
def rolling_returns(returns, window=30):
    """
    Rolling cumulative return over a window (e.g. 30 day)
    works for Series or DataFrame
    """
    return (1+returns).rolling(window).apply(lambda r: np.prod(1 + r) - 1, raw=False)

def rolling_volatility(returns,window=30):
    """
    Rolling annualized volatility"""
    return returns.rolling(window).std() * np.sqrt(252)

def rolling_sharpe(returns, window=30):
    """
    Rolling Sharpe using live RFR"""
    rfr = get_risk_free_rate()
    daily_rfr = rfr / 252

    excess = returns - daily_rfr

    roll_mean = excess.rolling(window).mean()
    roll_std = excess.rolling(window).std()

    sharpe = (roll_mean / roll_std) * np.sqrt(252)
    return sharpe

# --- Omega Ratio ---

def omega_ratio(returns, mar=None):
    """
    (sum of gains above MAR / sum of losses below MAR)
    MAR default = RFR
    """
    if mar is None:
        mar = get_risk_free_rate()
    daily_mar = mar / 252
    excess = returns - daily_mar

    gains = excess[excess > 0].sum()
    losses = -excess[excess < 0].sum()

    if losses == 0:
        return np.inf
    
    return gains / losses

    