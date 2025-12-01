import pandas as pd
import yfinance as yf
import numpy as np
from collections import defaultdict

# --- Correlation Matrix ---
def correlation_matrix(returns):
    return returns.corr()
    #Computes correlation btwn all asset returns. Returns a DataFrame.

# --- Covariance Matrix ---
def covariance_matrix(returns):
    return returns.cov() * 252
    # Computes annualized covariance matrix - 252 trading days.

# --- Beta Calculations ---

def get_market_returns(period="5y"):
    data = yf.download("VOO", period=period)["Close"]
    if data.empty:
        raise ValueError("No data found for VOO ticker. Check ticker or internet")
    returns = data.pct_change().dropna()
    return returns
    # Downloads VOO price history, computes daily returns

def calculate_beta(asset_returns, market_returns):
    betas = {}
    for ticker in asset_returns.columns:
        cov = asset_returns[ticker].cov(market_returns)
        var = market_returns.var()
        betas[ticker] = cov / var
    return betas
    # Computes beta for each asset relative to VOO

def calculate_portfolio_beta(betas, weights):
    portfolio_beta = 0
    for ticker, weight in weights.items():
        portfolio_beta += betas[ticker] * weight
    return portfolio_beta
    # Computes weighted portfolio beta

def portfolio_return_series(returns, weights):
    # Build a daily portfolio return series using asset return matrix + weights

    # Returns: DataFrame with columns = tickers
    # weights: dict of {ticer: weight} that matches returns.columns

    weight_vector = np.array([weights[t] for t in returns.columns])
    # align weights to order of returns.columns

    port_ret_values = returns.values @ weight_vector
    # days x assets @ (assets,) -> (days,)

    port_returns = pd.Series(port_ret_values, index=returns.index, name="Portfolio")
    return port_returns

# --- Max Drawdown ---
""" Computes max drawdown from a daily return series

return_series: daily portf. returns (Series).
returns a negative number, e.g. -0.3 = -30% max drawdown
"""
def max_drawdown(return_series):
    # cumulative portfolio, starting at 1
    cumulative = (1 + return_series).cumprod()

    # running max
    running_max = cumulative.cummax()

    #drawdown series
    drawdown = cumulative / running_max - 1

    return drawdown.min()

# --- Risk Contribution (decomposition) ---
def risk_contribution(returns, weights):
    """
    Decompose total portfolio volatility into contributions by asset
    returns: DataFrame of daily returns (columns = tickers)
    weights: dict of {ticker: weight}
    Returns a series of % contribution to total variance (sums to 1)
    """
    cov = returns.cov() * 252  # annualized covariance
    w = np.array([weights[t] for t in returns.columns]) 

    cov_mat = cov.values
    port_var = w @ cov_mat @ w

    # marginal contribution = sigma * w
    marginal = cov_mat @ w
    
    # component contribution = w_i * marginal_i
    contrib = w * marginal
    frac_contrib = contrib / port_var

    return pd.Series(frac_contrib, index=returns.columns, name="RiskContribution")

# --- Tracking error vs market (VOO) ---
def tracking_error(portfolio_returns, market_returns):
    """
    Annualized racking error vs market.
    Both inputs: daily return series, alr date aligned
    """
    diff = portfolio_returns - market_returns
    return diff.std() * np.sqrt(252)

# --- CAPM alpha/beta (regression-based) ---
def capm_alpha_beta(portfolio_returns, market_returns):
    """
    Simple CAPM-style regression:
    PortfolioReturn_t = alpha * beta * MarketReturn_t + epsilon_t
    
    Returns dict: {'alpha_daily', 'alpha_annual', 'beta', 'r2'}
    """
    combined = pd.concat([portfolio_returns, market_returns], axis=1, join="inner").dropna()
    combined.columns = ["port", "mkt"]    

    x = combined["mkt"].values
    y = combined["port"].values

    # y = beta*x + alpha
    beta, alpha = np.polyfit(x, y, 1)

    #fitted vaues
    y_hat = beta * x + alpha
    resid = y - y_hat

    ss_res = np.sum(resid**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res / ss_tot

    alpha_daily = alpha
    alpha_annual = alpha_daily * 252

    return {
        "alpha_daily": alpha_daily,
        "alpha_annual": alpha_annual,
        "beta": beta,
        "r2": r2,
    }
def calculate_holding_period_beta(returns, market_returns, transactions):
    betas = {}

    for ticker in returns.columns:
        first_buy = transactions[transactions["ticker"] == ticker]["date"].min()

        if pd.isna(first_buy):
            continue

        asset = returns[ticker].loc[first_buy:]
        market = market_returns.loc[first_buy:]

        df = pd.concat([asset, market], axis=1).dropna()
        df.columns = ["asset", "mkt"]

        if len(df) < 30:
            betas[ticker] = np.nan
            continue
        cov = df["asset"].cov(df["mkt"])
        var_mkt = df["mkt"].var()
        betas[ticker] = cov / var_mkt if var_mkt != 0 else np.nan

    return betas

# --- Historical & parametric VaR/CVaR ---
def var_historical(return_series, level=0.05):
    """
    Historical VaR at given level (e.g. 0,05/5$)
    Returns a negative number (loss)
    """
    return return_series.quantile(level)

def var_parametric(return_series, level=0.05):
    """
    Parametric (normal) VaR (one-day).
    Supports common confidence levels like 0.05 (95%), 0.01 (99%).
    """
    mean = return_series.mean()
    sigma = return_series.std()

    # z-scores for common levels (left tail)
    z_map = {0.05: 1.645, 0.01: 2.326}
    if level not in z_map:
        z = 1.645 #default to 95%
    else:
        z = z_map[level]

    var = mean - z * sigma
    return var

def sector_exposure(weights):
    """
    Approximate sector exposure based on yfinance 'sector' for stocks
    and 'sectorWeightings' for ETFs (if available).
    Returns a series with sector %s summing to 1 (exclusing cash)
    """

    exposures = defaultdict(float)

    for ticker, w in weights.items():
        if ticker.upper() == "CASH":
            continue

        try:
            info = yf.Ticker(ticker).info

            # ETF weightings: list of dicts like "Technology: 0.25", ...
            if "sectorWeightings" in info and info["sectorWeightings"]:
                for sector_dict in info["sectorWeightings"]:
                    for sector_name, sector_w in sector_dict.items():
                        exposures[sector_name] += w * sector_w
            else:
                # Single-stock sector
                sector = info.get("sector", "Unknown")
                exposures[sector] += w

        except Exception:
            exposures["Unknown"] += w

    total = sum(exposures.values())
    if total > 0:
        for k in list(exposures.keys()):
            exposures[k] /= total

    return pd.Series(exposures).sort_values(ascending=False)
            
    
# --- Factor exposure (simple factor proxy) ---
def factor_exposure(weights):
    """
    Very rough factor exposure using yfinance fundamentals
    Size ~ marketCap
    Value ~ 1 / PE
    Momentum ~52w change
    Quality ~ profitMargins
    
    Returns a dict of portfolio-weighted averages
    """
    size_sum = 0.0
    value_sum = 0.0
    mom_sum = 0.0
    qual_sum = 0.0
    w_sum = 0.0

    for ticker, w in weights.items():
        if ticker.upper() == "CASH":
            continue

        try:
            info = yf.Ticker(ticker).info
            mcap = info.get("marketCap", np.nan)
            pe = info.get("trailingPE", np.nan)
            change_52w = info.get("52WeekChange", np.nan)
            margins = info.get("profitMargins", np.nan)

            if not np.isnan(mcap):
                size_sum+= w * np.log(mcap)
            if not np.isnan(pe) and pe > 0:
                value_sum += w * (1.0 / pe)
            if not np.isnan(change_52w):
                mom_sum += w * change_52w
            if not np.isnan(margins):
                qual_sum += w * margins

            w_sum += w

        except Exception:
            continue
    if w_sum == 0:
        return{
            "Size": np.nan,
            "Value": np.nan,
            "Momentum": np.nan,
            "Quality": np.nan,
        }
    
    return {
        "Size": size_sum / w_sum,
        "Value": value_sum / w_sum,
        "Momentum": mom_sum / w_sum,
        "Quality": qual_sum / w_sum,
    }