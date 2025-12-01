#----------------------------------
# Loads portfolio tickers, downloads price history,
# computes daily returns, prints sample data.
# All metrics and risk analysis depend on this section working
# ----------------------------------
import numpy as np
import pandas as pd

from data.data import get_prices, calc_returns

from metrics.metrics import (
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    get_risk_free_rate,
    sortino_ratio,          # NEW
)

from risk.risk import (
    correlation_matrix,
    covariance_matrix,
    get_market_returns,
    calculate_beta,
    calculate_portfolio_beta,
    max_drawdown, 
    calculate_holding_period_beta           # NEW
)

from risk.monte_carlo import (
    run_monte_carlo,        # already using
    probability_of_target,  # NEW
)

from visuals.plots import (
    plot_correlation_heatmap,
    plot_efficient_frontier,
    plot_rolling_vol,
    plot_growth_vs_benchmark,
    plot_monte_carlo_distribution,
    plot_risk_contribution
)

from data.transactions_loader import load_transactions,build_weight_timeseries


# Load transactions
transactions = load_transactions()

# Load prices for all involved tickers
tickers = transactions["ticker"].unique()
prices = get_prices(list(tickers))

transactions = transactions[transactions["ticker"].isin(prices.columns)]

# Compute returns
returns = calc_returns(prices)

# Build dynamic weights over time
weights_df = build_weight_timeseries(transactions, prices)

current_weights = weights_df.iloc[-1]

# Compute portfolio returns (weights yesterday * returns today)
portfolio_returns = (weights_df.shift(1) * returns).sum(axis=1)

# --- restrict portfolio series to when you are actually invested ---
active_mask = weights_df.sum(axis=1) > 0
if active_mask.any():
    first_active_date = active_mask[active_mask].index[0]
    portfolio_returns = portfolio_returns.loc[first_active_date:]
else:
    first_active_date = portfolio_returns.index[0]

print(prices.head())
print(returns.head())

# --- Metrics Batch 1 Tests ---
print("\nLive Risk-Free Rate:")
print(get_risk_free_rate())

print("\nAnnualized Returns:")
print(annualized_return(returns))

print("\nAnnualized Volatility:")
print(annualized_volatility(returns))   

print("\nSharpe Ratio (using live RFR):")
print(sharpe_ratio(returns))

# --- Batch 2 (Part 1) Tests ---

print("\nCorrelation Matrix:")
print(correlation_matrix(returns))

print("\nCovariance Matrix:")
print(covariance_matrix(returns))



# --- Portfolio Beta ---
# 1. Download market returns (VOO)
market_returns = get_market_returns()

# 2. Remove timezone from BOTH indexes
returns.index = returns.index.tz_localize(None)
market_returns.index = market_returns.index.tz_localize(None)

# 3. FORCE UNION OF DATES USING JOIN  (THIS FIXES EVERYTHING)
combined = returns.join(market_returns, how="inner", rsuffix="_mkt")

# 4. Extract aligned market return series
# The last column will be the VOO returns
market_returns_aligned = combined.iloc[:, -1]

# 5. Extract the asset return matrix (all columns except the last one)
asset_returns_aligned = combined.iloc[:, :-1]

market_returns_aligned = market_returns_aligned.loc[first_active_date:]

from risk.risk import tracking_error, capm_alpha_beta

#Align portfolio returns with market_returns_aligned
port_mkt_combined = pd.concat(
    [portfolio_returns, market_returns_aligned],
    axis=1,
    join="inner"
).dropna()
port_mkt_combined.columns = ["port", "mkt"]

te = tracking_error(port_mkt_combined["port"], port_mkt_combined["mkt"])
print("\nTracking Error vs VOO (annualized):")
print(te)

capm_stats = capm_alpha_beta(port_mkt_combined["port"], port_mkt_combined["mkt"])
print("\nCAPM Alpha/Beta vs VOO:")
print(capm_stats)

# 6. Compute betas
betas = calculate_beta(asset_returns_aligned, market_returns_aligned)
print("\nIndividual Betas (vs VOO):")
print(betas)

# 7. Compute portfolio beta
portfolio_beta = calculate_portfolio_beta(betas, current_weights)
print("\nPortfolio Beta:")
print(portfolio_beta)

# --- Holding Period Betas (New)

holding_period_betas = calculate_holding_period_beta(
    asset_returns_aligned,
    market_returns_aligned,
    transactions
)

print("\nHolding-Period Betas (Since YOU bought each stock):")
print(holding_period_betas)

clean_betas = {t: b for t, b in holding_period_betas.items() if not pd.isna(b)}
common = set(clean_betas.keys()).intersection(current_weights.index)

holding_port_beta = sum(current_weights[t] * clean_betas[t] for t in common)

print("\nPortfolio Beta (Holding Period):")
print(holding_port_beta)

# --- Monte Carlo Simulations ---
from risk.monte_carlo import run_monte_carlo

mc_results = run_monte_carlo(returns.loc[first_active_date:],current_weights,n_years=1,n_sims=5000)
print("\nMonte Carlo - Basic Status:")
print("Mean return:", mc_results.mean())
print("Median return:", np.median(mc_results))
print("5% worst-case (VaR):",np.percentile(mc_results, 5))
print("1% tail loss (CVaR):", mc_results[mc_results<=np.percentile(mc_results,1)].mean())
# Probability of 10,20,30% return
target_10 = probability_of_target(mc_results,0.10)
print("\nProbability portfolio is up 10%+ after 1 year:")
print(target_10)
target_20 = probability_of_target(mc_results,0.20)
print("\nProbability portfolio is up 20%+ after 1 year:")
print(target_20)
target_30 = probability_of_target(mc_results,0.30)
print("\nProbability portfolio is up 30%+ after 1 year:")
print(target_30)

# --- Portfolio-level stats ---

print("\nPortfolio Daily Returns (sample):")
print(portfolio_returns.head())

print("\nPortfolio Annualized Return:")
print(annualized_return(portfolio_returns))

print("\nPortfolio Annualized Volatility:")
print(annualized_volatility(portfolio_returns))

print("\nPortfolio Sharpe (using live RFR):")
print(sharpe_ratio(portfolio_returns))

print("\nPortfolio Sortino (using live RFR as MAR):")
print(sortino_ratio(portfolio_returns))

print("\nPortfolio Max Drawdown:")
print(max_drawdown(portfolio_returns))

from metrics.metrics import omega_ratio
from risk.risk import risk_contribution

print("\nPortfolio Omega Ratio (using RFR as MAR):")
print(omega_ratio(portfolio_returns))

print("\nPortfolio Max Drawdown:")
print(max_drawdown(portfolio_returns))

print("\nRisk Contribution by Asset: (fraction of total variance):")
print(risk_contribution(returns, current_weights))

# historical & parametric VaR (daily)
from risk.risk import var_historical, var_parametric

print("\nHistorical 1-day VaR (5%):")
print(var_historical(portfolio_returns, level=0.05))

print("Parametric 1-day VaR (5%):")
print(var_parametric(portfolio_returns, level=0.05))

# sector & factor exposure
from risk.risk import sector_exposure, factor_exposure

print("\nSector Exposure (approximate):")
print(sector_exposure(current_weights))

print("\nFactor Exposure (rough proxies):")
print(factor_exposure(current_weights))

print("=== PLOTTING NOW ===")

masked_returns = returns.copy()

for _, row in transactions.iterrows():
    t = row["ticker"]
    d = row["date"]

    mask = masked_returns.index < d
    masked_returns.loc[mask, t] = np.nan


# ---- Prep Data for Visuals ---- 

# 1. Correlation matrix
corr = returns.corr()

# 2. Efficient frontier (basic version)
# We generate random portfolios to build the frontier
num_portfolios = 3000
frontier_returns = []
frontier_vols = []

for _ in range(num_portfolios):
    weights = np.random.random(len(tickers))
    weights /= np.sum(weights)

    r = np.sum(weights * annualized_return(masked_returns))
    v = np.sqrt(np.dot(weights.T, np.dot(covariance_matrix(masked_returns)*252, weights)))

    frontier_returns.append(r)
    frontier_vols.append(v)

frontier_returns = np.array(frontier_returns)
frontier_vols = np.array(frontier_vols)

# 3. Your portfolio return/vol
port_return = annualized_return(portfolio_returns)
port_vol = annualized_volatility(portfolio_returns)

# 4. Monte Carlo sim results (you named it mc_results)
sim_results = mc_results

# 5. Risk contribution
risk_contrib = risk_contribution(returns.loc[first_active_date:], current_weights)

# restrict rolling vol plot to when you actually started investing
rolling_returns = masked_returns.loc[first_active_date:]

plot_correlation_heatmap(corr)
plot_efficient_frontier(frontier_returns, frontier_vols, port_return, port_vol)
plot_rolling_vol(rolling_returns, tickers)
plot_growth_vs_benchmark(portfolio_returns, market_returns_aligned)
plot_monte_carlo_distribution(sim_results)
plot_risk_contribution(risk_contrib)


# ============================================================
#   PORTFOLIO INTERPRETATION SUMMARY (Plain-English Report)
# ============================================================

print("\n\n================= PORTFOLIO INTERPRETATION =================\n")

# ----- Performance -----
print(">>> PERFORMANCE (Since YOUR first investment date)")
print(f"- Annualized Return: {annualized_return(portfolio_returns):.2%}")
print(f"- Annualized Volatility: {annualized_volatility(portfolio_returns):.2%}")
print(f"- Sharpe Ratio: {sharpe_ratio(portfolio_returns):.3f}")
print(f"- Sortino Ratio: {sortino_ratio(portfolio_returns):.3f}")
print(f"- Max Drawdown: {max_drawdown(portfolio_returns):.2%}\n")

# ----- Risk Profile -----
print(">>> RISK PROFILE")
print(f"- Portfolio Beta (5-year historical): {portfolio_beta:.3f}")
print(f"- Portfolio Beta (Your holding period): {holding_port_beta:.3f}")
print(f"- Annualized Tracking Error vs VOO: {te:.2%}")
print(f"- Historical 1-day VaR (5%): {var_historical(portfolio_returns):.2%}")
print(f"- Parametric 1-day VaR (5%): {var_parametric(portfolio_returns):.2%}\n")

# ----- Monte Carlo -----
print(">>> MONTE CARLO OUTLOOK (1-Year Projection)")
print(f"- Expected Return (Mean): {(mc_results.mean() - 1):.2%}")
print(f"- Median Return: {(np.median(mc_results) - 1):.2%}")
print(f"- 5% Worst Case: {(np.percentile(mc_results, 5) - 1):.2%}")
print(f"- 1% Tail Risk (CVaR): {(mc_results[mc_results <= np.percentile(mc_results,1)].mean() - 1):.2%}")
print(f"- P(Up 10%+): {target_10:.2%}")
print(f"- P(Up 20%+): {target_20:.2%}")
print(f"- P(Up 30%+): {target_30:.2%}\n")

# ----- Composition -----
print(">>> PORTFOLIO COMPOSITION (Current Weights)")
sorted_weights = current_weights.sort_values(ascending=False)
for t, w in sorted_weights.items():
    print(f"- {t}: {w:.2%}")
print("")

print(">>> SECTOR EXPOSURE")
sector_exp = sector_exposure(current_weights)
for s, w in sector_exp.items():
    print(f"- {s}: {w:.2%}")
print("")

print(">>> RISK CONTRIBUTION (Which names drive volatility)")
rc_sorted = risk_contrib.sort_values(ascending=False)
for t, rc in rc_sorted.items():
    print(f"- {t}: {rc:.2%}")
print("")

print("================= END OF SUMMARY =================\n")
