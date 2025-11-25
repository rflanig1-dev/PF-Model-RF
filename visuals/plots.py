# --- Data Visualization ---
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

CHART_DIR = "charts"
ensure_dir(CHART_DIR)

# --- Correlation Heatmap ---
def plot_correlation_heatmap(corr, save_path="charts/correlation_heatmap.png"):
    ensure_dir(os.path.dirname(save_path))

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Matrix")
    plt.tight_layout()
    print("Saving to:", save_path)
    plt.savefig(save_path)
    plt.close()

# --- Efficient Frontier + Portfolio Point ---
def plot_efficient_frontier(frontier_returns, frontier_vols, port_return, port_vol, save_path="charts/efficient_frontier.png"): 
    ensure_dir(os.path.dirname(save_path))

    plt.figure(figsize=(10,7))
    plt.scatter(frontier_vols, frontier_returns, c=frontier_returns/frontier_vols,
                cmap="viridis", label = "efficient Frontier", s=20)
    
    plt.scatter(port_vol, port_return, color="red", s=80, label="Your Portfolio")

    plt.xlabel("Volatility")
    plt.ylabel("Return")
    plt.title("Efficient Frontier with Portfolio Highlighted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# --- Rolling Volatility ---
def plot_rolling_vol(returns_df, tickers, window=30,
                     save_path="charts/rolling_volatility.png"):
    ensure_dir(os.path.dirname(save_path))

    plt.figure(figsize=(12,7))

    for t in tickers:
        roll_vol = returns_df[t].rolling(window).std() * np.sqrt(252)
        plt.plot(roll_vol,label=t)
    
    plt.xlabel("Date")
    plt.ylabel("Annualized Volatility")
    plt.title(f"{window}-Day Rolling Volatility")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# --- Portfolio vs Benchmark Growth ---

def plot_growth_vs_benchmark(portfolio_returns,benchmark_returns, 
                             save_path="charts/portfolio_vs_voo.png"):
    ensure_dir(os.path.dirname(save_path))

    port_cum = (1+ portfolio_returns).cumprod()
    bench_cum = (1+ benchmark_returns).cumprod()

    plt.figure(figsize=(10,6))
    plt.plot(port_cum, label = "Portfolio")
    plt.plot(bench_cum, label="VOO Benchmark")

    plt.title("Portfolio Growth vs VOO")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# --- Monte Carlo Distribution ---
def plot_monte_carlo_distribution(sim_results,
                                  save_path="charts/monte_carlo_distribution.png"):
    ensure_dir(os.path.dirname(save_path))

    plt.figure(figsize=(10, 6))
    sns.histplot(sim_results, bins=40, kde=True)
    plt.axvline(np.mean(sim_results), color="red", linestyle="--",label="Mean")
    plt.axvline(np.percentile(sim_results,5), color="black",linestyle="-",label="5% VaR")

    plt.title("Monte Carlo 1-Year Return Distribution")
    plt.xlabel("Ending Value")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# Risk Contribution Bar Chart
def plot_risk_contribution(rc_series,
                           save_path="charts/risk_contribution.png"):
    ensure_dir(os.path.dirname(save_path))

    plt.figure(figsize=(10,6))
    rc_series.plot(kind="bar")
    plt.title("Risk Contribution by Asset")
    plt.ylabel("Fraction of Total Portfolio Variance")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()