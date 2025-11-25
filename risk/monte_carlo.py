import numpy as np
import pandas as pd

def run_monte_carlo(
        returns,
        weights,
        n_years=1,
        n_sims=10000
    ):
    """
    Simulates future portfolio returns using historical return data

    returns: DataFrame of daily returns for each asset
    weights: dict of asset weights
    n_years: number of years to simulate
    n_sims: number of Monte Carlo simulations
    """

    # Convert weights dict to vector aligned with returns.columns
    weight_vector = np.array([weights[t] for t in returns.columns])

    # Extract daily returns as numpy matrix
    R = returns.values

    # number of days to simulate (approx trading days)
    days = int(252 * n_years)

    # preallocate results
    final_values = np.zeros(n_sims)

    # Run simulations
    for i in range(n_sims):
        # Sample with replacement from historical returns
        sampled = R[np.random.randint(0, R.shape[0], size=days)]

        # Convert sampled array back to (days x assets)
        # Compute daily portfolio return
        daily_port_ret = sampled @ weight_vector

        # Compound growth
        cumulative = np.prod(1 + daily_port_ret)

        final_values[i] = cumulative

    return final_values


def probability_of_target(mc_results, target_return):
    """
    Computes probability of ending above a target return

    mc_results: array of terminal value multiples from Monte Carlo
    (e.g., 1.15 = +15%)
    target_return: target as a decimal, eg. .1 for +10%
    """
    target_multiple = 1 + target_return
    prob = np.mean(mc_results >= target_multiple)
    return prob
