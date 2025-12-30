import numpy as np
import pytest

from absplit.absplit import ABSplit
from absplit.strategies import ABSplitCost

# --- 1. Unit Level Benchmarks (The "Hot Path") ---


@pytest.fixture
def strategy_setup():
    """
    Prepares a cost strategy with a reasonably sized matrix.
    Pop=5000 is large enough to stress the JIT loop but small enough for rapid testing.
    """
    n_pop = 5000
    n_metrics = 3
    n_time = 30

    # Random Data
    np.random.seed(42)
    matrix = np.random.rand(n_metrics, n_pop, n_time)
    weights = np.ones(n_metrics)
    splits = [0.5, 0.5]

    # Initialize Strategy (This triggers the "Estimate Baselines" logic)
    strategy = ABSplitCost(matrix, weights, splits)

    # Pre-generate a solution vector to pass to the function
    solution = np.random.randint(0, 2, size=n_pop)

    return strategy, solution


def test_benchmark_calculate_cost(benchmark, strategy_setup):
    """
    Benchmarks the Numba-optimized cost calculation.
    This is the function called 10,000+ times per run.
    """
    strategy, solution = strategy_setup

    # benchmark() runs the function multiple times to get stats
    result = benchmark(strategy.calculate_cost, solution)

    assert result > 0  # Basic sanity check


# --- 2. System Level Benchmarks (End-to-End) ---


def test_benchmark_full_run(benchmark, large_benchmark_df):
    """
    Benchmarks the entire pipeline:
    Data Prep -> Matrix Creation -> GA Initialization -> Optimization

    Uses 'large_benchmark_df' (10k rows) from conftest.py
    """

    def run_pipeline():
        # Setup logic inside the benchmarked function
        ab = ABSplit(
            df=large_benchmark_df,
            metrics=["metric_0", "metric_1"],
            splitting="id",
            date_col="date",
            splits=[0.5, 0.5],
            n_seeds=10,
            # We limit generations to 5 to measure 'throughput'
            # rather than convergence time.
            ga_params={"num_generations": 5, "sol_per_pop": 20, "num_parents_mating": 2},
        )
        return ab.run()

    # Run the benchmark
    # iterations=1 because a full run takes time (e.g., 5-10s)
    # rounds=5 gives us a good average without waiting forever
    result = benchmark.pedantic(run_pipeline, iterations=1, rounds=5)

    assert result is not None
