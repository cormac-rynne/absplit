# tests/conftest.py
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

# --- Data Generation Fixtures ---


@pytest.fixture(scope="session")
def make_data():
    """
    Factory fixture that returns a function to generate synthetic data.

    Usage in test:
    def test_something(make_data):
        df = make_data(n_samples=500, n_days=0) # Static data
    """

    def _generator(
        n_samples=1000,
        n_metrics=2,
        n_days=30,
        start_date="2023-01-01",
        strata_config=None,  # e.g., {'region': 'cat', 'age': 'cont'}
        missing_pct=0.0,
    ):
        np.random.seed(42)

        # 1. Generate Base IDs
        ids = np.arange(n_samples)

        # 2. Generate Time Series or Static Data
        if n_days > 0:
            # Time Series: Cartesian product of IDs and Dates
            dates = [pd.to_datetime(start_date) + timedelta(days=i) for i in range(n_days)]

            # Create MultiIndex product (ID x Date)
            index = pd.MultiIndex.from_product([ids, dates], names=["id", "date"])
            df = pd.DataFrame(index=index).reset_index()

            # Add Metrics (Random Walk to look realistic)
            for m in range(n_metrics):
                # Generate random movements
                movements = np.random.randn(len(df))
                df[f"metric_{m}"] = np.cumsum(movements) + 100  # Base 100 to avoid negatives

        else:
            # Static: Just IDs
            df = pd.DataFrame({"id": ids})
            # Add Metrics (Static uniform distribution)
            for m in range(n_metrics):
                df[f"metric_{m}"] = np.random.uniform(10, 1000, size=n_samples)

        # 3. Add Stratification Columns (Static per ID)
        if strata_config:
            # Create a lookup for strata
            strata_data = {"id": ids}
            for col, type_ in strata_config.items():
                if type_ == "cat":
                    # Random categories (A, B, C, D)
                    strata_data[col] = np.random.choice(["North", "South", "East", "West"], size=n_samples)
                elif type_ == "cont":
                    # Continuous (e.g., Age 18-80)
                    strata_data[col] = np.random.randint(18, 80, size=n_samples)

            strata_df = pd.DataFrame(strata_data)
            df = df.merge(strata_df, on="id", how="left")

        # 4. Inject Missing Data (optional)
        if missing_pct > 0:
            # Create a boolean mask
            # We only mask metrics, not IDs or Dates
            metric_cols = [c for c in df.columns if "metric" in c]

            for col in metric_cols:
                mask = np.random.random(len(df)) < missing_pct
                df.loc[mask, col] = np.nan

        return df

    return _generator


@pytest.fixture
def basic_df(make_data):
    """Standard Time Series DataFrame (Small)."""
    return make_data(n_samples=100, n_metrics=2, n_days=15)


@pytest.fixture
def static_df(make_data):
    """Standard Static DataFrame (No dates)."""
    return make_data(n_samples=100, n_metrics=2, n_days=0)


@pytest.fixture
def stratified_df(make_data):
    """Time Series DataFrame with Stratification cols."""
    return make_data(n_samples=200, n_metrics=2, n_days=15, strata_config={"region": "cat", "age": "cont"})


@pytest.fixture
def large_benchmark_df(make_data):
    """Large dataset for speed benchmarking."""
    return make_data(n_samples=10000, n_metrics=3, n_days=60, strata_config={"region": "cat"})


ga_params = {"num_generations": 2, "sol_per_pop": 10, "num_parents_mating": 2}
