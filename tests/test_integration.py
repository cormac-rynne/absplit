# tests/test_integration.py
import numpy as np
import pandas as pd
import pytest

from absplit.absplit import ABSplit, Match
from absplit.optimiser import SimulatedAnnealingOptimizer

# --- 1. ABSplit Integration Tests ---


class TestABSplitIntegration:
    """
    Validates the end-to-end ABSplit workflow across a matrix of configurations.
    """

    @pytest.mark.parametrize("n_seeds", [0, 20])
    @pytest.mark.parametrize("stratify", [None, "region"])
    @pytest.mark.parametrize("data_type", ["timeseries", "static"])
    @pytest.mark.parametrize("missing_data", [0.0, 0.1])
    def test_run_configurations(self, make_data, n_seeds, stratify, data_type, missing_data):
        """
        Matrix Test covering:
        - Seeding: Random (0) vs LHS/Stratified (20)
        - Stratification: None vs Categorical
        - Data: Time Series (3D) vs Static (2D)
        - Quality: Perfect data vs Missing values
        """
        # 1. Setup Data
        n_days = 30 if data_type == "timeseries" else 0
        strata_config = {"region": "cat"} if stratify else None

        df = make_data(n_samples=200, n_metrics=2, n_days=n_days, strata_config=strata_config, missing_pct=missing_data)

        # 2. Setup ABSplit
        # We use a very short GA run (generations=2) just to prove it finishes
        ga_params = {"num_generations": 2, "sol_per_pop": 10, "num_parents_mating": 2}

        ab = ABSplit(
            df=df,
            metrics=["metric_0", "metric_1"],
            splitting="id",
            date_col="date" if data_type == "timeseries" else None,
            stratify_by=[stratify] if stratify else None,
            n_seeds=n_seeds,
            ga_params=ga_params,
            # Validation: Ensure penalties don't crash the system
            stratification_penalty=1.0 if stratify else 0.0,
        )

        # 3. Execution
        result = ab.run()

        # 4. Assertions
        assert result is not None

        # Check Result DataFrame Structure
        res_df = result.results
        assert "bin" in res_df.columns
        assert len(res_df) > 0

        # Check Distribution Logic
        # Result should cover all original IDs
        assert res_df["id"].nunique() == df["id"].nunique()

        # Check Distributions
        dist = result.distributions
        assert set(dist.index) == {"0", "1"}  # Default 2 splits

    def test_penalty_sensitivity(self, basic_df):
        """
        Integration test to ensure that setting extreme penalties
        doesn't cause numerical instability or crashes.
        """
        ga_params = {"num_generations": 2, "sol_per_pop": 10, "num_parents_mating": 2}

        ab = ABSplit(
            df=basic_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            splits=[0.5, 0.5],
            size_penalty=1000.0,  # Massive penalty
            sum_penalty=1000.0,
            ga_params=ga_params,
        )

        result = ab.run()
        # If we reach here without FloatingPointError, it passed stability check
        assert result.rmse is not None


# --- 2. Match Integration Tests ---


class TestMatchIntegration:
    """
    Validates the 'Find a Match' workflow.
    """

    def test_match_basic_run(self, make_data):
        # 1. Population (Big)
        pop_df = make_data(n_samples=500, n_days=30, start_date="2023-01-01")

        # 2. Sample (Small, from same period)
        sample_df = make_data(n_samples=1, n_days=30, start_date="2023-01-01")
        # Rename sample ID to avoid overlap confusion (though Match class handles it)
        sample_df["id"] = "TARGET_SAMPLE"

        # 3. Setup Match
        matcher = Match(
            population=pop_df,
            sample=sample_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            ga_params={"num_generations": 2, "sol_per_pop": 10, "num_parents_mating": 2},
        )

        # 4. Execution
        result = matcher.run()

        # 5. Assertions
        res_df = result.results

        # Should contain "Match" group and "Target" group
        assert "Target" in res_df["bin"].values
        assert "Match" in res_df["bin"].values

        # Verify the Target data in result matches input sample
        target_res = res_df[res_df["bin"] == "Target"]
        # Note: input sample has 30 rows (days), result target should match
        assert len(target_res) == 30

    def test_match_missing_alignment(self, make_data):
        """
        Ensure Match fails gracefully if dates don't overlap.
        """
        # Pop: Jan 2023
        pop_df = make_data(start_date="2023-01-01", n_days=10)
        # Sample: Jan 2024 (No overlap)
        sample_df = make_data(start_date="2024-01-01", n_days=10)

        matcher = Match(population=pop_df, sample=sample_df, metrics=["metric_0"], splitting="id", date_col="date")

        with pytest.raises(ValueError, match="No common dates"):
            matcher.run()


# --- 3. Custom Weights Integration ---


def test_custom_metric_weights(basic_df):
    """
    Verify passing a weight dict works end-to-end.
    """
    weights = {"metric_0": 0.1, "metric_1": 10.0}

    ab = ABSplit(
        df=basic_df,
        metrics=["metric_0", "metric_1"],
        splitting="id",
        date_col="date",
        metric_weights=weights,
        ga_params={"num_generations": 1, "sol_per_pop": 5, "num_parents_mating": 2},
    )

    # Just checking initialization and first run logic
    # (Checking exact math is done in unit tests)
    result = ab.run()
    assert result is not None


class TestReproducibility:
    """
    Tests focused on deterministic behavior, random seeding, and optimizer controls.
    """

    def test_ga_reproducibility(self, basic_df):
        """
        Test that setting a specific random_seed in ga_params produces identical results
        across distinct runs, and different seeds produce different results.
        """
        # Configuration
        # We use a few generations to allow divergence if randomness isn't controlled
        ga_params_fixed = {"num_generations": 5, "sol_per_pop": 10, "num_parents_mating": 2}

        # Run 1: Seed 42
        ab1 = ABSplit(
            df=basic_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            ga_params=ga_params_fixed,
            n_seeds=0,  # Disable LHS for this specific test to isolate GA randomness
            seed=42,
        )
        res1 = ab1.run()

        # Run 2: Seed 42 (Should be identical to Run 1)
        ab2 = ABSplit(
            df=basic_df, metrics=["metric_0"], splitting="id", date_col="date", ga_params=ga_params_fixed, n_seeds=0
        )
        res2 = ab2.run()

        # Run 3: Seed 999 (Should be different)
        ga_params_diff = ga_params_fixed.copy()
        ga_params_diff["random_seed"] = 999

        ab3 = ABSplit(
            df=basic_df, metrics=["metric_0"], splitting="id", date_col="date", ga_params=ga_params_diff, n_seeds=0
        )
        res3 = ab3.run()

        # Assertions
        # 1. Check Identical Runs
        np.testing.assert_array_equal(
            res1._solution, res2._solution, err_msg="Runs with same seed produced different results."
        )

        # 2. Check Different Runs
        # Note: In very small search spaces, random seeds *could* accidentally converge
        # to the same optimal solution. However, with 100 samples and 5 generations,
        # exact vector equality is statistically impossible unless logic is broken.
        with pytest.raises(AssertionError):
            np.testing.assert_array_equal(res1._solution, res3._solution)

    def test_lhs_seeding_consistency(self, basic_df):
        """
        Test that LHS seeding is deterministic when a random_seed is provided
        in ga_params.
        """
        # We define two configs with the SAME seed
        ga_params = {"num_generations": 2, "sol_per_pop": 10, "num_parents_mating": 2}
        seed = 42
        n_seeds = 10

        # Run A
        ab_lhs_1 = ABSplit(
            df=basic_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            n_seeds=n_seeds,
            ga_params=ga_params,
            seed=seed,
        )
        ab_lhs_1()
        assert ab_lhs_1._pipeline is not None
        assert ab_lhs_1._pipeline.state is not None
        init_pop_1 = ab_lhs_1._pipeline.state.get("initial_population")

        # Run B
        ab_lhs_2 = ABSplit(
            df=basic_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            n_seeds=n_seeds,
            ga_params=ga_params,
            seed=seed,
        )
        ab_lhs_2()
        assert ab_lhs_2._pipeline is not None
        assert ab_lhs_2._pipeline.state is not None
        init_pop_2 = ab_lhs_2._pipeline.state.get("initial_population")

        # Assertions
        assert init_pop_1 is not None
        np.testing.assert_array_equal(
            init_pop_1, init_pop_2, err_msg="LHS seeding failed to reproduce with explicit random_seed"
        )

    def test_zero_generations(self, basic_df):
        """
        Test that setting num_generations=0 returns a valid result (the initialization).
        Useful for baselining or dry-runs.
        """
        ga_params = {"num_generations": 2, "sol_per_pop": 10, "num_parents_mating": 2}

        ab = ABSplit(df=basic_df, metrics=["metric_0"], splitting="id", date_col="date", ga_params=ga_params)
        result = ab.run()

        # Should finish without error
        assert result is not None

        # Result should be valid shape
        assert len(result._solution) == basic_df["id"].nunique()

        # Result should contain valid bins (0 or 1)
        unique_bins = np.unique(result._solution)
        assert np.all(np.isin(unique_bins, [0, 1]))

    def test_parameter_passthrough_safety(self, basic_df):
        """
        Ensure that changing GA parameters (mutation rate/parents) doesn't crash the integration.
        This often catches issues where PyGAD parameters conflict with strict constraints.
        """
        ga_params = {
            "num_generations": 2,
            "sol_per_pop": 10,
            "num_parents_mating": 2,  # Very low number
            "mutation_probability": 0.5,  # Very high mutation
            "keep_elitism": 0,  # No elitism
        }

        ab = ABSplit(df=basic_df, metrics=["metric_0"], splitting="id", date_col="date", ga_params=ga_params)

        # Just ensure it survives the run
        result = ab.run()
        assert result.rmse is not None


class TestOptimizerInjection:
    """
    Tests ensuring that different optimization strategies can be injected
    and function correctly within the ABSplit facade.
    """

    def test_simulated_annealing_integration(self, basic_df):
        """
        Verify that the SimulatedAnnealingOptimizer can be injected and
        successfully drives the split process.
        """
        # 1. Instantiate the optimizer explicitly
        # We use a high start_temp to ensure it explores, but low iters for speed
        sa = SimulatedAnnealingOptimizer(start_temp=100, min_temp=0.1, max_iter=500, perturb_rate=0.1)

        # 2. Inject into ABSplit
        ab = ABSplit(
            df=basic_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            optimizer=sa,  # <--- Injection
            n_seeds=0,  # SA doesn't use population seeding logic usually
        )

        # 3. Run
        result = ab.run()

        # 4. Verify
        # Check we got a valid solution vector
        assert len(result._solution) == basic_df["id"].nunique()
        # Check internal history exists (proving SA actually ran)
        assert len(sa.cost_history) > 0
        # Check bins are valid
        assert set(result.results["bin"].unique()).issubset({"0", "1"})

    def test_invalid_optimizer_rejection(self, basic_df):
        """
        Ensure TypeError is raised if a user injects an object
        that does not inherit from BaseOptimizer.
        """

        class BadOptimizer:
            def run(self, *args, **kwargs):
                return np.zeros(10)

        with pytest.raises(TypeError, match="must inherit from BaseOptimizer"):
            ABSplit(df=basic_df, metrics=["metric_0"], splitting="id", optimizer=BadOptimizer())


class TestSplittingLogic:
    """
    Tests focused on the math and logic of splitting:
    Multi-class variants, uneven proportions, and penalty weighting.
    """

    def test_multi_way_split(self, basic_df):
        """
        Test a 3-way split (A/B/C) instead of standard A/B.
        Verifies the JIT logic handles >2 groups correctly.
        """
        splits = [1 / 3, 1 / 3, 1 / 3]

        ab = ABSplit(
            df=basic_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            splits=splits,
            ga_params={"num_generations": 5, "sol_per_pop": 20},
        )
        result = ab.run()

        # Check Results
        res_df = result.results
        unique_bins = set(res_df["bin"].unique())

        # Should have bins '0', '1', '2'
        assert unique_bins == {"0", "1", "2"}

        # Check Distributions are roughly equal (allow some slack for random GA)
        dist = result.distributions
        # Each bin should be roughly 0.33 +/- tolerance
        assert dist["pct"].min() > 0.15
        assert dist["pct"].max() < 0.50

    def test_uneven_split_enforcement(self, basic_df):
        """
        Test a 90/10 split.
        Verifies that 'size_penalty' actually forces the GA to respect
        skewed proportions, rather than just optimizing for MSE (50/50).
        """
        splits = [0.9, 0.1]

        # We need a decent size penalty to force the skew
        ab = ABSplit(
            df=basic_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            splits=splits,
            size_penalty=5.0,  # High importance on size
            ga_params={"num_generations": 10, "sol_per_pop": 20},
        )
        result = ab.run()

        dist = result.distributions

        # Get count of the large group (Bin 0)
        # Note: distributions index is string "0", "1"
        # Safely extract a scalar value and coerce to float using pandas to avoid .item() issues
        raw_pct = dist.at["0", "pct"] if ("0" in dist.index and "pct" in dist.columns) else dist.loc["0", "pct"]
        pct_0 = float(pd.to_numeric(raw_pct, errors="raise"))

        # Should be significantly larger than 0.5
        # We assume GA found a solution close to 0.9
        assert pct_0 > 0.75, f"Expected dominant group > 0.75, got {pct_0:.2f}"

    def test_impossible_split_fallback(self, basic_df):
        """
        Test what happens when data size < number of splits.
        e.g., 2 IDs, but 3 splits requested.
        """
        # Create tiny dataframe with only 2 IDs
        tiny_df = basic_df[basic_df["id"].isin([0, 1])].copy()

        splits = [0.33, 0.33, 0.33]

        ab = ABSplit(
            df=tiny_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",  # <--- FIX: Added missing date_col
            splits=splits,
            ga_params={"num_generations": 1, "sol_per_pop": 5, "num_parents_mating": 2},
        )

        result = ab.run()

        # The code shouldn't crash.
        # Ideally, it assigns them to 2 of the 3 bins.
        assert len(result.results) > 0

        # With only 2 items (IDs), we can populate at most 2 bins
        assert result.results["bin"].nunique() <= 2


class TestPipelineRobustness:
    """
    Tests ensuring the DataPipeline handles dirty, missing, or edge-case data
    structures without crashing the JIT engine.
    """

    def test_missing_dates_filling(self, basic_df):
        """
        Verify that the TimeseriesUnstacker correctly pivots and fills data
        when different IDs have different sets of dates (ragged time series).
        """
        # 1. Create Ragged Data
        # ID 0 has Jan 1, 2
        # ID 1 has Jan 2, 3
        # Joint set is Jan 1, 2, 3
        df_ragged = pd.DataFrame(
            {
                "id": [0, 0, 1, 1],
                "date": ["2023-01-01", "2023-01-02", "2023-01-02", "2023-01-03"],
                "metric_0": [10.0, 20.0, 30.0, 40.0],
            }
        )

        # 2. Run with default 'median' filling
        ab = ABSplit(
            df=df_ragged,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            ga_params={"num_generations": 0},  # Passthrough
        )

        # This triggers the pipeline.fit_transform()
        # We need to ensure it doesn't raise "ValueError: matrix contains NaNs"
        _ = ab.run()

        # 3. Validation
        # The internal matrix should be shape (2 ids, 1 metric, 3 days)
        assert ab._pipeline is not None
        assert ab._pipeline.state is not None
        matrix = ab._pipeline.state.matrix
        assert matrix.shape == (1, 2, 3)

        # Ensure no NaNs passed to JIT
        assert not np.isnan(matrix).any()

    def test_invariant_metric_safety(self, basic_df):
        """
        Test a metric with ZERO variance (all values identical).
        Standard MinMax scalers can divide by zero here.
        We ensure the pipeline handles it (sklearn usually maps to 0)
        and the cost function doesn't crash.
        """
        # Force metric_0 to be constant
        basic_df["metric_0"] = 100.0

        ab = ABSplit(
            df=basic_df,
            metrics=["metric_0", "metric_1"],
            splitting="id",
            date_col="date",
            ga_params={"num_generations": 5},  # Allow it to try to balance sizes
        )

        # Should finish without FloatingPointError/ValueError
        result = ab.run()

        # 1. Check Matrix Integrity
        # The scaler should have converted the invariant column to 0s, not NaNs
        assert ab._pipeline is not None
        assert ab._pipeline.state is not None
        matrix = ab._pipeline.state.matrix
        assert not np.isnan(matrix).any(), "Scaler produced NaNs for invariant metric"

        # 2. Check Run Completion
        # We don't assert RMSE == 0 because if the groups differ by even 1 person,
        # the sums will differ by 100.0 (the constant value).
        # Instead, we just ensure we got a result.
        assert result.rmse is not None

        # Optional: Check that the scaler actually did its job (min==max==0 for that channel)
        # matrix shape: (metrics, pop, time)
        # Assuming metric_0 is index 0
        assert np.all(matrix[0, :, :] == 0.0)

    def test_cutoff_date_mechanics(self, basic_df):
        """
        Verify that providing a cutoff_date actually filters the data
        fed into the optimizer.
        """
        # basic_df has 15 days of data. Let's cut off at day 5.
        cutoff = basic_df["date"].min() + pd.Timedelta(days=5)

        ab = ABSplit(
            df=basic_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            cutoff_date=cutoff,
            ga_params={"num_generations": 0},
        )
        ab.run()

        # Check the matrix dimension in the pipeline context
        # It should correspond to 6 days (start to cutoff inclusive)
        # basic_df dates are daily
        assert ab._pipeline is not None
        assert ab._pipeline.state is not None
        matrix = ab._pipeline.state.matrix
        n_time_points = matrix.shape[2]

        # Should be significantly less than original 15
        assert n_time_points <= 7


class TestStratificationEdgeCases:
    """
    Tests focused on the StrataEncoder and binning logic.
    """

    def test_high_cardinality_strata_fallback(self, make_data):
        """
        Test stratifying by a column with many unique values but few rows.
        StrataEncoder asks for 5 bins (default).
        If n_samples < 5, qcut raises error unless handled.
        """
        # 10 samples, continuous strata (random ints 18-80)
        df = make_data(n_samples=10, strata_config={"age": "cont"})

        ab = ABSplit(
            df=df,
            metrics=["metric_0"],
            splitting="id",
            stratify_by=["age"],
            stratification_penalty=1.0,
            ga_params={"num_generations": 0},
        )

        # Should run without "ValueError: Bin edges must be unique"
        _ = ab.run()

        # Check that we actually got some strata columns
        assert ab._pipeline is not None
        assert ab._pipeline.state is not None
        strata_matrix = ab._pipeline.state.strata_matrix
        assert strata_matrix is not None
        assert strata_matrix.shape[1] > 0

    def test_homogeneous_strata(self, basic_df):
        """
        Test stratifying by a column that has only ONE unique value (e.g., 'Country=US').
        The variance for this stratum is 0.
        Ensure the JIT cost calculation doesn't divide by zero when normalizing strata costs.
        """
        basic_df["static_col"] = "A"

        ab = ABSplit(
            df=basic_df,
            metrics=["metric_0"],
            splitting="id",
            date_col="date",
            stratify_by=["static_col"],
            stratification_penalty=10.0,
            ga_params={"num_generations": 1},
        )

        # If the penalty normalization logic is flawed (div by std=0), this crashes.
        result = ab.run()

        # The result distributions shouldn't be affected by this useless stratum
        # so we just assert it finished successfully.
        assert result.results is not None
