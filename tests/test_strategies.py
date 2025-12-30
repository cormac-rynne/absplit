import numpy as np
import pytest

from absplit.strategies import ABSplitCost, MatchCost

# --- Fixtures for Controlled Data ---


@pytest.fixture
def tiny_matrix():
    """
    Creates a tiny, predictable matrix for manual calculation verification.
    Shape: (1 Metric, 4 People, 2 Days)
    """
    # Person 0: [10, 10]
    # Person 1: [10, 10]
    # Person 2: [20, 20]
    # Person 3: [20, 20]
    data = np.array([[[10, 10], [10, 10], [20, 20], [20, 20]]])
    return data


@pytest.fixture
def strat_matrix():
    """
    Simple Stratification Matrix for 4 people.
    Person 0, 1 are "Type A" (1, 0)
    Person 2, 3 are "Type B" (0, 1)
    """
    return np.array([[1, 0], [1, 0], [0, 1], [0, 1]])


# --- Tests ---


class TestABSplitCost:

    def test_perfect_split_zero_cost(self, tiny_matrix):
        """
        If we split (10, 20) vs (10, 20), the sums are identical (30 vs 30).
        MSE should be 0.
        Size penalty should be 0 (2 vs 2).
        """
        weights = np.array([1.0])
        splits = [0.5, 0.5]

        strategy = ABSplitCost(
            data_matrix=tiny_matrix, metric_weights=weights, splits=splits, size_penalty=1.0, sum_penalty=1.0
        )

        # Perfect solution: [0, 1, 0, 1] -> Group 0 has indices 0, 2 (10+20=30). Group 1 has 1, 3 (10+20=30).
        solution = np.array([0, 1, 0, 1])

        # We access the internal cost calculation directly to bypass the 1/(cost) inversion
        # Note: strategy() calls calculate_cost() but inverts it. We want raw cost.
        cost = strategy.calculate_cost(solution)

        # Expect effectively zero (floating point tolerance)
        assert cost < 1e-6

    def test_imbalanced_split_high_cost(self, tiny_matrix):
        """
        If we split (10, 10) vs (20, 20), the sums are different (20 vs 40).
        Cost should be significantly higher than perfect split.
        """
        weights = np.array([1.0])
        splits = [0.5, 0.5]
        strategy = ABSplitCost(tiny_matrix, weights, splits, size_penalty=1.0)

        # Imbalanced solution: [0, 0, 1, 1]
        solution = np.array([0, 0, 1, 1])

        cost = strategy.calculate_cost(solution)
        assert cost > 0.1  # Definitely not zero

    def test_weight_masking(self):
        """
        If a metric has weight 0, changing its data should not affect cost.
        """
        # 2 Metrics, 2 People, 1 Day
        matrix_a = np.array([[[10], [10]], [[100], [100]]])  # Metric 2 is 100
        matrix_b = np.array([[[10], [10]], [[999], [999]]])  # Metric 2 is 999

        weights = np.array([1.0, 0.0])  # Ignore Metric 2
        splits = [0.5, 0.5]

        strat_a = ABSplitCost(matrix_a, weights, splits)
        strat_b = ABSplitCost(matrix_b, weights, splits)

        sol = np.array([0, 1])

        # Because we seeded baselines differently (randomly), we must compare raw components
        # or mock the baselines. Let's mock baselines for stability.
        strat_a.base_mse = 1.0
        strat_b.base_mse = 1.0

        cost_a = strat_a.calculate_cost(sol)
        cost_b = strat_b.calculate_cost(sol)

        assert cost_a == cost_b

    def test_stratification_penalty(self, tiny_matrix, strat_matrix):
        """
        Test that segregating strata (e.g. all Men in Group A, all Women in Group B)
        results in a higher cost when stratification_penalty > 0.
        """
        weights = np.array([1.0])
        splits = [0.5, 0.5]

        # Setup strategy WITH penalty
        strategy = ABSplitCost(
            tiny_matrix,
            weights,
            splits,
            strata_matrix=strat_matrix,
            stratification_penalty=100.0,  # High penalty to be obvious
        )
        # Mock baselines to isolate strat logic
        strategy.base_mse = 1.0
        strategy.base_strat = 1.0

        # Solution 1: Segregated (Bad)
        # Group 0 gets People 0,1 (Type A). Group 1 gets People 2,3 (Type B).
        bad_sol = np.array([0, 0, 1, 1])

        # Solution 2: Mixed (Good)
        # Group 0 gets 0 (Type A), 2 (Type B). Group 1 gets 1 (Type A), 3 (Type B).
        good_sol = np.array([0, 1, 0, 1])

        cost_bad = strategy.calculate_cost(bad_sol)
        cost_good = strategy.calculate_cost(good_sol)

        assert cost_bad > cost_good


class TestMatchCost:

    def test_exact_match(self):
        """
        If the population contains an exact copy of the sample,
        selecting only that copy should yield Cost = 0.
        """
        # Pop: [10, 20, 30]
        # Sample: [20] (So we want to find Person Index 1)

        # Matrix: (1 Metric, 3 People, 1 Day)
        pop_matrix = np.array([[[10], [20], [30]]])

        # Sample Matrix: (1 Metric, 1 Person, 1 Day)
        samp_matrix = np.array([[[20]]])

        weights = np.array([1.0])

        strategy = MatchCost(pop_matrix, samp_matrix, weights)

        # Solution: Select Index 1 (Binary vector)
        solution = np.array([0, 1, 0])

        cost = strategy.calculate_cost(solution)
        assert cost < 1e-6

    def test_partial_match_averaging(self):
        """
        Match Logic is summed. If we want Target=20, and we pick [10, 30],
        Sum = 40. Wait, MatchCost compares Sum of Selected vs Sum of Target.
        """
        # Pop: [10, 10]
        # Target: [20]
        # Selecting both (10+10) should equal 20. Cost = 0.

        pop_matrix = np.array([[[10], [10]]])
        samp_matrix = np.array([[[20]]])
        weights = np.array([1.0])

        strategy = MatchCost(pop_matrix, samp_matrix, weights)

        # Select both
        solution = np.array([1, 1])

        cost = strategy.calculate_cost(solution)
        assert cost < 1e-6


class TestCaching:
    def test_cache_hit(self, tiny_matrix):
        """Ensure repeated calls with same solution do not re-calculate."""
        weights = np.array([1.0])
        splits = [0.5, 0.5]
        strategy = ABSplitCost(tiny_matrix, weights, splits)

        sol = np.array([0, 1, 0, 1])

        # First call
        _ = strategy(None, sol, 0)
        assert strategy._cache_hits == 0

        # Second call (Same object)
        _ = strategy(None, sol, 0)
        assert strategy._cache_hits == 1

        # Third call (New object, same values) -> distinct memory, but tobytes() is same
        sol_copy = np.array([0, 1, 0, 1])
        _ = strategy(None, sol_copy, 0)
        assert strategy._cache_hits == 2
