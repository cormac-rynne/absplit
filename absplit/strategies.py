# absplit/strategies.py
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from absplit import log

# try/except block allows the code to run even if numba isn't installed
# (falling back to python, though here we assume it is installed for the optimization)
try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    logger = log.get_logger(__name__)
    logger.warning("Numba not found. Install 'numba' for significant performance improvements.")

    # Dummy decorator if numba is missing
    def njit(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


logger = log.get_logger(__name__)

# --- Numba Optimized Functions ---


@njit(fastmath=True, cache=True)
def _jit_calculate_absplit_components(
    solution, matrix, weights, splits_factor, expected_proportions, strata_matrix, total_strata_counts, use_strat
):
    """
    JIT-compiled core calculation for ABSplit.
    Avoids large mask allocations by looping once over the population.
    """
    n_metrics, n_pop, n_time = matrix.shape
    n_groups = len(expected_proportions)

    # 1. Initialize Accumulators
    # Shape: (metrics, groups, time)
    group_aggs = np.zeros((n_metrics, n_groups, n_time), dtype=np.float64)
    # Shape: (groups,)
    group_counts = np.zeros(n_groups, dtype=np.float64)

    # Stratification accumulators
    # We use a trick: if not using strat, we just don't populate/read this.
    # Numba needs defined types, so we assume strata_matrix is passed even if empty.
    n_strata_cols = strata_matrix.shape[1]
    # Shape: (groups, strata_cols)
    group_strata_counts = np.zeros((n_groups, n_strata_cols), dtype=np.float64)

    # 2. Single Pass Aggregation (The heavy lifting)
    for p in range(n_pop):
        g = solution[p]  # The group ID assigned to this person

        # Count size
        group_counts[g] += 1

        # Sum metrics
        for m in range(n_metrics):
            for t in range(n_time):
                group_aggs[m, g, t] += matrix[m, p, t]

        # Sum strata (if enabled)
        if use_strat:
            for s in range(n_strata_cols):
                # strata_matrix is usually 0 or 1, but we treat as float sum
                group_strata_counts[g, s] += strata_matrix[p, s]

    # 3. Calculate MSE (Between Groups)
    # Apply weights and split factors
    # weighted_costs shape: (metrics, groups, time)
    # weights: (metrics, 1, 1) -> broadcast manually or effectively via loop

    raw_mse = 0.0

    # We iterate groups to compare g vs g+1 (cyclical)
    for g in range(n_groups):
        g_next = (g + 1) % n_groups

        # Sum Deviation Penalty
        # Sum over time for this group vs next group
        sum_g = 0.0
        sum_next = 0.0

        for m in range(n_metrics):
            w = weights[m]
            sf_g = splits_factor[g]
            sf_next = splits_factor[g_next]

            # MSE Calculation Loop
            for t in range(n_time):
                # Calculate weighted value for specific point
                val_g = group_aggs[m, g, t] * sf_g * w
                val_next = group_aggs[m, g_next, t] * sf_next * w

                diff = val_g - val_next
                raw_mse += diff * diff

                # Accumulate for Sum Penalty
                sum_g += val_g
                sum_next += val_next

    # 4. Calculate Size Penalty
    raw_size = 0.0
    for g in range(n_groups):
        expected = n_pop * expected_proportions[g]
        raw_size += abs(group_counts[g] - expected)

    # 5. Calculate Sum Penalty
    # Note: Logic above computed sum_g inside the loop, but we need
    # the total sum difference across all groups.
    # Let's re-calculate sum penalty cleanly to ensure logic matches original:
    # "sum_per_group = weighted_costs.sum(axis=2)"
    raw_sum = 0.0
    for g in range(n_groups):
        g_next = (g + 1) % n_groups
        total_val_g = 0.0
        total_val_next = 0.0

        for m in range(n_metrics):
            for t in range(n_time):
                total_val_g += group_aggs[m, g, t] * splits_factor[g] * weights[m]
                total_val_next += group_aggs[m, g_next, t] * splits_factor[g_next] * weights[m]

        raw_sum += abs(total_val_g - total_val_next)

    # 6. Stratification Penalty
    raw_strat = 0.0
    if use_strat:
        for g in range(n_groups):
            for s in range(n_strata_cols):
                actual = group_strata_counts[g, s]
                expected = total_strata_counts[s] * expected_proportions[g]
                raw_strat += abs(actual - expected)

    return raw_mse, raw_size, raw_sum, raw_strat


@njit(fastmath=True, cache=True)
def _jit_calculate_match_cost(solution, matrix, target_vector, weights):
    """
    JIT-compiled cost for Match.
    """
    n_metrics, n_pop, n_time = matrix.shape

    # 1. Accumulate Candidate Vector
    candidate_vector = np.zeros((n_metrics, n_time), dtype=np.float64)

    for p in range(n_pop):
        if solution[p] == 1:
            for m in range(n_metrics):
                for t in range(n_time):
                    candidate_vector[m, t] += matrix[m, p, t]

    # 2. Calculate MSE against Target
    mse_sum = 0.0
    count = 0

    for m in range(n_metrics):
        w = weights[m]
        for t in range(n_time):
            diff = target_vector[m, t] - candidate_vector[m, t]
            mse_sum += w * (diff * diff)
            count += 1

    if count == 0:
        return 0.0

    return mse_sum / count


# --- Strategy Classes ---


class BaseCostStrategy(ABC):
    """
    Abstract base class for cost calculation strategies.
    Acts as a Functor for PyGAD.
    """

    def __init__(self, data_matrix: np.ndarray, metric_weights: np.ndarray, **kwargs):
        self.matrix = data_matrix.astype(np.float64)  # Ensure float64 for Numba
        # Flatten weights for easier JIT handling if needed,
        # but 1D array is best passed to JIT
        self.weights = metric_weights.astype(np.float64)
        self.kwargs = kwargs

        self._cache = {}
        self._cache_hits = 0

    @abstractmethod
    def calculate_cost(self, solution: np.ndarray) -> float:
        pass

    def __call__(self, ga_instance, solution, solution_idx):
        # try:
        #     cost = self.calculate_cost(solution)
        #     return 1.0 / (cost + 1e-5)
        # except Exception as e:
        #     logger.error(f"Error in fitness calculation: {e}")
        #     return 0.0
        try:
            # 1. Check Cache
            # solution is np.ndarray. tobytes() is fast hashable key.
            sol_key = solution.tobytes()
            if sol_key in self._cache:
                self._cache_hits += 1
                cost = self._cache[sol_key]
            else:
                # 2. Calculate
                cost = self.calculate_cost(solution)
                self._cache[sol_key] = cost

            return 1.0 / (cost + 1e-5)
        except Exception as e:
            logger.error(f"Error in fitness calculation: {e}")
            return 0.0


class ABSplitCost(BaseCostStrategy):
    def __init__(
        self,
        data_matrix: np.ndarray,
        metric_weights: np.ndarray,
        splits: list,
        strata_matrix: Optional[np.ndarray] = None,
        stratification_penalty: float = 0.0,
        size_penalty: float = 0.0,
        sum_penalty: float = 0.0,
    ):
        super().__init__(data_matrix, metric_weights)

        self.splits = np.array(splits, dtype=np.float64)
        self.splits_factor = self.splits.sum() / self.splits
        self.expected_proportions = self.splits / self.splits.sum()

        # Strata Setup
        self.use_strat = False
        if strata_matrix is not None and stratification_penalty > 0:
            self.strata_matrix = strata_matrix.astype(np.float64)
            self.total_strata_counts = self.strata_matrix.sum(axis=0).astype(np.float64)
            self.use_strat = True
        else:
            # Create dummy arrays for Numba signature compatibility
            self.strata_matrix = np.zeros((1, 1), dtype=np.float64)
            self.total_strata_counts = np.zeros(1, dtype=np.float64)

        self.strat_penalty = stratification_penalty
        self.size_penalty = size_penalty
        self.sum_penalty = sum_penalty
        self.pop_size = self.matrix.shape[1]

        # Normalization
        logger.info("Estimating baseline costs...")
        base_mse, base_size, base_sum, base_strat = self._estimate_baselines(n_trials=20)

        self.base_mse = base_mse if base_mse > 1e-9 else 1.0
        self.base_size = base_size if base_size > 1e-9 else 1.0
        self.base_sum = base_sum if base_sum > 1e-9 else 1.0
        self.base_strat = base_strat if base_strat > 1e-9 else 1.0

    def _estimate_baselines(self, n_trials=10):
        mses, sizes, sums, strats = [], [], [], []
        n_variants = len(self.splits)

        for _ in range(n_trials):
            random_sol = np.random.randint(0, n_variants, size=self.pop_size)
            m, sz, sm, st = self._calculate_components(random_sol)
            mses.append(m)
            sizes.append(sz)
            sums.append(sm)
            strats.append(st)
        return np.mean(mses), np.mean(sizes), np.mean(sums), np.mean(strats)

    def _calculate_components(self, solution: np.ndarray):
        # Delegate to JIT function
        # solution comes from PyGAD as float sometimes, cast to int
        sol_int = solution.astype(np.int32)

        return _jit_calculate_absplit_components(
            sol_int,
            self.matrix,
            self.weights,
            self.splits_factor,
            self.expected_proportions,
            self.strata_matrix,
            self.total_strata_counts,
            self.use_strat,
        )

    def calculate_cost(self, solution: np.ndarray) -> float:
        raw_mse, raw_size, raw_sum, raw_strat = self._calculate_components(solution)

        norm_mse = raw_mse / self.base_mse
        norm_size = (raw_size / self.base_size) * self.size_penalty
        norm_sum = (raw_sum / self.base_sum) * self.sum_penalty

        norm_strat = 0.0
        if self.use_strat:
            norm_strat = (raw_strat / self.base_strat) * self.strat_penalty

        return float(norm_mse + norm_size + norm_sum + norm_strat)


class MatchCost(BaseCostStrategy):
    """
    Calculates cost for finding a sub-population that matches a target sample.
    """

    def __init__(self, population_matrix: np.ndarray, sample_matrix: np.ndarray, metric_weights: np.ndarray):

        super().__init__(population_matrix, metric_weights)

        # Pre-calculate target (metrics, time)
        self.target_vector = sample_matrix.sum(axis=1).astype(np.float64)

    def calculate_cost(self, solution: np.ndarray) -> float:
        # Delegate to JIT
        return _jit_calculate_match_cost(solution.astype(np.int32), self.matrix, self.target_vector, self.weights)
