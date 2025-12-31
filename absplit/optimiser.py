# absplit/optimiser.py
import math
import random
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pygad

from absplit import log
from absplit.strategies import BaseCostStrategy

logger = log.get_logger(__name__)


class BaseOptimizer(ABC):
    """
    Abstract base class for all optimization strategies.
    Ensures any solver (GA, Simulated Annealing, Random Search) adheres to the same contract.
    """

    def __init__(self, **kwargs):
        """
        Args:
            **kwargs: Parameters specific to the optimizer implementation.
        """
        self.params = kwargs

    @abstractmethod
    def run(
        self,
        strategy: BaseCostStrategy,
        vector_length: int,
        num_variants: int,
        initial_population: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Executes the optimization.

        Args:
            strategy (BaseCostStrategy): The cost function object.
            vector_length (int): The length of the solution vector (e.g., population size).
            num_variants (int): The number of possible bins (e.g., 2 for A/B split).

        Returns:
            np.ndarray: The best solution vector found.
        """
        pass


class PyGADOptimizer(BaseOptimizer):
    """
    Genetic Algorithm optimizer using the PyGAD library.
    Best for finding global optima in complex, non-convex landscapes.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Default PyGAD configuration
        self.default_params = {
            # Population & Duration
            "num_generations": 200,
            "sol_per_pop": 100,
            # Selection & Mating
            "num_parents_mating": 20,
            "parent_selection_type": "tournament",
            "keep_elitism": 2,
            # Crossover (CRITICAL)
            "crossover_type": "uniform",  # See explanation below.
            "crossover_probability": 0.8,
            # Mutation
            "mutation_type": "scramble",
            "mutation_probability": 0.1,
            # Other
            "suppress_warnings": True,
        }
        # Update defaults with user kwargs
        self.run_params = self.default_params.copy()
        self.run_params.update(self.params)
        self.ga_instance = None

    def run(
        self,
        strategy: BaseCostStrategy,
        vector_length: int,
        num_variants: int,
        initial_population: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if vector_length < 2:
            logger.warning("Vector length < 2, skipping optimization.")
            return np.zeros(vector_length)

        def fitness_wrapper(ga_instance, solution, solution_idx):
            return strategy(ga_instance, solution, solution_idx)

        essentials = {
            "num_genes": vector_length,
            "init_range_low": 0,
            "init_range_high": num_variants,
            "random_mutation_min_val": 0,
            "random_mutation_max_val": num_variants,
            "gene_type": int,
            "fitness_func": fitness_wrapper,
        }

        # Add initial_population if available
        if initial_population is not None:
            essentials["initial_population"] = initial_population

        full_params = {**self.run_params, **essentials}

        logger.info(f"Starting Genetic Algorithm: {full_params['num_generations']} generations")

        self.ga_instance = pygad.GA(**full_params)

        # FIX: Handle 0 generations gracefully
        if full_params["num_generations"] > 0:
            self.ga_instance.run()
            solution, fitness, _ = self.ga_instance.best_solution()
            logger.info(f"GA Complete. Best Fitness: {fitness:.5f}")
        else:
            logger.info("Generations=0: Skipping evolution.")
            # If we have an initial population, return the first candidate
            if initial_population is not None and len(initial_population) > 0:
                solution = initial_population[0]
            else:
                # Fallback to random if no population provided
                solution = np.random.randint(0, num_variants, vector_length)

        return solution

    def plot_fitness(self, title="Generation Fitness"):
        if self.ga_instance:
            self.ga_instance.plot_fitness(title=title)


class SimulatedAnnealingOptimizer(BaseOptimizer):
    """
    Simulated Annealing optimizer.
    Probabilistically accepts worse solutions early on to escape local minima.
    Generally faster per iteration than GA but works on a single solution.
    """

    def __init__(self, start_temp=1000, alpha=0.995, min_temp=0.1, max_iter=10000, perturb_rate=0.05, **kwargs):
        """
        Args:
            start_temp (float): Initial temperature.
            alpha (float): Cooling rate (geometric decay).
            min_temp (float): Stop when temperature drops below this.
            max_iter (int): Maximum number of iterations.
            perturb_rate (float): % of genes to flip during neighbor generation.
        """
        super().__init__(**kwargs)
        self.start_temp = start_temp
        self.alpha = alpha
        self.min_temp = min_temp
        self.max_iter = max_iter
        self.perturb_rate = perturb_rate
        self.cost_history = []

    def run(
        self,
        strategy: BaseCostStrategy,
        vector_length: int,
        num_variants: int,
        initial_population: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        logger.info("Starting Simulated Annealing...")

        # 1. Initial Solution
        if initial_population is not None and len(initial_population) > 0:
            # SA works on a single solution. If a population is provided (e.g., from LHS),
            # we pick the first individual as our starting point.
            current_sol = initial_population[0].copy()
            logger.debug("Initialized SA with provided population seed.")
        else:
            # Fallback to random
            current_sol = np.random.randint(0, num_variants, vector_length)

        current_cost = strategy.calculate_cost(current_sol)

        best_sol = current_sol.copy()
        best_cost = current_cost

        temp = self.start_temp
        iter_count = 0

        # Number of bits to flip per iteration (dynamic based on size, at least 1)
        n_flip = max(1, int(vector_length * self.perturb_rate))

        while temp > self.min_temp and iter_count < self.max_iter:
            # 2. Generate Neighbor (Perturbation)
            neighbor_sol = current_sol.copy()

            # Select N random indices to flip
            flip_indices = np.random.choice(vector_length, n_flip, replace=False)

            # Flip values (modulo num_variants ensures valid bin ID)
            # e.g., if bin is 0, becomes 1. If bin is 1 (and variant=2), becomes 0.
            if num_variants == 2:
                # Boolean flip for binary is faster
                neighbor_sol[flip_indices] = 1 - neighbor_sol[flip_indices]
            else:
                # Random change for multi-class
                shifts = np.random.randint(1, num_variants, size=len(flip_indices))
                neighbor_sol[flip_indices] = (neighbor_sol[flip_indices] + shifts) % num_variants

            # 3. Calculate Cost
            neighbor_cost = strategy.calculate_cost(neighbor_sol)

            # 4. Acceptance Probability
            cost_diff = neighbor_cost - current_cost

            # If neighbor is better (negative diff), accept always.
            # If neighbor is worse (positive diff), accept with probability P = exp(-diff / T)
            if cost_diff < 0:
                accept = True
            else:
                try:
                    p = math.exp(-cost_diff / temp)
                except OverflowError:
                    p = 0
                accept = random.random() < p

            if accept:
                current_sol = neighbor_sol
                current_cost = neighbor_cost

                # Keep track of global best
                if current_cost < best_cost:
                    best_cost = current_cost
                    best_sol = current_sol.copy()

            # 5. Cool down
            temp *= self.alpha
            iter_count += 1

            # Logging (sparse)
            if iter_count % 500 == 0:
                self.cost_history.append(current_cost)
                logger.debug(f"SA Iter {iter_count}: Temp={temp:.2f}, Cost={current_cost:.5f}, Best={best_cost:.5f}")
        temp = self.start_temp
        iter_count = 0
        logger.info(f"SA Complete. Final Cost: {best_cost:.5f}")
        return best_sol

    def plot_fitness(self, title="Simulated Annealing Cost"):
        import matplotlib.pyplot as plt

        if not self.cost_history:
            logger.warning("No history to plot.")
            return

        plt.figure()
        plt.plot(self.cost_history)
        plt.title(title)
        plt.xlabel("Checkpoint (x500 iters)")
        plt.ylabel("Cost (Lower is better)")
        plt.show()
