import numpy as np
import optuna
import pandas as pd

from absplit import log
from absplit.data import DataPipeline
from absplit.optimiser import PyGADOptimizer
from absplit.strategies import ABSplitCost

logger = log.get_logger(__name__)


class ABSplitTuner:
    """
    Optimizes PyGAD parameters for a specific ABSplit configuration using Optuna.
    Uses 'Pruning' to terminate unpromising trials early.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        metrics: list,
        splitting: str,
        date_col: str = None,
        stratify_by: list = None,
        splits: list = [0.5, 0.5],
        metric_weights: dict = None,
        n_seeds: int = 0,
        **kwargs,
    ):
        """
        Initializes the data and strategy ONCE to save time during tuning.
        """
        self.df = df
        self.metrics = metrics if isinstance(metrics, list) else [metrics]
        self.splitting = splitting
        self.date_col = date_col
        self.splits = splits
        self.metric_weights = metric_weights or {}

        # --- 1. Pre-calculate Data Artifacts (Run Pipeline Once) ---
        logger.info("Initializing Tuner: Pre-processing data...")

        pipeline = DataPipeline(
            metrics=self.metrics,
            splitting_col=self.splitting,
            date_col=self.date_col,
            splits=self.splits,
            seeding_size=n_seeds,
            stratify_by=stratify_by,
            **kwargs,
        )

        data_bundle = pipeline.fit_transform(self.df)
        self.matrix = data_bundle["matrix"]
        self.strata_matrix = data_bundle.get("strata_matrix")
        self.initial_population = data_bundle.get("initial_population")

        # Align weights
        weights = np.ones(len(self.metrics))
        for name, value in self.metric_weights.items():
            if name in self.metrics:
                idx = self.metrics.index(name)
                weights[idx] = value

        # --- 2. Initialize Cost Strategy ---
        # We use the default ABSplitCost.
        # Note: Penalties are fixed here. Tuning penalties is a different problem
        # (tuning the business logic vs tuning the solver).
        self.strategy = ABSplitCost(
            data_matrix=self.matrix,
            metric_weights=weights,
            splits=self.splits,
            strata_matrix=self.strata_matrix,
            stratification_penalty=kwargs.get("stratification_penalty", 0.0),
            size_penalty=kwargs.get("size_penalty", 0.0),
            sum_penalty=kwargs.get("sum_penalty", 0.0),
        )

    def tune(self, n_trials=50, timeout=None, direction="minimize"):
        """
        Runs the Optuna study.
        """
        study = optuna.create_study(direction=direction, pruner=optuna.pruners.MedianPruner(n_warmup_steps=10))

        logger.info(f"Starting optimization with {n_trials} trials...")
        study.optimize(self._objective, n_trials=n_trials, timeout=timeout)

        logger.info("Tuning Complete.")
        logger.info(f"Best Trial: {study.best_trial.value}")
        logger.info(f"Best Params: {study.best_trial.params}")

        return study.best_params

    def _objective(self, trial):
        # --- 1. Define Search Space ---

        # Population Size: Higher is better but slower.
        # We balance this against generations.
        sol_per_pop = trial.suggest_int("sol_per_pop", 50, 300, step=50)

        # Parent Selection: How we pick parents
        parent_selection_type = trial.suggest_categorical(
            "parent_selection_type", ["sss", "rws", "sus", "rank", "tournament"]
        )

        # Crossover: How we mix genes
        crossover_type = trial.suggest_categorical("crossover_type", ["single_point", "two_points", "uniform"])

        # Mutation: Crucial for exploration
        mutation_type = trial.suggest_categorical("mutation_type", ["random", "swap", "scramble", "inversion"])

        # Probability of mutation (expressed as percent of genes)
        # Note: 'swap' mutation doesn't use percent_genes effectively in some PyGAD versions,
        # but valid for others.
        mutation_percent_genes = trial.suggest_float("mutation_percent_genes", 1.0, 30.0)

        # Num Parents Mating: Expressed as percentage of population to keep it scalable
        # usually 10% to 50%
        parents_percent = trial.suggest_float("parents_percent", 0.1, 0.5)
        num_parents_mating = int(parents_percent * sol_per_pop)
        # PyGAD requires at least 2 parents
        num_parents_mating = max(2, num_parents_mating)

        # Elitism: Keep best solutions
        keep_elitism = trial.suggest_int("keep_elitism", 1, 5)

        # --- 2. Define Pruning Callback ---
        def on_generation(ga_instance):
            # PyGAD maximizes fitness (1/cost). We want to minimize cost.
            # Current generation number
            gen = ga_instance.generations_completed

            # Current fitness
            fitness = ga_instance.best_solution()[1]

            # Convert back to cost (Metric we are minimizing)
            # Cost = (1 / Fitness) - epsilon
            current_cost = 1.0 / (fitness + 1e-9)

            # Report to Optuna
            trial.report(current_cost, gen)

            # Check if we should stop
            if trial.should_prune():
                raise optuna.TrialPruned()

        # --- 3. Run Optimizer ---

        # Initialize Optimizer with trial params
        opt = PyGADOptimizer(
            num_generations=100,  # Fixed budget per trial
            sol_per_pop=sol_per_pop,
            num_parents_mating=num_parents_mating,
            parent_selection_type=parent_selection_type,
            crossover_type=crossover_type,
            mutation_type=mutation_type,
            mutation_percent_genes=mutation_percent_genes,
            keep_elitism=keep_elitism,
            on_generation=on_generation,  # Hook in the callback
            suppress_warnings=True,
        )

        try:
            # Run using the pre-calculated strategy and vector length
            solution_vector = opt.run(
                strategy=self.strategy,
                vector_length=self.matrix.shape[1],  # n_pop
                num_variants=len(self.splits),
                initial_population=self.initial_population,
            )

            # Calculate final cost
            # (Re-calculating manually to be safe, though GA object has it)
            final_cost = self.strategy.calculate_cost(solution_vector)
            return final_cost

        except optuna.TrialPruned:
            raise
        except Exception as e:
            # If PyGAD crashes (e.g. invalid param combo), fail the trial gracefully
            logger.warning(f"Trial failed with error: {e}")
            return float("inf")
