# absplit/absplit.py
from typing import Any, List, Optional, Type, Union

import numpy as np
import pandas as pd

from absplit import log
from absplit.data import Pipeline, align_datasets, create_standard_pipeline
from absplit.optimiser import BaseOptimizer, PyGADOptimizer
from absplit.result import MatchResult, SplitResult
from absplit.strategies import ABSplitCost, MatchCost

logger = log.get_logger(__name__)


class SplitBase:
    """
    Base facade class for orchestrating the split process.
    Handles shared dependency injection logic.
    """

    def __init__(
        self,
        df: Optional[pd.DataFrame],
        metrics: list,
        splitting: str,
        date_col: Optional[str] = None,
        optimizer: Optional[BaseOptimizer] = None,
        cost_strategy_cls: Optional[Type[Any]] = None,
        pipeline: Optional[Pipeline] = None,
        metric_weights: Optional[dict] = None,
        ga_params: Optional[dict] = None,
        seed: Optional[int] = None,
        **kwargs,
    ):

        self.df = df
        self.metrics: Union[str, List[str]] = metrics if isinstance(metrics, list) else [metrics]
        self.splitting = splitting
        self.date_col = date_col
        self.metric_weights = metric_weights or {}
        self.pipeline_kwargs = kwargs
        self.seed = seed

        # --- Dependency Injection: Optimizer ---
        # We accept an INSTANCE because it's fully configured
        if optimizer:
            if not isinstance(optimizer, BaseOptimizer):
                raise TypeError("Optimizer must inherit from BaseOptimizer")
            self._optimizer = optimizer
        else:
            # FIX: Inject seed into ga_params so PyGAD is deterministic
            ga_params = ga_params or {}
            if self.seed is not None and "random_seed" not in ga_params:
                ga_params["random_seed"] = self.seed
            # Default to PyGAD
            self._optimizer = PyGADOptimizer(**ga_params)

        # --- Dependency Injection: Pipeline ---
        # We accept an INSTANCE because it's fully configured
        self._injected_pipeline = pipeline

        # --- Dependency Injection: Cost Strategy ---
        # We accept a CLASS (Type) because we can't instantiate it
        # until we have the data matrix (which happens in .run())
        self._cost_strategy_cls = cost_strategy_cls

        # State
        self._pipeline = None

    def _get_weights_array(self) -> np.ndarray:
        """Converts dictionary weights {metric: 1.5} to aligned numpy array."""
        weights = np.ones(len(self.metrics))
        for name, value in self.metric_weights.items():
            if name in self.metrics:
                idx = self.metrics.index(name)
                weights[idx] = value
            else:
                logger.warning(f"Weight provided for unknown metric '{name}'")
        return weights


class ABSplit(SplitBase):
    def __init__(
        self,
        splits: list = [0.5, 0.5],
        stratify_by: Optional[List[str]] = None,  # <--- NEW
        n_seeds: int = 0,
        stratification_penalty: float = 0.0,  # <--- NEW
        size_penalty=0.0,
        sum_penalty=0.0,
        pipeline: Optional[Pipeline] = None,
        **kwargs,
    ):
        super().__init__(pipeline=pipeline, **kwargs)
        self.splits = splits
        self.stratify_by = stratify_by
        self.stratification_penalty = stratification_penalty
        self.size_penalty = size_penalty
        self.sum_penalty = sum_penalty
        self.n_seeds = n_seeds

    def run(self) -> SplitResult:
        logger.info("Starting ABSplit optimization...")

        if self.df is None:
            raise ValueError("Input DataFrame `df` cannot be None for ABSplit.")

        # 1. Pipeline Setup
        if self._pipeline:
            pass
        elif self._injected_pipeline:
            self._pipeline = self._injected_pipeline
        else:
            # CHANGE: Use factory instead of class constructor
            self._pipeline = create_standard_pipeline(
                metrics=self.metrics,
                splitting_col=self.splitting,
                date_col=self.date_col,
                splits=self.splits,
                seeding_size=self.n_seeds,
                stratify_by=self.stratify_by,
                seed=self.seed,
                **self.pipeline_kwargs,
            )

        # Transform data
        data_bundle = self._pipeline(self.df)
        matrix = data_bundle["matrix"]
        strata_matrix = data_bundle.get("strata_matrix")
        initial_pop = data_bundle.get("initial_population")

        weights = self._get_weights_array()

        # 2. Cost Strategy Setup
        StrategyClass = self._cost_strategy_cls or ABSplitCost

        strategy = StrategyClass(
            data_matrix=matrix,
            metric_weights=weights,
            splits=self.splits,
            strata_matrix=strata_matrix,  # <--- Pass to strategy
            stratification_penalty=self.stratification_penalty,  # <--- Pass penalty
            size_penalty=self.size_penalty,
            sum_penalty=self.sum_penalty,
        )

        # 3. Execution
        solution = self._optimizer.run(
            strategy=strategy,
            vector_length=matrix.shape[1],
            num_variants=len(self.splits),
            initial_population=initial_pop,
        )

        # 4. Result (No changes needed here usually, unless you want to visualize strata)
        return SplitResult(
            original_df=self.df,
            solution_vector=solution,
            preprocessor=self._pipeline,
            metrics=self.metrics,
            date_col=self.date_col,
            splitting_col=self.splitting,
            cutoff_date=self.pipeline_kwargs.get("cutoff_date"),
        )

    def __call__(self) -> SplitResult:
        return self.run()


class Match(SplitBase):
    """
    Finds a group in the population that matches a target sample.
    """

    def __init__(self, population: pd.DataFrame, sample: pd.DataFrame, **kwargs):
        super().__init__(df=None, **kwargs)
        self.df_pop = population
        self.df_sample = sample

        if self._injected_pipeline:
            logger.warning(
                "Pipeline injection is not currently supported for 'Match' operations due to complex scaler sharing"
                " requirements. Ignoring injected pipeline."
            )

    def run(self) -> MatchResult:
        logger.info("Starting Match optimization...")

        # 1. Align Dates
        pop_df, samp_df = align_datasets(self.df_pop, self.df_sample, self.date_col)

        # CHANGE 1: Use Factory
        self._pipeline = create_standard_pipeline(
            metrics=self.metrics, splitting_col=self.splitting, date_col=self.date_col, **self.pipeline_kwargs
        )
        pop_dict = self._pipeline(pop_df)
        pop_matrix = pop_dict["matrix"]

        # CHANGE 2: Extract Scaler cleanly using the name
        # We know the standard pipeline names the step 'scaler'
        try:
            scaler_step = self._pipeline.get_step("scaler")
            scaler = getattr(scaler_step, "scaler", None)
        except KeyError:
            scaler = None  # Scaler might not exist if scale=False

        # CHANGE 3: Pass scaler to sample pipeline factory
        sample_pipeline = create_standard_pipeline(
            metrics=self.metrics,
            splitting_col=self.splitting,
            date_col=self.date_col,
            scaler=scaler,  # <--- Injected here
            **self.pipeline_kwargs,
        )
        samp_dict = sample_pipeline(samp_df)
        samp_matrix = samp_dict["matrix"]

        # 3. Cost Strategy Setup
        StrategyClass = self._cost_strategy_cls or MatchCost

        strategy = StrategyClass(
            population_matrix=pop_matrix, sample_matrix=samp_matrix, metric_weights=self._get_weights_array()
        )

        # 4. Execution
        solution = self._optimizer.run(strategy=strategy, vector_length=pop_matrix.shape[1], num_variants=2)

        # 5. Result
        return MatchResult(
            original_df=self.df_pop,
            sample_df=self.df_sample,
            solution_vector=solution,
            preprocessor=self._pipeline,
            metrics=self.metrics,
            date_col=self.date_col,
            splitting_col=self.splitting,
            cutoff_date=self.pipeline_kwargs.get("cutoff_date"),
        )
