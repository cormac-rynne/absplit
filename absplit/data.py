# absplit/data.py
import logging
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn import preprocessing

# Try importing scipy for LHS, handle gracefully if missing
try:
    from scipy.stats import qmc

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

logger = logging.getLogger(__name__)

# --- 1. The Dynamic Context (Pythonic State) ---


class State(dict):
    """
    A dictionary that allows attribute access.
    Allows custom steps to attach arbitrary data without breaking the class structure.
    """

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'State' object has no attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"'State' object has no attribute '{key}'")


# --- Abstract Base Classes ---

# --- 2. Abstract Base Class (Callable) ---


class Transformer(ABC):
    """
    Base class for all pipeline steps.
    Using __call__ makes instances behave like functions.
    """

    @abstractmethod
    def __call__(self, ctx: State) -> State:
        """
        Takes the state, modifies it, and returns it.
        """
        pass

    def __repr__(self):
        return f"{self.__class__.__name__}"


# --- 3. Concrete Transformers ---


class ColumnValidator(Transformer):
    def __init__(self, required_cols: List[str]):
        self.required_cols = [c for c in required_cols if c]

    def __call__(self, ctx: State) -> State:
        missing = [c for c in self.required_cols if c not in ctx.df.columns]
        if missing:
            raise ValueError(f"Input DataFrame missing required columns: {missing}")
        return ctx


class DateHandler(Transformer):
    def __init__(self, date_col: Optional[str] = None, cutoff_date: Optional[str] = None):
        self.date_col = date_col
        self.cutoff_date = pd.to_datetime(cutoff_date) if cutoff_date else None

    def __call__(self, ctx: State) -> State:
        if not self.date_col:
            return ctx

        df = ctx.df
        df[self.date_col] = pd.to_datetime(df[self.date_col])

        if self.cutoff_date:
            df = df[df[self.date_col] <= self.cutoff_date]
            if df.empty:
                raise ValueError(f"Cutoff date {self.cutoff_date} resulted in empty DataFrame.")

        ctx.df = df
        return ctx


class MetricScaler(Transformer):
    def __init__(self, metrics: Union[str, List[str]], scaler=None):
        self.metrics = metrics if isinstance(metrics, list) else [metrics]
        self.scaler = scaler

    def __call__(self, ctx: State) -> State:
        # If external scaler provided, use it. Else create new one.
        if self.scaler is None:
            self.scaler = preprocessing.MinMaxScaler()
            ctx.df[self.metrics] = self.scaler.fit_transform(ctx.df[self.metrics])
        else:
            ctx.df[self.metrics] = self.scaler.transform(ctx.df[self.metrics])

        # Save scaler to context for future use
        ctx.scaler = self.scaler
        return ctx


class TimeseriesUnstacker(Transformer):
    def __init__(
        self,
        splitting_col: str,
        date_col: Optional[str],
        metrics: Union[str, List[str]],
        missing_strategy: str = "ffill",
    ):
        self.splitting_col = splitting_col
        self.date_col = date_col
        self.metrics = metrics if isinstance(metrics, list) else [metrics]
        self.missing_strategy = missing_strategy

    def __call__(self, ctx: State) -> State:
        df = ctx.df

        if self.date_col:
            processed_df = df.pivot_table(
                index=self.splitting_col, columns=self.date_col, values=self.metrics, aggfunc="sum"
            )
            processed_df = processed_df.sort_index(axis=1)
        else:
            # Static case
            processed_df = df.set_index(self.splitting_col)[self.metrics]
            if isinstance(processed_df, pd.Series):
                processed_df = processed_df.to_frame()
            # Add dummy time dimension
            processed_df.columns = pd.MultiIndex.from_product([processed_df.columns, [0]])

        processed_df = self._handle_missing(processed_df)

        ctx.processed_df = processed_df
        ctx.index_map = pd.DataFrame(index=processed_df.index)
        return ctx

    def _handle_missing(self, df):
        if df.isna().sum().sum() == 0:
            return df
        if self.missing_strategy == "drop_dates":
            return df.dropna(axis=1)
        if self.missing_strategy == "drop_population":
            return df.dropna(axis=0)
        if self.missing_strategy == "0":
            return df.fillna(0)
        if self.missing_strategy == "median":
            return df.fillna(df.median())
        if self.missing_strategy == "ffill":
            # 1. Forward fill to propagate last known value
            df_filled = df.groupby(level=0, axis=1).ffill()

            # 2. Fill remaining (leading) NaNs with 0
            # (Otherwise PyGAD will crash on the first generation)
            return df_filled.fillna(0)
        raise ValueError(f"Unknown missing strategy: {self.missing_strategy}")


class MatrixReshaper(Transformer):
    def __init__(self, metrics: Union[str, List[str]]):
        self.metrics = metrics if isinstance(metrics, list) else [metrics]

    def __call__(self, ctx: State) -> State:
        df = ctx.get("processed_df")  # Safe get
        if df is None or df.empty:
            raise ValueError("MatrixReshaper requires a non-empty 'processed_df' in context.")

        n_pop = len(df.index)
        n_metrics = len(self.metrics)

        # Validation
        if df.shape[1] % n_metrics != 0:
            raise ValueError(f"Columns ({df.shape[1]}) not divisible by metrics ({n_metrics}).")

        n_time = int(df.shape[1] / n_metrics)

        # Reshape: (Pop, Metrics, Time) -> Transpose -> (Metrics, Pop, Time)
        ctx.matrix = df.values.reshape(n_pop, n_metrics, n_time).transpose(1, 0, 2)
        return ctx


class StrataEncoder(Transformer):
    def __init__(self, stratify_by: List[str], splitting_col: str, n_bins: int = 5):
        self.stratify_by = stratify_by
        self.splitting_col = splitting_col
        self.n_bins = n_bins

    def __call__(self, ctx: State) -> State:
        if not self.stratify_by:
            return ctx

        # Requires processed_df to align indices
        target_index = ctx.processed_df.index

        # Prepare strata data
        strata_df = ctx.df[[self.splitting_col] + self.stratify_by].drop_duplicates(subset=[self.splitting_col])
        strata_df = strata_df.set_index(self.splitting_col).reindex(target_index)

        for col in self.stratify_by:
            series = strata_df[col]
            if pd.api.types.is_numeric_dtype(series) and series.nunique() > self.n_bins + 1:
                try:
                    strata_df[col] = pd.qcut(series, q=self.n_bins, duplicates="drop").astype(str)
                except ValueError:
                    strata_df[col] = pd.cut(series, bins=self.n_bins).astype(str)

            strata_df[col] = strata_df[col].fillna("Unknown")

        encoded = pd.get_dummies(strata_df, columns=self.stratify_by, prefix_sep="|")

        ctx.strata_matrix = encoded.values.astype(int)
        ctx.strata_cols = encoded.columns.tolist()
        return ctx


class PopulationSeeder(Transformer):
    def __init__(self, splits: list, n_samples: int = 20, method: str = "lhs", seed: Optional[int] = None):
        self.splits = splits
        self.n_samples = n_samples
        self.method = method
        self.seed = seed

    def __call__(self, ctx: State) -> State:
        if ctx.get("matrix") is None:
            return ctx

        n_pop = ctx.matrix.shape[1]

        # 1. Try LHS (Preferred)
        if self.method == "lhs" and HAS_SCIPY:
            ctx.initial_population = self._generate_lhs(n_pop)

        # 2. Stratified Fallback (if LHS fails or method is 'stratified')
        # Logic: If method is stratified OR (method is lhs but scipy missing), AND strata exists
        elif (self.method == "stratified" or (self.method == "lhs" and not HAS_SCIPY)) and ctx.get(
            "strata_matrix"
        ) is not None:
            logger.info("Using Stratified Sampling.")
            if self.seed is not None:
                np.random.seed(self.seed)
            ctx.initial_population = self._generate_stratified(ctx.strata_matrix, n_pop)

        # 3. Last Resort: Warn if nothing happened
        else:
            logger.warning("No seeding generated. Missing scipy for LHS, or missing strata for Stratified.")

        return ctx

    def _generate_lhs(self, n_pop):
        sampler = qmc.LatinHypercube(d=n_pop, seed=self.seed)
        sample = sampler.random(n=self.n_samples)
        splits_norm = np.array(self.splits) / np.sum(self.splits)
        cumulative = np.cumsum(splits_norm)[:-1]

        population = np.zeros(sample.shape, dtype=int)
        for i in range(self.n_samples):
            population[i] = np.digitize(sample[i], cumulative)
        return population

    def _generate_stratified(self, strata_matrix, n_pop) -> np.ndarray:
        # Existing stratified logic...
        # (Copied from previous version for brevity/completeness fallback)
        population = np.zeros((self.n_samples, n_pop), dtype=int)
        strata_rows = [tuple(row) for row in strata_matrix]
        from collections import defaultdict

        groups = defaultdict(list)
        for idx, row_tuple in enumerate(strata_rows):
            groups[row_tuple].append(idx)

        splits_arr = np.array(self.splits)
        props = splits_arr / splits_arr.sum()
        n_bins = len(self.splits)

        for i in range(self.n_samples):
            sol_vector = np.zeros(n_pop, dtype=int)
            for _, indices in groups.items():
                indices = np.array(indices)
                np.random.shuffle(indices)
                n_group = len(indices)
                counts = (props * n_group).astype(int)
                diff = n_group - counts.sum()
                if diff > 0:
                    lucky = np.random.choice(n_bins, size=diff, replace=False)
                    for b in lucky:
                        counts[b] += 1

                current = 0
                for bin_idx, count in enumerate(counts):
                    end = current + count
                    sol_vector[indices[current:end]] = bin_idx
                    current = end
            population[i] = sol_vector
        return population


# --- The Coordinator ---


class Pipeline:
    """
    A generic runner that executes a sequence of named steps.
    """

    def __init__(self, steps: List[Tuple[str, Transformer]]):
        self.steps = steps
        # Caching the last run state allows us to support methods like 'map_solution'
        self.state: Optional[State] = None

    def get_step(self, name: str) -> Transformer:
        """Helper to retrieve a step object by name."""
        for n, step in self.steps:
            if n == name:
                return step
        raise KeyError(f"Step '{name}' not found in pipeline.")

    # --- The Bridge Method ---
    def map_solution(self, solution_vector: np.ndarray) -> pd.DataFrame:
        """
        Maps a solution vector back to the original DataFrame indices.
        Requires that the pipeline has been run and a 'index_map' artifact exists.
        """
        if self.state is None or self.state.get("index_map") is None:
            raise ValueError("Pipeline must be run (successfully) before mapping a solution.")

        result = self.state.index_map.copy()

        # Validation
        if len(result) != len(solution_vector):
            raise ValueError(
                f"Solution vector length ({len(solution_vector)}) " f"does not match index map length ({len(result)})."
            )

        result.insert(0, "bin", solution_vector)
        result["bin"] = result["bin"].astype(str)
        return result

    def __call__(self, df: pd.DataFrame) -> State:
        ctx = State(df=df.copy())

        for name, step in self.steps:
            logger.debug(f"Running step: {name}")
            ctx = step(ctx)

        self.state = ctx  # <--- Cache the state
        return ctx


# --- Helper ---
def align_datasets(pop_df, sample_df, date_col):
    if not date_col:
        return pop_df, sample_df
    pop_dates = set(pop_df[date_col].unique())
    samp_dates = set(sample_df[date_col].unique())
    common = pop_dates.intersection(samp_dates)
    if not common:
        raise ValueError("No common dates between population and sample.")
    return (pop_df[pop_df[date_col].isin(common)].copy(), sample_df[sample_df[date_col].isin(common)].copy())


def create_standard_pipeline(
    metrics: Union[str, List[str]],
    splitting_col: str,
    date_col: Optional[str] = None,
    cutoff_date: Optional[str] = None,
    splits: List[float] = [0.5, 0.5],
    scale: bool = True,
    scaler: Any = None,
    stratify_by: Optional[List[str]] = None,
    seeding_size: int = 0,
    seed: Optional[int] = None,
) -> Pipeline:
    """
    Factory function to build the standard absplit pipeline.
    """
    metrics_list = metrics if isinstance(metrics, list) else [metrics]
    stratify_list = stratify_by if stratify_by else []

    steps = [
        ("validator", ColumnValidator(required_cols=metrics_list + [splitting_col] + ([date_col] if date_col else []))),
        ("dates", DateHandler(date_col, cutoff_date)),
    ]

    if scale:
        steps.append(("scaler", MetricScaler(metrics_list, scaler)))

    steps.append(("unstacker", TimeseriesUnstacker(splitting_col, date_col, metrics_list)))

    if stratify_list:
        steps.append(("strata", StrataEncoder(stratify_list, splitting_col)))

    steps.append(("reshape", MatrixReshaper(metrics_list)))

    if seeding_size > 0:
        steps.append(("seeder", PopulationSeeder(splits, n_samples=seeding_size, seed=seed)))

    return Pipeline(steps)
