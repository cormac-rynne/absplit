# absplit/data.py
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np
import pandas as pd
from sklearn import preprocessing

from absplit import log

# Try importing scipy for LHS, handle gracefully if missing
try:
    from scipy.stats import qmc

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

logger = log.get_logger(__name__)

# --- Data Structures ---


@dataclass
class PipelineContext:
    """
    Type-safe container for data moving through the pipeline.
    Replaces the unstructured 'context' dictionary.
    """

    df: pd.DataFrame
    # configuration
    metrics: List[str] = field(default_factory=list)
    date_col: Optional[str] = None
    splitting_col: Optional[str] = None

    # artifacts
    scaler: Optional[Any] = None
    processed_df: Optional[pd.DataFrame] = None
    matrix: Optional[np.ndarray] = None
    strata_matrix: Optional[np.ndarray] = None
    strata_cols: List[str] = field(default_factory=list)
    index_map: Optional[pd.DataFrame] = None
    initial_population: Optional[np.ndarray] = None


# --- Abstract Base Classes ---


class BaseTransformer(ABC):
    """
    Interface for data transformation steps.
    """

    @abstractmethod
    def fit_transform(self, ctx: PipelineContext) -> PipelineContext:
        """
        Takes a context object, modifies it, and returns it.
        """
        pass


# --- Concrete Transformers ---


class ColumnValidator(BaseTransformer):
    """Ensures all required columns exist in the DataFrame."""

    def __init__(self, required_cols):
        self.required_cols = [c for c in required_cols if c]  # filter Nones

    def fit_transform(self, ctx: PipelineContext) -> PipelineContext:
        missing = [c for c in self.required_cols if c not in ctx.df.columns]
        if missing:
            raise ValueError(f"Input DataFrame missing required columns: {missing}")
        return ctx


class DateHandler(BaseTransformer):
    """Converts date column to datetime and filters by cutoff."""

    def __init__(self, date_col, cutoff_date=None):
        self.date_col = date_col
        self.cutoff_date = pd.to_datetime(cutoff_date) if cutoff_date else None

    def fit_transform(self, ctx: PipelineContext) -> PipelineContext:
        if not self.date_col:
            return ctx

        df = ctx.df
        df[self.date_col] = pd.to_datetime(df[self.date_col])

        if self.cutoff_date:
            logger.debug(f"Filtering data <= {self.cutoff_date}")
            df = df[df[self.date_col] <= self.cutoff_date]
            if df.empty:
                raise ValueError(f"Cutoff date {self.cutoff_date} resulted in empty DataFrame.")

        ctx.df = df
        return ctx


class MetricScaler(BaseTransformer):
    """
    Scales metric columns using MinMax scaling.
    Accepts an external scaler to allow aligning Sample data to Population data.
    """

    def __init__(self, metrics, scaler=None, scale_flag=True):
        self.metrics = metrics
        self.scaler = scaler
        self.scale_flag = scale_flag

    def fit_transform(self, ctx: PipelineContext) -> PipelineContext:
        if not self.scale_flag:
            return ctx

        # Ensure columns selection is always a list so pandas returns a DataFrame (2D) not a Series (1D)
        cols = self.metrics if isinstance(self.metrics, list) else [self.metrics]

        # If no scaler provided, create one. Otherwise use the injected one.
        if self.scaler is None:
            self.scaler = preprocessing.MinMaxScaler()
            # Fit and transform using a 2D matrix-like object
            ctx.df[cols] = self.scaler.fit_transform(ctx.df[cols])
        else:
            # Transform only (using pre-fitted statistics)
            ctx.df[cols] = self.scaler.transform(ctx.df[cols])

        ctx.scaler = self.scaler
        return ctx


class TimeseriesUnstacker(BaseTransformer):
    """
    Pivots the DataFrame into the format required for 3D matrix conversion.
    """

    def __init__(self, splitting_col, date_col, metrics, missing_strategy="median"):
        self.splitting_col = splitting_col
        self.date_col = date_col
        self.metrics = metrics
        self.missing_strategy = missing_strategy

    def fit_transform(self, ctx: PipelineContext) -> PipelineContext:
        df = ctx.df

        # Ensure metrics is always a list so pandas returns a DataFrame when indexing
        metrics = self.metrics if isinstance(self.metrics, list) else [self.metrics]

        if self.date_col:
            # Pivot: Index=ID, Cols=Date, Values=Metrics
            processed_df = df.pivot_table(
                index=self.splitting_col, columns=self.date_col, values=metrics, aggfunc="sum"
            )
            processed_df = processed_df.sort_index(axis=1)
        else:
            # Static Case
            processed_df = df.set_index(self.splitting_col)[metrics]
            # Coerce Series -> DataFrame to keep a consistent DataFrame type
            if isinstance(processed_df, pd.Series):
                processed_df = processed_df.to_frame()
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
        elif self.missing_strategy == "drop_population":
            return df.dropna(axis=0)
        elif self.missing_strategy == "0":
            return df.fillna(0)
        elif self.missing_strategy == "median":
            return df.fillna(df.median())
        else:
            raise ValueError(f"Unknown missing strategy: {self.missing_strategy}")


class MatrixReshaper(BaseTransformer):
    """Converts the unstacked DataFrame into the final 3D Numpy Array."""

    def __init__(self, metrics):
        self.metrics = metrics

    def fit_transform(self, ctx: PipelineContext) -> PipelineContext:
        df = ctx.processed_df

        # Defensive checks to provide clear errors instead of AttributeErrors
        if df is None:
            raise ValueError(
                "MatrixReshaper requires 'processed_df' to be set; ensure TimeseriesUnstacker ran before this step."
            )
        if df.empty:
            raise ValueError("processed_df is empty; cannot reshape to matrix.")

        n_pop = len(df.index)

        # Ensure metrics is always a list for consistent behavior
        n_metrics = len(self.metrics) if isinstance(self.metrics, list) else 1

        # Validate that columns are compatible with metrics
        total_cols = df.shape[1]
        if total_cols % n_metrics != 0:
            raise ValueError(f"Number of columns ({total_cols}) is not divisible by number of metrics ({n_metrics}).")

        n_time = int(total_cols / n_metrics)

        values = df.values
        # Reshape to (Population, Metrics, Time) then Transpose to (Metrics, Population, Time)
        matrix = values.reshape(n_pop, n_metrics, n_time).transpose(1, 0, 2)

        ctx.matrix = matrix
        logger.debug(f"Matrix shape generated: {matrix.shape}")
        return ctx


class StrataEncoder(BaseTransformer):
    """Encodes stratification variables."""

    def __init__(self, stratify_by, splitting_col, n_bins=5):
        self.stratify_by = stratify_by
        self.splitting_col = splitting_col
        self.n_bins = n_bins

    def fit_transform(self, ctx: PipelineContext) -> PipelineContext:
        if not self.stratify_by:
            return ctx

        if ctx.processed_df is None:
            raise ValueError("StrataEncoder must run after TimeseriesUnstacker")

        target_index = ctx.processed_df.index
        df_raw = ctx.df

        # Extract features per ID
        strata_df = df_raw[[self.splitting_col] + self.stratify_by].drop_duplicates(subset=[self.splitting_col])
        strata_df = strata_df.set_index(self.splitting_col)
        aligned_strata = strata_df.reindex(target_index)

        # Binning and Encoding
        for col in self.stratify_by:
            series = aligned_strata[col]
            if pd.api.types.is_numeric_dtype(series):
                if series.nunique() > self.n_bins + 1:
                    try:
                        binned = pd.qcut(series, q=self.n_bins, duplicates="drop").astype(str)
                        aligned_strata[col] = binned
                    except ValueError:
                        aligned_strata[col] = pd.cut(series, bins=self.n_bins).astype(str)

            aligned_strata[col] = aligned_strata[col].fillna("Unknown")

        encoded_df = pd.get_dummies(aligned_strata, columns=self.stratify_by, prefix_sep="|")

        ctx.strata_matrix = encoded_df.values.astype(int)
        ctx.strata_cols = encoded_df.columns.tolist()
        return ctx


class PopulationSeeder(BaseTransformer):
    """
    Generates initial population for GA.
    Supports:
    1. Stratified Random Sampling
    2. Latin Hypercube Sampling (LHS) for better search space coverage.
    """

    def __init__(self, splits: list, n_samples: int = 20, method: str = "lhs", seed: Optional[int] = None):
        self.splits = splits
        self.n_samples = n_samples
        self.method = method
        self.seed = seed  # <--- Store it

    def fit_transform(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.matrix is None:
            return ctx

        n_pop = ctx.matrix.shape[1]

        # If no strata, we can still use LHS based on random noise
        # But for now, we follow the pattern that seeding requires some structure
        if ctx.strata_matrix is None and self.method == "stratified":
            logger.warning("No strata matrix. Skipping stratified seeding.")
            return ctx

        logger.info(f"Generating {self.n_samples} seeds using method: {self.method}")

        if self.method == "lhs" and HAS_SCIPY:
            ctx.initial_population = self._generate_lhs(n_pop)
        else:
            if self.method == "lhs" and not HAS_SCIPY:
                logger.warning("Scipy not found. Falling back to Stratified Sampling.")

            if self.seed is not None:
                np.random.seed(self.seed)

            # Fallback to Stratified if strata exists, else Random (handled by GA defaults usually)
            if ctx.strata_matrix is not None:
                ctx.initial_population = self._generate_stratified(ctx.strata_matrix, n_pop)
            else:
                logger.warning("Cannot seed population without strata or scipy. Defaulting to random.")

        return ctx

    def _generate_lhs(self, n_pop: int) -> np.ndarray:
        # 1. Initialize Sampler
        sampler = qmc.LatinHypercube(d=n_pop, seed=self.seed)
        sample = sampler.random(n=self.n_samples)

        # 2. Normalize and create cumulative thresholds
        splits_norm = np.array(self.splits) / np.sum(self.splits)
        # We drop the last boundary (1.0) to prevent np.digitize from creating an extra bin
        cumulative_splits = np.cumsum(splits_norm)[:-1]

        population = np.zeros(sample.shape, dtype=int)

        for i in range(self.n_samples):
            # By dropping the last 1.0, digitize returns:
            # 0 if x < cumulative_splits[0]
            # 1 if x >= cumulative_splits[0] and x < cumulative_splits[1]...
            population[i] = np.digitize(sample[i], cumulative_splits, right=False)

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


class DataPipeline:
    def __init__(
        self,
        metrics,
        splitting_col,
        splits=[0.5, 0.5],
        seeding_size=0,
        date_col=None,
        scale=True,
        stratify_by=None,
        scaler=None,
        cutoff_date=None,
        missing_dates="median",
        seeding_method="lhs",  # New Param
        seed: Optional[int] = None,
    ):
        self.context = PipelineContext(
            df=pd.DataFrame(),  # Placeholer
            metrics=metrics if isinstance(metrics, list) else [metrics],
            splitting_col=splitting_col,
            date_col=date_col,
            scaler=scaler,  # Inject external scaler here
        )

        self.stratify_by = stratify_by if isinstance(stratify_by, list) else ([stratify_by] if stratify_by else [])

        self.steps = [
            ColumnValidator(required_cols=self.context.metrics + [splitting_col] + ([date_col] if date_col else [])),
            DateHandler(date_col, cutoff_date),
            MetricScaler(self.context.metrics, scaler, scale_flag=scale),
            TimeseriesUnstacker(splitting_col, date_col, self.context.metrics, missing_dates),
            StrataEncoder(self.stratify_by, splitting_col),
            MatrixReshaper(self.context.metrics),
        ]

        if seeding_size > 0:
            self.steps.append(PopulationSeeder(splits, n_samples=seeding_size, method=seeding_method, seed=seed))

    def fit_transform(self, df: pd.DataFrame) -> dict:
        # Load fresh dataframe into context
        self.context.df = df.copy()

        # Run steps
        for step in self.steps:
            self.context = step.fit_transform(self.context)

        # Export results as dict for compatibility with legacy code
        return {
            "matrix": self.context.matrix,
            "strata_matrix": self.context.strata_matrix,
            "initial_population": self.context.initial_population,
        }

    def map_solution(self, solution_vector):
        if self.context.index_map is None:
            raise ValueError("Pipeline has not been fit yet.")
        result = self.context.index_map.copy()
        result.insert(0, "bin", solution_vector)
        result["bin"] = result["bin"].astype(str)
        return result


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
