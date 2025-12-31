# absplit/result.py
from itertools import combinations
from typing import List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from absplit import log

logger = log.get_logger(__name__)


class SplitResult:
    """
    Encapsulates the results of an optimization run.
    Handles data reconstruction, metric calculation (RMSE/MAPE), and visualization.
    """

    def __init__(
        self,
        original_df: pd.DataFrame,
        solution_vector: np.ndarray,
        preprocessor,
        metrics: Union[List[str], str],
        date_col: Optional[str] = None,
        splitting_col: Optional[str] = None,
        cutoff_date=None,
    ):
        """
        Args:
            original_df (pd.DataFrame): The source data.
            solution_vector (np.ndarray): The 1D array of bin assignments (from Optimizer).
            preprocessor (DataPreprocessor): The pipeline instance (used for mapping IDs).
            metrics (list): List of metric column names.
            date_col (str): Date column name.
            splitting_col (str): ID column name.
            cutoff_date (str/datetime): Optional cutoff for validation metrics.
        """
        self._df_raw = original_df
        self._solution = solution_vector
        self._preprocessor = preprocessor
        self._metrics = metrics
        self._date_col = date_col
        self._splitting_col = splitting_col
        self._cutoff_date = pd.to_datetime(cutoff_date) if cutoff_date else None

        # Lazy caches (computed only when requested)
        self._results_df = None
        self._agg_df = None
        self._rmse = None
        self._mape = None
        self._distributions = None

    @property
    def results(self) -> pd.DataFrame:
        """
        Returns the original DataFrame with a new 'bin' column attached.
        """
        if self._results_df is None:
            # 1. Map vector [0, 1, 0] back to IDs [ID1: 0, ID2: 1]
            mapping_df = self._preprocessor.map_solution(self._solution)

            # 2. Merge back to original full dataset
            self._results_df = self._df_raw.merge(
                mapping_df,
                left_on=self._splitting_col,
                right_index=True,
                how="inner",  # Only keep items that were in the optimization
            )
        return self._results_df

    @property
    def aggregations(self) -> pd.DataFrame:
        """
        Returns metrics aggregated by Date and Bin.
        """
        if self._agg_df is None:
            df = self.results
            group_cols = ["bin"]
            if self._date_col:
                group_cols.append(self._date_col)

            self._agg_df = df.groupby(group_cols)[self._metrics].sum().reset_index()
        return self._agg_df

    @property
    def distributions(self) -> pd.DataFrame:
        """
        Returns the count and percentage of population in each bin.
        """
        if self._distributions is None:
            df_dist = self.results[[self._splitting_col, "bin"]].drop_duplicates()
            counts = df_dist["bin"].value_counts().to_frame("count")
            counts["pct"] = (counts["count"] / counts["count"].sum()).round(4)
            self._distributions = counts.sort_index()
        return self._distributions

    @property
    def rmse(self) -> pd.DataFrame:
        """
        Calculates Root Mean Squared Error between bins for all metrics.
        If cutoff_date was provided, calculation is restricted to the validation period.
        """
        if self._rmse is None:
            self._rmse = self._calculate_pairwise_score(func=lambda x, y: np.sqrt(np.mean((x - y) ** 2)))
        return self._rmse

    @property
    def mape(self) -> pd.DataFrame:
        """
        Calculates Mean Absolute Percentage Error between bins.
        """
        if self._mape is None:
            self._mape = self._calculate_pairwise_score(
                func=lambda x, y: np.mean(np.abs((x - y) / (x + 1e-9)))  # Add epsilon
            )
        return self._mape

    def _calculate_pairwise_score(self, func) -> pd.DataFrame:
        """
        Helper to calculate pairwise scores (A vs B, A vs C) for each metric.
        """
        if not self._date_col:
            logger.warning("Cannot calculate time-series scores (RMSE/MAPE) without a date_col.")
            return pd.DataFrame()

        df_agg = self.aggregations.copy()

        # Filter for validation period if cutoff exists
        if self._cutoff_date:
            df_agg = df_agg[df_agg[self._date_col] > self._cutoff_date]

        # Pivot to wide format: Index=Date, Columns=Bin, Values=Metrics
        # We process one metric at a time to keep it simple
        scores = {}
        bins = df_agg["bin"].unique()
        bin_pairs = list(combinations(bins, 2))

        for metric in self._metrics:
            # Pivot specific metric
            pivot = df_agg.pivot(index=self._date_col, columns="bin", values=metric)

            for bin_a, bin_b in bin_pairs:
                col_name = f"{metric} ({bin_a} vs {bin_b})"
                try:
                    score = func(pivot[bin_a], pivot[bin_b])
                    scores[col_name] = score
                except KeyError:
                    pass

        # Return as a clean DataFrame
        return pd.DataFrame.from_dict(scores, orient="index", columns=["score"])

    def visualise(self):
        """
        Plots the metrics over time (or total bars) for the generated bins.
        """
        df_vis = self.aggregations

        # Setup Plot
        n_metrics = len(self._metrics)
        figsize = (min(20, n_metrics * 6), 5)
        fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
        if n_metrics == 1:
            axes = [axes]

        sns.set_style("darkgrid")

        for i, metric in enumerate(self._metrics):
            ax = axes[i]

            if self._date_col:
                # Time Series Plot
                sns.lineplot(data=df_vis, x=self._date_col, y=metric, hue="bin", ax=ax, palette="Dark2")

                # Draw Cutoff Line
                if self._cutoff_date:
                    ax.axvline(self._cutoff_date, color="red", linestyle="--", alpha=0.7, label="Cutoff")
                ax.set_ylim(0)
                ax.grid()
            else:
                # Bar Plot (Static)
                sns.barplot(data=df_vis, x="bin", y=metric, ax=ax, palette="Dark2")

            ax.set_title(metric.title())
            ax.legend()

        plt.tight_layout()
        plt.show()


class MatchResult(SplitResult):
    """
    Specialized Result for 'Match' operations.
    Filters the results to only show the Match group vs the Target Sample.
    """

    def __init__(self, sample_df, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sample_df = sample_df

    @property
    def results(self) -> pd.DataFrame:
        if self._results_df is None:
            # 1. Get standard results
            full_res = super().results

            # 2. Filter: Keep only Bin '1' (The Matches)
            matches = full_res[full_res["bin"] == "1"].copy()
            matches["bin"] = "Match"

            # 3. Append the Target Sample (labeled 'Target')
            # We assume sample_df already matches the structure
            sample = self._sample_df.copy()
            sample["bin"] = "Target"

            self._results_df = pd.concat([matches, sample], axis=0)

        return self._results_df
