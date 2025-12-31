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
        self._df_raw = original_df
        self._solution = solution_vector
        self._preprocessor = preprocessor
        self._metrics = metrics if isinstance(metrics, list) else [metrics]
        self._date_col = date_col
        self._splitting_col = splitting_col
        self._cutoff_date = pd.to_datetime(cutoff_date) if cutoff_date else None

        # Lazy caches
        self._results_df = None
        self._agg_df = None
        self._distributions = None
        # Cache metric dataframes
        self._scores_cache = {}

    @property
    def results(self) -> pd.DataFrame:
        """Returns the original DataFrame with a new 'bin' column attached."""
        if self._results_df is None:
            # 1. Map vector [0, 1, 0] back to IDs [ID1: 0, ID2: 1]
            mapping_df = self._preprocessor.map_solution(self._solution)

            # 2. Merge back to original full dataset
            self._results_df = self._df_raw.merge(
                mapping_df,
                left_on=self._splitting_col,
                right_index=True,
                how="inner",
            )
        return self._results_df

    @property
    def aggregations(self) -> pd.DataFrame:
        """Returns metrics aggregated by Date and Bin."""
        if self._agg_df is None:
            df = self.results
            group_cols = ["bin"]
            if self._date_col:
                group_cols.append(self._date_col)

            self._agg_df = df.groupby(group_cols)[self._metrics].sum().reset_index()
        return self._agg_df

    @property
    def distributions(self) -> pd.DataFrame:
        """Returns the count and percentage of population in each bin."""
        if self._distributions is None:
            df_dist = self.results[[self._splitting_col, "bin"]].drop_duplicates()
            counts = df_dist["bin"].value_counts().to_frame("count")
            counts["pct"] = (counts["count"] / counts["count"].sum()).round(4)
            self._distributions = counts.sort_index()
        return self._distributions

    # --- Score Properties ---

    @property
    def rmse(self) -> pd.DataFrame:
        """RMSE for the Test period (if cutoff exists) or All (if not)."""
        period = "test" if self._cutoff_date else "all"
        return self._get_score("rmse", period)

    @property
    def rmse_train(self) -> pd.DataFrame:
        """RMSE for the Training period (<= cutoff)."""
        return self._get_score("rmse", "train")

    @property
    def rmse_test(self) -> pd.DataFrame:
        """RMSE for the Validation period (> cutoff)."""
        return self._get_score("rmse", "test")

    @property
    def mape(self) -> pd.DataFrame:
        """MAPE for the Test period (if cutoff exists) or All (if not)."""
        period = "test" if self._cutoff_date else "all"
        return self._get_score("mape", period)

    @property
    def mape_train(self) -> pd.DataFrame:
        """MAPE for the Training period (<= cutoff)."""
        return self._get_score("mape", "train")

    @property
    def mape_test(self) -> pd.DataFrame:
        """MAPE for the Validation period (> cutoff)."""
        return self._get_score("mape", "test")

    @property
    def summary(self) -> pd.DataFrame:
        """
        Comparison table of Train vs Test RMSE to check for overfitting/drift.
        Returns empty DF if no cutoff_date was provided.
        """
        if not self._cutoff_date:
            return pd.DataFrame()

        train = self.rmse_train.rename(columns={"score": "Train RMSE"})
        test = self.rmse_test.rename(columns={"score": "Test RMSE"})

        # Join and calculate drift
        summary = train.join(test, how="outer")
        summary["Diff"] = summary["Test RMSE"] - summary["Train RMSE"]
        summary["Degradation %"] = (summary["Diff"] / summary["Train RMSE"] * 100).round(2)
        return summary

    # --- Calculation Logic ---

    def _get_score(self, metric_type: str, period: str) -> pd.DataFrame:
        """Helper to manage caching of score calculations."""
        key = f"{metric_type}_{period}"
        if key not in self._scores_cache:
            if metric_type == "rmse":

                def rmse(x, y):
                    return np.sqrt(np.mean((x - y) ** 2))

                func = rmse
            elif metric_type == "mape":

                def mape(x, y):
                    return np.mean(np.abs((x - y) / (x + 1e-9)))

                func = mape
            else:
                raise ValueError(f"Unknown metric type: {metric_type}")

            self._scores_cache[key] = self._calculate_pairwise_score(func, period)
        return self._scores_cache[key]

    def _calculate_pairwise_score(self, func, period="all") -> pd.DataFrame:
        """
        Calculates pairwise scores (A vs B) for each metric.
        Period options: 'all', 'train' (<= cutoff), 'test' (> cutoff).
        """
        if not self._date_col:
            logger.warning("Cannot calculate time-series scores without a date_col.")
            return pd.DataFrame()

        df_agg = self.aggregations.copy()

        # Filter based on period
        if self._cutoff_date:
            if period == "train":
                df_agg = df_agg[df_agg[self._date_col] <= self._cutoff_date]
            elif period == "test":
                df_agg = df_agg[df_agg[self._date_col] > self._cutoff_date]

        if df_agg.empty:
            logger.warning(f"No data found for period '{period}' (Check your cutoff dates).")
            return pd.DataFrame()

        scores = {}
        bins = df_agg["bin"].unique()
        bin_pairs = list(combinations(bins, 2))

        for metric in self._metrics:
            pivot = df_agg.pivot(index=self._date_col, columns="bin", values=metric)

            for bin_a, bin_b in bin_pairs:
                col_name = f"{metric} ({bin_a} vs {bin_b})"
                try:
                    score = func(pivot[bin_a], pivot[bin_b])
                    scores[col_name] = score
                except KeyError:
                    pass

        return pd.DataFrame.from_dict(scores, orient="index", columns=["score"])

    def visualise(self):
        """
        Plots the metrics over time.
        Highlights the 'Training' vs 'Validation' (Post-Cutoff) periods.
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

                # Cutoff Visualization
                if self._cutoff_date:
                    # 1. Vertical Line
                    ax.axvline(self._cutoff_date, color="red", linestyle="--", alpha=0.8, label="Cutoff")

                    # 2. Shaded Region (Validation/Future)
                    # Handle case where plot might not extend past cutoff
                    max_date = df_vis[self._date_col].max()
                    if max_date > self._cutoff_date:
                        ax.axvspan(self._cutoff_date, max_date, color="gray", alpha=0.15, label="Validation (Test)")

                ax.set_ylim(0)
            else:
                # Bar Plot (Static)
                sns.barplot(data=df_vis, x="bin", y=metric, ax=ax, palette="Dark2")

            ax.set_title(metric.title())
            if i == 0:  # Only legend on first plot to save space
                ax.legend()
            else:
                ax.legend().remove()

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
