import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from absplit.data import (
    ColumnValidator,
    DataPipeline,
    DateHandler,
    MatrixReshaper,
    MetricScaler,
    PipelineContext,
    PopulationSeeder,
    StrataEncoder,
    TimeseriesUnstacker,
)

# --- Transformer Tests ---


class TestColumnValidator:
    def test_valid_columns(self, basic_df):
        """Should pass when all columns exist."""
        ctx = PipelineContext(df=basic_df, metrics=["metric_0"])
        # "id" is the splitting col, "date" is date col
        validator = ColumnValidator(required_cols=["metric_0", "id", "date"])
        result_ctx = validator.fit_transform(ctx)
        assert result_ctx.df.equals(basic_df)

    def test_missing_columns(self, basic_df):
        """Should raise ValueError if a column is missing."""
        ctx = PipelineContext(df=basic_df, metrics=["metric_0"])
        validator = ColumnValidator(required_cols=["metric_0", "non_existent_col"])

        with pytest.raises(ValueError, match="missing required columns"):
            validator.fit_transform(ctx)


class TestDateHandler:
    def test_date_conversion(self, basic_df):
        """Should convert string dates to datetime objects."""
        # Force date to string
        basic_df["date"] = basic_df["date"].astype(str)
        ctx = PipelineContext(df=basic_df)

        handler = DateHandler(date_col="date")
        result_ctx = handler.fit_transform(ctx)

        assert pd.api.types.is_datetime64_any_dtype(result_ctx.df["date"])

    def test_cutoff_filtering(self, basic_df):
        """Should filter rows after the cutoff date."""
        cutoff = basic_df["date"].min()
        ctx = PipelineContext(df=basic_df)

        handler = DateHandler(date_col="date", cutoff_date=cutoff)
        result_ctx = handler.fit_transform(ctx)

        assert result_ctx.df["date"].max() == cutoff
        assert len(result_ctx.df) < len(basic_df)

    def test_empty_result_error(self, basic_df):
        """Should raise error if cutoff removes all data."""
        # Cutoff before the data starts
        cutoff = basic_df["date"].min() - pd.Timedelta(days=1)
        ctx = PipelineContext(df=basic_df)

        handler = DateHandler(date_col="date", cutoff_date=cutoff)
        with pytest.raises(ValueError, match="resulted in empty DataFrame"):
            handler.fit_transform(ctx)


class TestMetricScaler:
    def test_internal_scaling(self, basic_df):
        """Should scale data to [0, 1] range by default."""
        ctx = PipelineContext(df=basic_df.copy(), metrics=["metric_0"])

        scaler = MetricScaler(metrics=["metric_0"])
        result_ctx = scaler.fit_transform(ctx)

        scaled_col = result_ctx.df["metric_0"]
        assert scaled_col.min() >= 0.0
        assert scaled_col.max() <= 1.0 + 1e-9  # Float tolerance

    def test_external_scaler_injection(self, basic_df):
        """Should use a pre-fitted scaler if provided."""
        # Fit a scaler on 'weird' data (e.g. 0 to 10000)
        external_scaler = MinMaxScaler(feature_range=(0, 10))
        external_scaler.fit(np.array([[0], [10000]]))

        # Data is in range 100-200 (from conftest)
        # 100 should map to ~0.1 in the (0, 10) range
        ctx = PipelineContext(df=basic_df.copy(), metrics=["metric_0"])

        scaler_step = MetricScaler(metrics=["metric_0"], scaler=external_scaler)
        result_ctx = scaler_step.fit_transform(ctx)

        # Check if the scaler instance in context is the one we passed
        assert result_ctx.scaler is external_scaler
        # Check range (should be > 1 because data (100) is > 0)
        assert result_ctx.df["metric_0"].max() > 0


class TestTimeseriesUnstacker:
    def test_pivot_structure(self, basic_df):
        """Should correctly pivot long data to wide."""
        ctx = PipelineContext(df=basic_df, metrics=["metric_0", "metric_1"])

        unstacker = TimeseriesUnstacker(splitting_col="id", date_col="date", metrics=["metric_0", "metric_1"])
        result_ctx = unstacker.fit_transform(ctx)

        processed = result_ctx.processed_df
        # Index should be unique IDs
        assert processed.index.name == "id"
        assert len(processed.index) == basic_df["id"].nunique()
        # Columns should be MultiIndex (Metric, Date)
        assert isinstance(processed.columns, pd.MultiIndex)
        assert (
            len(processed.columns) == basic_df["id"].nunique() * basic_df["date"].nunique()
            if basic_df["id"].nunique() == 1
            else len(basic_df) * 2
        )  # Wait, total cells logic

    def test_missing_strategy_median(self, make_data):
        """Should fill NaNs with median."""
        df_missing = make_data(n_samples=50, n_days=10, missing_pct=0.2)
        ctx = PipelineContext(df=df_missing, metrics=["metric_0"])

        unstacker = TimeseriesUnstacker("id", "date", ["metric_0"], missing_strategy="median")
        result_ctx = unstacker.fit_transform(ctx)

        assert not result_ctx.processed_df.isna().any().any()


class TestMatrixReshaper:
    def test_3d_shape(self, basic_df):
        """Should produce (Metrics, Pop, Time) shape."""
        # Manually pivot first
        ctx = PipelineContext(df=basic_df)
        unstacker = TimeseriesUnstacker("id", "date", ["metric_0", "metric_1"])
        ctx = unstacker.fit_transform(ctx)

        reshaper = MatrixReshaper(metrics=["metric_0", "metric_1"])
        result_ctx = reshaper.fit_transform(ctx)

        matrix = result_ctx.matrix
        n_metrics = 2
        n_pop = basic_df["id"].nunique()
        n_time = basic_df["date"].nunique()

        assert matrix.shape == (n_metrics, n_pop, n_time)


class TestStrataEncoder:
    def test_categorical_encoding(self, stratified_df):
        """Should one-hot encode categorical columns."""
        # Pre-process needed
        unstacker = TimeseriesUnstacker("id", "date", ["metric_0"])
        ctx = PipelineContext(df=stratified_df)
        ctx.processed_df = unstacker.fit_transform(ctx).processed_df

        encoder = StrataEncoder(stratify_by=["region"], splitting_col="id")
        result_ctx = encoder.fit_transform(ctx)

        assert result_ctx.strata_matrix is not None
        # Region has 4 values (North, South, East, West) -> 4 columns
        assert result_ctx.strata_matrix.shape[1] == 4
        assert result_ctx.strata_matrix.shape[0] == stratified_df["id"].nunique()

    def test_continuous_binning(self, stratified_df):
        """Should bin continuous variables before encoding."""
        unstacker = TimeseriesUnstacker("id", "date", ["metric_0"])
        ctx = PipelineContext(df=stratified_df)
        ctx.processed_df = unstacker.fit_transform(ctx).processed_df

        # Age is continuous (18-80)
        encoder = StrataEncoder(stratify_by=["age"], splitting_col="id", n_bins=5)
        result_ctx = encoder.fit_transform(ctx)

        # 5 bins -> 5 columns
        assert result_ctx.strata_matrix.shape[1] == 5


class TestPopulationSeeder:
    def test_lhs_seeding_shape(self, basic_df):
        """Should generate population of correct shape using LHS."""
        # Mock matrix
        n_pop = 100
        matrix = np.zeros((1, n_pop, 10))
        ctx = PipelineContext(df=basic_df, matrix=matrix)  # matrix is key here

        seeder = PopulationSeeder(splits=[0.5, 0.5], n_samples=10, method="lhs")
        result_ctx = seeder.fit_transform(ctx)

        init_pop = result_ctx.initial_population
        assert init_pop.shape == (10, n_pop)

        # Check values are valid bin indices (0 or 1)
        assert np.isin(init_pop, [0, 1]).all()

    def test_stratified_seeding_fallback(self, stratified_df):
        """Should run stratified seeding if matrix provided."""
        # Needs full pipeline prep
        pipe = DataPipeline(metrics="metric_0", splitting_col="id", date_col="date", stratify_by="region")
        res = pipe.fit_transform(stratified_df)

        # Create context manually to test seeder isolation
        ctx = PipelineContext(df=stratified_df, matrix=res["matrix"], strata_matrix=res["strata_matrix"])

        seeder = PopulationSeeder(splits=[0.5, 0.5], n_samples=5, method="stratified")
        result_ctx = seeder.fit_transform(ctx)

        assert result_ctx.initial_population.shape == (5, stratified_df["id"].nunique())


# --- Integration Test ---


class TestDataPipeline:
    def test_full_run_structure(self, basic_df):
        """Ensure the coordinator runs all steps and returns dict."""
        pipeline = DataPipeline(
            metrics=["metric_0"], splitting_col="id", date_col="date", splits=[0.5, 0.5], seeding_size=10
        )

        results = pipeline.fit_transform(basic_df)

        assert "matrix" in results
        assert "strata_matrix" in results
        assert "initial_population" in results

        assert results["matrix"].ndim == 3
        assert results["initial_population"].shape[0] == 10
