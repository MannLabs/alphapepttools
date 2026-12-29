"""Test summary metrics that operate on observations or features"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from alphapepttools.metrics.sample_and_feature_level import (
    _resolve_axis,
    calculate_qc_metrics,
    fraction_complete,
    number_detected,
    special_values,
    total_intensity,
)


@pytest.fixture
def qc_adata():
    """Example data for QC metrics testing."""
    # Data with NaN, zeros, and valid values
    # Row 0: [1, 2, 3] -> sum=6, detected=3, frac=1.0
    # Row 1: [0, 2, np.nan] -> sum=2, detected=1, frac=1/3
    # Row 2: [1, 0, 0] -> sum=1, detected=1, frac=1/3
    data = np.array(
        [
            [1.0, 2.0, 3.0],
            [0.0, 2.0, np.nan],
            [1.0, 0.0, 0.0],
        ]
    )
    return ad.AnnData(X=data, layers={"raw": data.copy()})


class TestResolveAxis:
    @pytest.mark.parametrize(("axis", "expected"), [("obs", "obs"), (0, "obs"), ("var", "var"), (1, "var")])
    def test_valid(self, axis, expected):
        assert _resolve_axis(axis) == expected

    @pytest.mark.parametrize("bad_axis", ["invalid", 2, -1, "0", None])
    def test_invalid(self, bad_axis):
        with pytest.raises(ValueError, match="axis must be 'obs', 'var', 0, or 1"):
            _resolve_axis(bad_axis)


class TestTotalIntensity:
    def test_total_intensity_expected_values(self, qc_adata):
        """Test total_intensity computes correct values."""
        expected = np.array([6.0, 2.0, 1.0])

        total_intensity(qc_adata)

        assert "total_intensity" in qc_adata.obs.columns
        assert np.allclose(qc_adata.obs["total_intensity"].values, expected)

    def test_total_intensity_custom_col_name(self, qc_adata):
        """Test total_intensity with custom column name."""
        total_intensity(qc_adata, column="custom_total_intensity")

        assert "custom_total_intensity" in qc_adata.obs.columns
        assert "total_intensity" not in qc_adata.obs.columns

    @pytest.mark.parametrize("layer", [None, "raw"])
    def test_total_intensity_layer(self, qc_adata, layer):
        """Test total_intensity works with different layers."""
        total_intensity(qc_adata, layer=layer)

        assert "total_intensity" in qc_adata.obs.columns

    def test_total_intensity_invalid_layer(self, qc_adata):
        """Test total_intensity raises error for invalid layer."""
        with pytest.raises(ValueError, match="not found in adata.layers"):
            total_intensity(qc_adata, layer="nonexistent")

    def test_total_intensity_features_subset(self, qc_adata):
        """Selecting a subset of features should sum only those columns."""
        # qc_adata var_names are the default ['0', '1', '2']
        # Row sums over columns 0 and 1: [1+2, 0+2, 1+0] = [3, 2, 1]
        expected = np.array([3.0, 2.0, 1.0])

        total_intensity(qc_adata, features=["0", "1"])

        assert np.allclose(qc_adata.obs["total_intensity"].values, expected)

    def test_total_intensity_features_all_missing_raises(self, qc_adata):
        """If none of the requested features exist, raise ValueError."""
        with pytest.raises(ValueError, match="None of the specified features were found"):
            total_intensity(qc_adata, features=["nope_a", "nope_b"])

    def test_total_intensity_features_some_missing_warns(self, qc_adata):
        """If some requested features are missing, warn but still proceed with the rest."""
        # Only '0' exists; 'nope' does not. Result is column 0 only: [1, 0, 1]
        expected = np.array([1.0, 0.0, 1.0])

        with pytest.warns(UserWarning, match="not found in adata.var_names"):
            total_intensity(qc_adata, features=["0", "nope"])

        assert np.allclose(qc_adata.obs["total_intensity"].values, expected)

    def test_total_intensity_axis_var_expected_values(self, qc_adata):
        """Test total_intensity with axis='var' computes correct values."""
        expected = np.array([2.0, 4.0, 3.0])

        total_intensity(qc_adata, axis="var")

        assert "total_intensity" in qc_adata.var.columns
        assert np.allclose(qc_adata.var["total_intensity"].values, expected)

    def test_total_intensity_axis_var_custom_col_name(self, qc_adata):
        """Test total_intensity with axis='var' and custom column name."""
        total_intensity(qc_adata, axis="var", column="custom_total")

        assert "custom_total" in qc_adata.var.columns
        assert "total_intensity" not in qc_adata.var.columns

    def test_total_intensity_axis_int_obs(self, qc_adata):
        """`axis=0` is an alias for `axis='obs'` and writes to adata.obs."""
        expected = np.array([6.0, 2.0, 1.0])

        total_intensity(qc_adata, axis=0)

        assert "total_intensity" in qc_adata.obs.columns
        assert np.allclose(qc_adata.obs["total_intensity"].values, expected)

    def test_total_intensity_axis_int_var(self, qc_adata):
        """`axis=1` is an alias for `axis='var'` and writes to adata.var."""
        expected = np.array([2.0, 4.0, 3.0])

        total_intensity(qc_adata, axis=1)

        assert "total_intensity" in qc_adata.var.columns
        assert np.allclose(qc_adata.var["total_intensity"].values, expected)

    @pytest.mark.parametrize("bad_axis", ["invalid", 2, -1, "0"])
    def test_total_intensity_invalid_axis(self, qc_adata, bad_axis):
        """Anything outside {'obs', 'var', 0, 1} raises with the new error message."""
        with pytest.raises(ValueError, match="axis must be 'obs', 'var', 0, or 1"):
            total_intensity(qc_adata, axis=bad_axis)


class TestNumberDetected:
    def test_number_detected_expected_values(self, qc_adata):
        """Test number_detected computes correct values."""
        # detected = not (NaN, zero, negative, inf)
        # Row 0: [1, 2, 3] -> 3 detected
        # Row 1: [0, 2, nan] -> 1 detected
        # Row 2: [1, 0, 0] -> 1 detected
        expected = np.array([3, 1, 1])

        number_detected(qc_adata)

        assert "number_detected" in qc_adata.obs.columns
        assert np.array_equal(qc_adata.obs["number_detected"].values, expected)

    def test_number_detected_custom_col_name(self, qc_adata):
        """Test number_detected with custom column name."""
        number_detected(qc_adata, column="custom_num")

        assert "custom_num" in qc_adata.obs.columns
        assert "number_detected" not in qc_adata.obs.columns

    @pytest.mark.parametrize("layer", [None, "raw"])
    def test_number_detected_layer(self, qc_adata, layer):
        """Test number_detected works with different layers."""
        number_detected(qc_adata, layer=layer)

        assert "number_detected" in qc_adata.obs.columns

    def test_number_detected_invalid_layer(self, qc_adata):
        """Test number_detected raises error for invalid layer."""
        with pytest.raises(ValueError, match="not found in adata.layers"):
            number_detected(qc_adata, layer="nonexistent")

    def test_number_detected_axis_var_expected_values(self, qc_adata):
        """Test number_detected with axis='var' computes correct values."""
        # Col 0: [1, 0, 1] -> 2 detected
        # Col 1: [2, 2, 0] -> 2 detected
        # Col 2: [3, nan, 0] -> 1 detected
        expected = np.array([2, 2, 1])

        number_detected(qc_adata, axis="var")

        assert "number_detected" in qc_adata.var.columns
        assert np.array_equal(qc_adata.var["number_detected"].values, expected)

    def test_number_detected_axis_var_custom_col_name(self, qc_adata):
        """Test number_detected with axis='var' and custom column name."""
        number_detected(qc_adata, axis="var", column="custom_num")

        assert "custom_num" in qc_adata.var.columns
        assert "number_detected" not in qc_adata.var.columns

    def test_number_detected_axis_int_obs(self, qc_adata):
        """`axis=0` is an alias for `axis='obs'` and writes to adata.obs."""
        expected = np.array([3, 1, 1])

        number_detected(qc_adata, axis=0)

        assert "number_detected" in qc_adata.obs.columns
        assert np.array_equal(qc_adata.obs["number_detected"].values, expected)

    def test_number_detected_axis_int_var(self, qc_adata):
        """`axis=1` is an alias for `axis='var'` and writes to adata.var."""
        expected = np.array([2, 2, 1])

        number_detected(qc_adata, axis=1)

        assert "number_detected" in qc_adata.var.columns
        assert np.array_equal(qc_adata.var["number_detected"].values, expected)

    @pytest.mark.parametrize("bad_axis", ["invalid", 2, -1, "0"])
    def test_number_detected_invalid_axis(self, qc_adata, bad_axis):
        """Anything outside {'obs', 'var', 0, 1} raises with the new error message."""
        with pytest.raises(ValueError, match="axis must be 'obs', 'var', 0, or 1"):
            number_detected(qc_adata, axis=bad_axis)


class TestFractionComplete:
    def test_fraction_complete_expected_values(self, qc_adata):
        """Test fraction_complete computes correct values."""
        # Row 0: 3/3 = 1.0
        # Row 1: 1/3 = 0.333...
        # Row 2: 1/3 = 0.333...
        expected = np.array([1.0, 1 / 3, 1 / 3])

        fraction_complete(qc_adata)

        assert "fraction_complete" in qc_adata.obs.columns
        assert np.allclose(qc_adata.obs["fraction_complete"].values, expected)

    def test_fraction_complete_custom_col_name(self, qc_adata):
        """Test fraction_complete with custom column name."""
        fraction_complete(qc_adata, column="custom_frac")

        assert "custom_frac" in qc_adata.obs.columns
        assert "fraction_complete" not in qc_adata.obs.columns

    @pytest.mark.parametrize("layer", [None, "raw"])
    def test_fraction_complete_layer(self, qc_adata, layer):
        """Test fraction_complete works with different layers."""
        fraction_complete(qc_adata, layer=layer)

        assert "fraction_complete" in qc_adata.obs.columns

    def test_fraction_complete_axis_var_expected_values(self, qc_adata):
        """Test fraction_complete with axis='var' computes correct values."""
        # Col 0: [1, 0, 1] -> 2 detected out of 3 obs -> 2/3
        # Col 1: [2, 2, 0] -> 2 detected out of 3 obs -> 2/3
        # Col 2: [3, nan, 0] -> 1 detected out of 3 obs -> 1/3
        expected = np.array([2 / 3, 2 / 3, 1 / 3])

        fraction_complete(qc_adata, axis="var")

        assert "fraction_complete" in qc_adata.var.columns
        assert np.allclose(qc_adata.var["fraction_complete"].values, expected)

    def test_fraction_complete_axis_var_custom_col_name(self, qc_adata):
        """Test fraction_complete with axis='var' and custom column name."""
        fraction_complete(qc_adata, axis="var", column="custom_frac")

        assert "custom_frac" in qc_adata.var.columns
        assert "fraction_complete" not in qc_adata.var.columns

    def test_fraction_complete_axis_int_obs(self, qc_adata):
        """`axis=0` is an alias for `axis='obs'` and writes to adata.obs."""
        expected = np.array([1.0, 1 / 3, 1 / 3])

        fraction_complete(qc_adata, axis=0)

        assert "fraction_complete" in qc_adata.obs.columns
        assert np.allclose(qc_adata.obs["fraction_complete"].values, expected)

    def test_fraction_complete_axis_int_var(self, qc_adata):
        """`axis=1` is an alias for `axis='var'` and writes to adata.var."""
        expected = np.array([2 / 3, 2 / 3, 1 / 3])

        fraction_complete(qc_adata, axis=1)

        assert "fraction_complete" in qc_adata.var.columns
        assert np.allclose(qc_adata.var["fraction_complete"].values, expected)

    @pytest.mark.parametrize("bad_axis", ["invalid", 2, -1, "0"])
    def test_fraction_complete_invalid_axis(self, qc_adata, bad_axis):
        """Anything outside {'obs', 'var', 0, 1} raises with the new error message."""
        with pytest.raises(ValueError, match="axis must be 'obs', 'var', 0, or 1"):
            fraction_complete(qc_adata, axis=bad_axis)

    def test_fraction_complete_invalid_layer(self, qc_adata):
        """Test fraction_complete raises error for invalid layer."""
        with pytest.raises(ValueError, match="not found in adata.layers"):
            fraction_complete(qc_adata, layer="nonexistent")


class TestCalculateQCMetrics:
    def test_calculate_qc_metrics_adds_all_columns(self, qc_adata):
        """Test calculate_qc_metrics adds all expected columns."""
        calculate_qc_metrics(qc_adata)

        # obs columns
        assert "total_sample_intensity" in qc_adata.obs.columns
        assert "num_features_detected" in qc_adata.obs.columns
        assert "fraction_detected_features" in qc_adata.obs.columns
        # var columns
        assert "total_feature_intensity" in qc_adata.var.columns
        assert "num_samples_detected" in qc_adata.var.columns
        assert "fraction_detected_samples" in qc_adata.var.columns

    def test_calculate_qc_metrics_correct_values(self, qc_adata):
        """Test calculate_qc_metrics computes correct values."""
        # obs expected values
        expected_total_obs = np.array([6.0, 2.0, 1.0])
        expected_num_obs = np.array([3, 1, 1])
        expected_frac_obs = np.array([1.0, 1 / 3, 1 / 3])
        # var expected values
        expected_total_var = np.array([2.0, 4.0, 3.0])
        expected_num_var = np.array([2, 2, 1])
        expected_frac_var = np.array([2 / 3, 2 / 3, 1 / 3])

        calculate_qc_metrics(qc_adata)

        # obs assertions
        assert np.allclose(qc_adata.obs["total_sample_intensity"].values, expected_total_obs)
        assert np.array_equal(qc_adata.obs["num_features_detected"].values, expected_num_obs)
        assert np.allclose(qc_adata.obs["fraction_detected_features"].values, expected_frac_obs)
        # var assertions
        assert np.allclose(qc_adata.var["total_feature_intensity"].values, expected_total_var)
        assert np.array_equal(qc_adata.var["num_samples_detected"].values, expected_num_var)
        assert np.allclose(qc_adata.var["fraction_detected_samples"].values, expected_frac_var)

    @pytest.mark.parametrize("layer", [None, "raw"])
    def test_calculate_qc_metrics_layer(self, qc_adata, layer):
        """Test calculate_qc_metrics works with different layers."""
        calculate_qc_metrics(qc_adata, layer=layer)

        # obs columns
        assert "total_sample_intensity" in qc_adata.obs.columns
        assert "num_features_detected" in qc_adata.obs.columns
        assert "fraction_detected_features" in qc_adata.obs.columns
        # var columns
        assert "total_feature_intensity" in qc_adata.var.columns
        assert "num_samples_detected" in qc_adata.var.columns
        assert "fraction_detected_samples" in qc_adata.var.columns


@pytest.fixture
def named_qc_adata(qc_adata):
    """QC data with non-default names to verify the index of returned data frames."""
    qc_adata.obs_names = ["sample_a", "sample_b", "sample_c"]
    qc_adata.var_names = ["protein_x", "protein_y", "protein_z"]
    return qc_adata


@pytest.mark.parametrize(
    ("metric", "default_column", "expected"),
    [
        (total_intensity, "total_intensity", {"obs": [6.0, 2.0, 1.0], "var": [2.0, 4.0, 3.0]}),
        (number_detected, "number_detected", {"obs": [3, 1, 1], "var": [2, 2, 1]}),
        (fraction_complete, "fraction_complete", {"obs": [1.0, 1 / 3, 1 / 3], "var": [2 / 3, 2 / 3, 1 / 3]}),
    ],
    ids=["total_intensity", "number_detected", "fraction_complete"],
)
@pytest.mark.parametrize("axis", ["obs", "var"])
class TestQCMetricReturnContract:
    def test_inplace_false_returns_indexed_dataframe(self, named_qc_adata, metric, default_column, expected, axis):
        expected_index = named_qc_adata.obs_names if axis == "obs" else named_qc_adata.var_names

        result = metric(named_qc_adata, axis=axis, inplace=False)

        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == [default_column]
        pd.testing.assert_index_equal(result.index, expected_index)
        assert np.allclose(result[default_column].to_numpy(), expected[axis])

    def test_inplace_false_leaves_adata_unchanged(self, named_qc_adata, metric, default_column, expected, axis):
        adata_before = named_qc_adata.copy()

        metric(named_qc_adata, axis=axis, inplace=False)

        pd.testing.assert_frame_equal(named_qc_adata.obs, adata_before.obs)
        pd.testing.assert_frame_equal(named_qc_adata.var, adata_before.var)

    def test_inplace_true_matches_inplace_false(self, named_qc_adata, metric, default_column, expected, axis):
        returned = metric(named_qc_adata, axis=axis, column="custom", inplace=False)

        stored_return = metric(named_qc_adata, axis=axis, column="custom", inplace=True)

        annotation = named_qc_adata.obs if axis == "obs" else named_qc_adata.var
        assert stored_return is None
        pd.testing.assert_frame_equal(annotation[["custom"]], returned)

    def test_layer_matches_x(self, named_qc_adata, metric, default_column, expected, axis):
        from_x = metric(named_qc_adata, axis=axis, layer=None, inplace=False)

        from_layer = metric(named_qc_adata, axis=axis, layer="raw", inplace=False)

        pd.testing.assert_frame_equal(from_x, from_layer)

    def test_view_input(self, named_qc_adata, metric, default_column, expected, axis):
        view = named_qc_adata[["sample_a", "sample_b"], ["protein_x", "protein_y"]]
        expected_values = metric(view.copy(), axis=axis, inplace=False)

        result = metric(view, axis=axis, inplace=False)

        assert view.is_view
        assert list(result.index) == list(view.obs_names if axis == "obs" else view.var_names)
        pd.testing.assert_frame_equal(result, expected_values)


class TestSpecialValues:
    @pytest.fixture
    def special_values_adata(self) -> ad.AnnData:
        data = np.array([[np.nan, 0.0, -1.0], [np.inf, -np.inf, 2.5]])
        return ad.AnnData(X=data, layers={"raw": np.array([[1.0, 0.0, 0.0], [2.0, 3.0, 4.0]])})

    @pytest.mark.parametrize(
        ("layer", "expected_counts"),
        [
            pytest.param(None, [1, 1, 2, 1, 1], id="X"),
            pytest.param("raw", [0, 2, 0, 0, 0], id="layer"),
        ],
    )
    def test_counts(self, special_values_adata: ad.AnnData, layer: str | None, expected_counts: list[int]) -> None:
        """Counts per category are returned as a DataFrame; -inf counts as both negative and negative_inf."""
        expected = pd.DataFrame(
            {"count": expected_counts},
            index=pd.Index(["nan", "zero", "negative", "inf", "negative_inf"], name="special_value"),
        )

        result = special_values(special_values_adata, layer=layer, inplace=False)

        pd.testing.assert_frame_equal(result, expected)
        assert "metrics" not in special_values_adata.uns

    def test_inplace(self, special_values_adata: ad.AnnData) -> None:
        """With inplace=True the result is stored in adata.uns and nothing is returned."""
        expected = special_values(special_values_adata, inplace=False)

        result = special_values(special_values_adata, inplace=True)

        assert result is None
        pd.testing.assert_frame_equal(special_values_adata.uns["metrics"]["special_values"], expected)

    def test_missing_layer(self, special_values_adata: ad.AnnData) -> None:
        """A layer that does not exist raises a ValueError."""
        with pytest.raises(ValueError, match=r"not found in adata\.layers"):
            special_values(special_values_adata, layer="missing")
