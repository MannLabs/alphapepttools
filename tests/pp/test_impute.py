import logging
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from alphapepttools.pp import impute_bpca, impute_gaussian, impute_knn, impute_median
from alphapepttools.pp.impute import (
    _impute_bpca,
    _impute_gaussian,
    _impute_knn,
    _impute_nanmedian,
    _raise_on_nan_values,
    _validate_knn_grouping,
)


@pytest.fixture
def imputation_dummy_data() -> np.ndarray:
    """Test data for imputation methods"""
    # 4 x 5
    # Complete feature, complete feature, imputed feature, all nan
    return np.array(
        [
            [0.0, 0.0, 2.0, np.nan, 0.0],
            [1.0, 1.0, 3.0, 1.0, 10.0],
            [0.0, 2.0, 4.0, np.nan, 20.0],
            [np.nan, 3.0, 5.0, 3.0, np.nan],
        ]
    )


@pytest.fixture
def dummy_data_all_nan() -> np.ndarray:
    """Dummy data with a feature that only contains NaNs"""
    return np.array(
        [
            [0.0, 0.0, 2.0, np.nan, np.nan],
            [1.0, 1.0, 3.0, 1.0, np.nan],
            [0.0, 2.0, 4.0, np.nan, np.nan],
            [np.nan, 3.0, 5.0, 3.0, np.nan],
        ]
    )


@pytest.fixture
def median_imputation_dummy_data(imputation_dummy_data) -> tuple[np.ndarray, np.ndarray]:
    """Test data and reference for median imputation"""

    X_ref = np.array(
        [
            [0.0, 0.0, 2.0, 2.0, 0.0],
            [1.0, 1.0, 3.0, 1.0, 10.0],
            [0.0, 2.0, 4.0, 2.0, 20.0],
            [0.0, 3.0, 5.0, 3.0, 10.0],
        ]
    )

    return imputation_dummy_data, X_ref


@pytest.fixture
def knn_imputation_dummy_data(imputation_dummy_data) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Test data for median imputation"""
    X_ref = np.array(
        [
            [0.0, 0.0, 2.0, 2.25691494, 0.0],
            [1.0, 1.0, 3.0, 1.0, 10.0],
            [0.0, 2.0, 4.0, 2.67075186, 20.0],
            [0.33333333, 3.0, 5.0, 3.0, 16.66666667],
        ]
    )
    kwargs = {"n_neighbors": 2, "weights": "distance"}

    return imputation_dummy_data, X_ref, kwargs


@pytest.fixture
def gaussian_imputation_dummy_data(imputation_dummy_data) -> tuple[np.ndarray, np.ndarray]:
    """Test data and reference for gaussian imputation"""
    RANDOM_STATE = 42
    STD_FACTOR = 0.3
    STD_OFFSET = 1.8

    X = imputation_dummy_data.copy()
    rng = np.random.default_rng(RANDOM_STATE)

    # Iterate over each column and impute NaNs
    for col_idx in range(X.shape[1]):
        col = X[:, col_idx]
        nan_mask = np.isnan(col)

        if nan_mask.any():
            # Get non-NaN values for this column
            non_nan_vals = col[~nan_mask]

            # Calculate gaussian parameters
            mean_val = np.nanmean(non_nan_vals)
            std_val = np.nanstd(non_nan_vals)
            shifted_mean = mean_val - STD_OFFSET * std_val
            shifted_std = std_val * STD_FACTOR

            # Impute each NaN in this column
            nan_indices = np.where(nan_mask)[0]
            for idx in nan_indices:
                X[idx, col_idx] = rng.normal(loc=shifted_mean, scale=shifted_std, size=1)[0]

    return imputation_dummy_data, X


@pytest.fixture
def bpca_imputation_dummy_data(imputation_dummy_data: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Test data for BPCA imputation"""
    X_ref = np.array(
        [
            [0.0, 0.0, 2.0, 0.94077611, 0.0],
            [1.0, 1.0, 3.0, 1.0, 10.0],
            [0.0, 2.0, 4.0, 3.03508935, 20.0],
            [0.33059225, 3.0, 5.0, 3.0, 18.02331366],
        ]
    )
    kwargs = {"n_components": 1}

    return imputation_dummy_data, X_ref, kwargs


def test___raise_on_nan_values(dummy_data_all_nan) -> None:
    with pytest.raises(ValueError, match=r"Features with index \[4\]"):
        _raise_on_nan_values(dummy_data_all_nan, mode="all")


def test_raise_on_nan_values_all_pandas():
    """`mode='all'` on a pandas DataFrame raises on all-NaN columns."""
    df = pd.DataFrame({"good": [1.0, 2.0], "all_nan": [np.nan, np.nan]})
    with pytest.raises(ValueError, match="contain all nan values"):
        _raise_on_nan_values(df, mode="all")


def test_raise_on_nan_values_invalid_mode():
    with pytest.raises(ValueError, match="Mode must be either"):
        _raise_on_nan_values(np.array([1.0, 2.0, np.nan]), mode="invalid")


def test_impute_nanmedian_no_nans(caplog):
    """Complete data hits the short-circuit branch and is returned unchanged."""
    data = np.array([[1.0, 2.0], [3.0, 4.0]])

    with caplog.at_level(logging.INFO):
        result = _impute_nanmedian(data)

    assert "no missing values" in caplog.text
    assert np.array_equal(result, data)


def test_impute_knn_no_nans(caplog):
    """Complete data hits the short-circuit branch in _impute_knn."""
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    with caplog.at_level(logging.INFO):
        result = _impute_knn(data)

    assert "no missing values" in caplog.text
    assert np.array_equal(result, data)


def test_validate_knn_grouping_nan_key():
    groups = {np.nan: np.array([0, 1])}
    with pytest.raises(ValueError, match="contains nans"):
        _validate_knn_grouping(groups, n_neighbors=2)


def test_validate_knn_grouping_group_too_small():
    """Group with fewer members than n_neighbors must raise."""
    groups = {"A": np.array([0]), "B": np.array([1, 2])}
    with pytest.raises(ValueError, match="greater equal number of"):
        _validate_knn_grouping(groups, n_neighbors=2)


def test__impute_nanmedian(median_imputation_dummy_data) -> None:
    """Test median imputation for data with nan values"""
    X, X_ref = median_imputation_dummy_data

    X_imputed = _impute_nanmedian(X)

    assert np.all(np.isclose(X_imputed, X_ref, equal_nan=True))


def test__impute_knn(knn_imputation_dummy_data) -> None:
    """Test knn imputation for data with nan values"""
    X, X_ref, kwargs = knn_imputation_dummy_data

    X_imputed = _impute_knn(X, **kwargs)

    assert np.all(np.isclose(X_imputed, X_ref, equal_nan=True))


def test__impute_gaussian(gaussian_imputation_dummy_data) -> None:
    """Test gaussian imputation for data with nan values"""
    X, X_ref = gaussian_imputation_dummy_data

    X_imputed = _impute_gaussian(X.copy())

    assert np.all(np.isclose(X_imputed, X_ref, equal_nan=True))


def test__impute_bpca(bpca_imputation_dummy_data: tuple[np.ndarray, np.ndarray, dict[str, Any]]) -> None:
    """Test knn imputation for data with nan values"""
    X, X_ref, kwargs = bpca_imputation_dummy_data

    X_imputed = _impute_bpca(X, **kwargs)

    assert np.allclose(X_imputed, X_ref, equal_nan=False)


class TestImputeGaussianAnnData:
    @pytest.fixture
    def gaussian_imputation_dummy_anndata(
        self,
        gaussian_imputation_dummy_data,
    ) -> tuple[ad.AnnData, np.ndarray, np.ndarray]:
        """Test data for gaussian imputation"""
        obs = pd.DataFrame(
            {
                "sample_id": ["A", "B", "C", "D"],
                "sample_group": ["A", "A", "B", "B"],
                "sample_group_with_nan": ["A", "A", np.nan, np.nan],
            }
        )

        X, X_ref = gaussian_imputation_dummy_data

        # Generate grouped reference data
        RANDOM_STATE = 42
        STD_FACTOR = 0.3
        STD_OFFSET = 1.8

        X_ref_grouped = X.copy()
        rng = np.random.default_rng(RANDOM_STATE)

        # Group A: rows 0, 1
        # Group B: rows 2, 3
        groups = {"A": [0, 1], "B": [2, 3]}

        for group_indices in groups.values():
            group_data = X_ref_grouped[group_indices, :]

            for col_idx in range(group_data.shape[1]):
                col = group_data[:, col_idx]
                nan_mask = np.isnan(col)

                # Basically recap what _impute_gaussian does, but only for this group and explicitly written out
                if nan_mask.any():
                    non_nan_vals = col[~nan_mask]
                    mean_val = np.nanmean(non_nan_vals)
                    std_val = np.nanstd(non_nan_vals)
                    shifted_mean = mean_val - STD_OFFSET * std_val
                    shifted_std = std_val * STD_FACTOR

                    nan_indices = np.where(nan_mask)[0]
                    for idx in nan_indices:
                        group_data[idx, col_idx] = rng.normal(loc=shifted_mean, scale=shifted_std, size=1)[0]

            X_ref_grouped[group_indices, :] = group_data

        return ad.AnnData(X, obs=obs, layers={"layer2": X}), X_ref, X_ref_grouped

    @pytest.fixture
    def gaussian_imputation_dummy_anndata_all_nan(self, dummy_data_all_nan: np.ndarray) -> ad.AnnData:
        """AnnData object with a feature that contains only NaNs"""

        obs = pd.DataFrame(
            {
                "sample_id": ["A", "B", "C", "D"],
                "sample_group": ["A", "A", "B", "B"],
                "sample_group_with_nan": ["A", "A", np.nan, np.nan],
            }
        )

        return ad.AnnData(X=dummy_data_all_nan, obs=obs)

    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize("layer", [None, "layer2"])
    @pytest.mark.parametrize("group_column", [None, "sample_group"])
    def test_impute_gaussian(
        self, gaussian_imputation_dummy_anndata, layer: str, group_column: str, *, inplace: bool
    ) -> None:
        """Test gaussian imputation for data with nan values"""
        adata, X_ref, X_ref_grouped = gaussian_imputation_dummy_anndata

        result = impute_gaussian(adata, layer=layer, group_column=group_column, inplace=inplace)

        if not inplace:
            assert isinstance(result, ad.AnnData)
            adata_imputed = result
        else:
            assert result is None
            adata_imputed = adata

        X_imputed = adata_imputed.X if layer is None else adata_imputed.layers[layer]

        if group_column is None:
            assert np.all(np.isclose(X_imputed, X_ref, equal_nan=True))
        elif group_column == "sample_group":
            assert np.all(np.isclose(X_imputed, X_ref_grouped, equal_nan=True))
        else:
            pytest.fail("Unexpected group column passed")

    @pytest.mark.parametrize("group_column", [None, "sample_group"])
    def test_impute_gaussian__feature_all_nan(
        self, gaussian_imputation_dummy_anndata_all_nan, group_column: str
    ) -> None:
        """Test gaussian imputation raises if a feature contains all nan"""
        adata = gaussian_imputation_dummy_anndata_all_nan

        with pytest.raises(ValueError, match=r"Features with index \[4\]"):
            _ = impute_gaussian(adata, group_column=group_column)

    def test_impute_gaussian__raises_if_group_column_contains_nan(self, gaussian_imputation_dummy_anndata) -> None:
        """Test that gaussian imputation raises error if group_column contains nan"""

        adata, _, _ = gaussian_imputation_dummy_anndata

        with pytest.raises(ValueError, match="`group_column`"):
            _ = impute_gaussian(adata, layer=None, group_column="sample_group_with_nan")

    def test_impute_gaussian__missing_group_column(
        self,
        gaussian_imputation_dummy_anndata,
    ) -> None:
        """Test that KeyError is raised if `group_column` does not exist in `adata.obs`"""
        adata, _, _ = gaussian_imputation_dummy_anndata

        with pytest.raises(KeyError):
            impute_gaussian(adata, group_column="non_existent_column")

    def test_impute_gaussian__missing_layer(
        self,
        gaussian_imputation_dummy_anndata,
    ) -> None:
        """Test that KeyError is raised if `layer` does not exist in `adata`"""
        adata, _, _ = gaussian_imputation_dummy_anndata

        with pytest.raises(KeyError):
            impute_gaussian(adata, layer="non_existent_layer")


class TestImputeMedianAnnData:
    @pytest.fixture
    def median_imputation_dummy_anndata(
        self,
        median_imputation_dummy_data,
    ) -> tuple[ad.AnnData, np.ndarray, np.ndarray, np.ndarray]:
        """Test data for median imputation"""
        obs = pd.DataFrame(
            {
                "sample_id": ["A", "B", "C", "D"],
                "sample_group": ["A", "A", "B", "B"],
                "sample_group_with_nan": ["A", "A", np.nan, np.nan],
            }
        )

        X, X_ref = median_imputation_dummy_data
        X_ref_grouped = np.array(
            [
                [0.0, 0.0, 2.0, 1.0, 0.0],
                [1.0, 1.0, 3.0, 1.0, 10.0],
                [0.0, 2.0, 4.0, 3.0, 20.0],
                [0.0, 3.0, 5.0, 3.0, 20.0],
            ]
        )

        return ad.AnnData(X, obs=obs, layers={"layer2": X}), X_ref, X_ref_grouped

    @pytest.fixture
    def median_imputation_dummy_anndata_all_nan(self, dummy_data_all_nan: np.ndarray) -> ad.AnnData:
        """AnnData object with a feature that contains only NaNs"""

        obs = pd.DataFrame(
            {
                "sample_id": ["A", "B", "C", "D"],
                "sample_group": ["A", "A", "B", "B"],
                "sample_group_with_nan": ["A", "A", np.nan, np.nan],
            }
        )

        return ad.AnnData(X=dummy_data_all_nan, obs=obs)

    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize(
        ("layer", "group_column"),
        [(None, None), ("layer2", None), (None, "sample_group"), ("layer2", "sample_group")],
    )
    def test_impute_median(
        self, median_imputation_dummy_anndata, layer: str, group_column: str, *, inplace: bool
    ) -> None:
        """Test median imputation for data with nan values"""
        adata, X_ref, X_ref_grouped = median_imputation_dummy_anndata
        result = impute_median(adata, layer=layer, group_column=group_column, inplace=inplace)

        if not inplace:
            assert isinstance(result, ad.AnnData)
            adata_imputed = result
        else:
            assert result is None
            adata_imputed = adata

        X_imputed = adata_imputed.X if layer is None else adata_imputed.layers[layer]

        if group_column is None:
            assert np.all(np.isclose(X_imputed, X_ref, equal_nan=True))
        elif group_column == "sample_group":
            assert np.all(np.isclose(X_imputed, X_ref_grouped, equal_nan=True))
        else:
            pytest.fail("Unexpected group column passed")

    @pytest.mark.parametrize("group_column", [None, "sample_group"])
    def test_impute_median__feature_all_nan(self, median_imputation_dummy_anndata_all_nan, group_column: str) -> None:
        """Test median imputation raises if a feature contains all nan"""
        adata = median_imputation_dummy_anndata_all_nan

        with pytest.raises(ValueError, match=r"Features with index \[4\]"):
            _ = impute_median(adata, group_column=group_column)

    def test_impute_median__raises_if_group_column_contains_nan(self, median_imputation_dummy_anndata) -> None:
        """Test that median imputation raises warning if group_column contains nan"""

        adata, _, _ = median_imputation_dummy_anndata

        with pytest.raises(ValueError, match="`group_column`"):
            _ = impute_median(adata, layer=None, group_column="sample_group_with_nan")

    def test_impute_median__missing_group_column(
        self,
        median_imputation_dummy_anndata,
    ) -> None:
        """Test that KeyError is raised if `group_column` does not exist in `adata.obs`"""
        adata, _, _ = median_imputation_dummy_anndata

        with pytest.raises(KeyError):
            impute_median(adata, group_column="non_existent_column")

    def test_impute_median__missing_layer(
        self,
        median_imputation_dummy_anndata,
    ) -> None:
        """Test that KeyError is raised if `layer` does not exist in `adata`"""
        adata, _, _ = median_imputation_dummy_anndata

        with pytest.raises(KeyError):
            impute_median(adata, layer="non_existent_layer")


class TestImputeKNNAnnData:
    @pytest.fixture
    def knn_imputation_dummy_anndata(
        self,
        knn_imputation_dummy_data,
    ) -> tuple[ad.AnnData, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
        """Test data for median imputation"""
        obs = pd.DataFrame(
            {
                "sample_id": ["A", "B", "C", "D"],
                "sample_group": ["A", "A", "B", "B"],
                "sample_group_with_nan": ["A", "A", np.nan, np.nan],
            }
        )

        X, X_ref, kwargs = knn_imputation_dummy_data
        X_ref_grouped = np.array(
            [
                [0.0, 0.0, 2.0, 1.0, 0.0],
                [1.0, 1.0, 3.0, 1.0, 10.0],
                [0.0, 2.0, 4.0, 3.0, 20.0],
                [0.0, 3.0, 5.0, 3.0, 20.0],
            ]
        )

        return ad.AnnData(X, obs=obs, layers={"layer2": X}), X_ref, X_ref_grouped, kwargs

    @pytest.fixture
    def knn_imputation_dummy_anndata_all_nan(self, dummy_data_all_nan: np.ndarray) -> ad.AnnData:
        """AnnData object with a feature that contains only NaNs"""

        obs = pd.DataFrame(
            {
                "sample_id": ["A", "B", "C", "D"],
                "sample_group": ["A", "A", "B", "B"],
                "sample_group_with_nan": ["A", "A", np.nan, np.nan],
            }
        )

        return ad.AnnData(X=dummy_data_all_nan, obs=obs)

    @pytest.mark.parametrize("inplace", [False, True])
    @pytest.mark.parametrize("layer", [None, "layer2"])
    @pytest.mark.parametrize("group_column", [None, "sample_group"])
    def test_impute_knn(self, knn_imputation_dummy_anndata, layer: str, group_column: str, *, inplace: bool) -> None:
        """Test median imputation for data with nan values"""
        adata, X_ref, X_ref_grouped, kwargs = knn_imputation_dummy_anndata

        result = impute_knn(adata, layer=layer, group_column=group_column, **kwargs, inplace=inplace)

        if not inplace:
            assert isinstance(result, ad.AnnData)
            adata_imputed = result
        else:
            assert result is None
            adata_imputed = adata

        X_imputed = adata_imputed.X if layer is None else adata_imputed.layers[layer]

        if group_column is None:
            assert np.all(np.isclose(X_imputed, X_ref, equal_nan=True))
        elif group_column == "sample_group":
            assert np.all(np.isclose(X_imputed, X_ref_grouped, equal_nan=True))
        else:
            pytest.fail("Unexpected group column passed")

    @pytest.mark.parametrize("group_column", [None, "sample_group"])
    def test_impute_median__feature_all_nan(self, knn_imputation_dummy_anndata_all_nan, group_column: str) -> None:
        """Test median imputation raises if a feature contains all nan"""
        adata = knn_imputation_dummy_anndata_all_nan

        with pytest.raises(ValueError, match=r"Features with index"):
            _ = impute_median(adata, group_column=group_column)

    def test_impute_median__raises_if_group_column_contains_nan(self, knn_imputation_dummy_anndata_all_nan) -> None:
        """Test that median imputation raises warning if group_column contains nan"""

        adata, _, _, _ = knn_imputation_dummy_anndata_all_nan

        with pytest.raises(ValueError, match="Features with index"):
            _ = impute_knn(adata, layer=None, group_column="sample_group_with_nan", n_neighbors=1, inplace=False)

    def test_impute_median__missing_group_column(
        self,
        knn_imputation_dummy_anndata_all_nan,
    ) -> None:
        """Test that KeyError is raised if `group_column` does not exist in `adata.obs`"""
        adata, _, _, _ = knn_imputation_dummy_anndata_all_nan

        with pytest.raises(KeyError):
            _ = impute_knn(adata, group_column="non_existent_column", n_neighbors=1, inplace=False)

    def test_impute_median__missing_layer(
        self,
        knn_imputation_dummy_anndata_all_nan,
    ) -> None:
        """Test that KeyError is raised if `layer` does not exist in `adata`"""
        adata, _, _, _ = knn_imputation_dummy_anndata_all_nan

        with pytest.raises(KeyError):
            _ = impute_knn(adata, layer="non_existent_layer", inplace=False)


class TestImputeBPCAAnnData:
    @pytest.fixture
    def bpca_imputation_dummy_anndata(
        self,
        bpca_imputation_dummy_data,
    ) -> tuple[ad.AnnData, np.ndarray, np.ndarray, dict[str, Any]]:
        """Test data for BPCA imputation"""
        obs = pd.DataFrame(
            {
                "sample_id": ["A", "B", "C", "D"],
                "sample_group": ["A", "A", "B", "B"],
                "sample_group_with_nan": ["A", "A", np.nan, np.nan],
            }
        )

        X, X_ref, kwargs = bpca_imputation_dummy_data
        # Reference for grouped imputation (computed separately per group with n_components=1)
        X_ref_grouped = np.array(
            [
                [0.0, 0.0, 2.0, 1.0, 0.0],
                [1.0, 1.0, 3.0, 1.0, 10.0],
                [0.0, 2.0, 4.0, 3.0, 20.0],
                [0.0, 3.0, 5.0, 3.0, 20.0],
            ]
        )

        return ad.AnnData(X, obs=obs, layers={"layer2": X.copy()}), X_ref, X_ref_grouped, kwargs

    @pytest.fixture
    def bpca_imputation_dummy_anndata_all_nan(self, dummy_data_all_nan: np.ndarray) -> ad.AnnData:
        """AnnData object with a feature that contains only NaNs"""

        obs = pd.DataFrame(
            {
                "sample_id": ["A", "B", "C", "D"],
                "sample_group": ["A", "A", "B", "B"],
                "sample_group_with_nan": ["A", "A", np.nan, np.nan],
            }
        )

        return ad.AnnData(X=dummy_data_all_nan, obs=obs)

    @pytest.mark.parametrize("inplace", [False, True])
    @pytest.mark.parametrize("layer", [None, "layer2"])
    def test_impute_bpca(self, bpca_imputation_dummy_anndata, layer: str, *, inplace: bool) -> None:
        """Test BPCA imputation for data with nan values"""
        adata, X_ref, _, kwargs = bpca_imputation_dummy_anndata

        result = impute_bpca(adata, layer=layer, **kwargs, inplace=inplace)

        if not inplace:
            assert isinstance(result, ad.AnnData)
            adata_imputed = result
        else:
            assert result is None
            adata_imputed = adata

        X_imputed = adata_imputed.X if layer is None else adata_imputed.layers[layer]

        assert np.allclose(X_imputed, X_ref, equal_nan=False)

    def test_impute_bpca_group_column(self, bpca_imputation_dummy_anndata) -> None:
        """BPCA imputation with `group_column` runs the per-group write-back path."""
        adata, _, _, kwargs = bpca_imputation_dummy_anndata
        X_original = adata.X.copy()
        nan_mask = np.isnan(X_original)

        result = impute_bpca(adata, group_column="sample_group", **kwargs, copy=True)

        # NaNs were imputed
        assert not np.any(np.isnan(result.X))
        # Non-NaN values were preserved
        assert np.allclose(result.X[~nan_mask], X_original[~nan_mask])

    @pytest.mark.parametrize("group_column", [None, "sample_group"])
    def test_impute_bpca__feature_all_nan(self, bpca_imputation_dummy_anndata_all_nan, group_column: str) -> None:
        """Test BPCA imputation raises if a feature contains all nan"""
        adata = bpca_imputation_dummy_anndata_all_nan

        with pytest.raises(ValueError, match=r"Features with index"):
            _ = impute_bpca(adata, n_components=1, group_column=group_column)

    def test_impute_bpca__missing_group_column(
        self,
        bpca_imputation_dummy_anndata,
    ) -> None:
        """Test that KeyError is raised if `group_column` does not exist in `adata.obs`"""
        adata, _, _, kwargs = bpca_imputation_dummy_anndata

        with pytest.raises(KeyError):
            impute_bpca(adata, group_column="non_existent_column", **kwargs)

    def test_impute_bpca__missing_layer(
        self,
        bpca_imputation_dummy_anndata,
    ) -> None:
        """Test that KeyError is raised if `layer` does not exist in `adata`"""
        adata, _, _, kwargs = bpca_imputation_dummy_anndata

        with pytest.raises(KeyError):
            impute_bpca(adata, layer="non_existent_layer", **kwargs)
