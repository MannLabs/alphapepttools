import warnings
from importlib.metadata import version

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from packaging.version import Version
from scipy import sparse

from alphapepttools.pp.transform import _detect_special_values, detect_special_values, drop_special_values, nanlog

# Suppress warnings about conversion to numpy arrays: inputs are ints and get
# converted to floats by AnnData upon storing the dataframe.
pytestmark = pytest.mark.filterwarnings("ignore:.*converted to numpy array.*")


# Test log transformation
@pytest.fixture
def log_dummy_data():
    def create_data():
        # Create a DataFrame with some dummy data
        data = pd.DataFrame(
            {
                "A": [1, 2, 3, 4, 5],
                "B": [-1, np.nan, np.inf, -np.inf, 10000],
            },
            index=["a", "b", "c", "d", "e"],
        )
        return ad.AnnData(data, layers={"new_layer": data})

    return create_data()


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("layer", [None, "new_layer"])
@pytest.mark.parametrize(
    ("base", "expected"),
    [
        (
            2,
            ad.AnnData(
                pd.DataFrame(
                    {"A": [np.log2(x) for x in [1, 2, 3, 4, 5]], "B": [np.nan, np.nan, np.nan, np.nan, np.log2(10000)]},
                    index=["a", "b", "c", "d", "e"],
                )
            ),
        ),
        (
            10,
            ad.AnnData(
                pd.DataFrame(
                    {
                        "A": [np.log10(x) for x in [1, 2, 3, 4, 5]],
                        "B": [np.nan, np.nan, np.nan, np.nan, np.log10(10000)],
                    },
                    index=["a", "b", "c", "d", "e"],
                )
            ),
        ),
        (
            3.5,
            ad.AnnData(
                pd.DataFrame(
                    {
                        "A": [np.log(x) / np.log(3.5) for x in [1, 2, 3, 4, 5]],
                        "B": [np.nan, np.nan, np.nan, np.nan, np.log(10000) / np.log(3.5)],
                    },
                    index=["a", "b", "c", "d", "e"],
                )
            ),
        ),
    ],
)
def test_nanlog(log_dummy_data: ad.AnnData, base: float, expected: pd.DataFrame, layer: str, *, inplace: bool) -> None:
    """Test nanlog function with different input types and log bases."""

    # AnnData
    result = nanlog(log_dummy_data, base, layer=layer, inplace=inplace)

    if not inplace:
        assert isinstance(result, ad.AnnData)
    else:
        assert result is None

    adata_updated = result if not inplace else log_dummy_data

    pd.testing.assert_frame_equal(adata_updated.to_df(layer=layer), expected.to_df())


@pytest.mark.parametrize(
    ("base", "input_data", "expected_error"),
    [
        (0, ad.AnnData(np.array([[0, 1]])), ValueError),
        (1, ad.AnnData(np.array([[0, 1]])), ValueError),
        (-1, ad.AnnData(np.array([[0, 1]])), ValueError),
        (2, "invalid_input", TypeError),
    ],
)
def test_nanlog_errors(base, input_data, expected_error):
    """Test nanlog function for invalid base values."""
    with pytest.raises(expected_error):
        nanlog(input_data, base)


@pytest.mark.parametrize(
    ("input_data", "expected_mask", "verbosity", "expect_warnings"),
    [
        # 1D array with various invalid values without warnings
        (
            np.array([np.nan, 0, -1, np.inf, -np.inf, 1, 2.1]),
            np.array([True, True, True, True, True, False, False]),
            0,
            False,
        ),
        # 2D array with various invalid values without warnings
        (
            np.array([[np.nan, 0, -1, np.inf, -np.inf, 1, 2.1]]),
            np.array([[True, True, True, True, True, False, False]]),
            0,
            False,
        ),
        # 1D array with various invalid values with warnings
        (
            np.array([np.nan, 0, -1, np.inf, -np.inf, 1, 2.1]),
            np.array([True, True, True, True, True, False, False]),
            1,
            True,
        ),
        # 2D array with various invalid values with warnings
        (
            np.array([[np.nan, 0, -1, np.inf, -np.inf, 1, 2.1]]),
            np.array([[True, True, True, True, True, False, False]]),
            1,
            True,
        ),
    ],
)
def test_check_data_integrity(input_data, expected_mask, verbosity, expect_warnings, caplog):
    """Test check_data_integrity function."""

    if not expect_warnings:
        result_mask = _detect_special_values(input_data, verbosity=verbosity)
        np.testing.assert_array_equal(result_mask, expected_mask)
    else:
        with caplog.at_level("WARNING"):
            result_mask = _detect_special_values(input_data, verbosity=verbosity)

        assert "1 nan values in the data." in caplog.text
        assert "1 zero values in the data." in caplog.text
        assert "2 negative values in the data." in caplog.text
        assert "1 inf values in the data." in caplog.text
        assert "1 negative_inf values in the data." in caplog.text


@pytest.fixture
def special_values_data() -> np.ndarray:
    return np.array([[np.nan, 0.0, -1.0], [np.inf, -np.inf, 2.5]])


@pytest.fixture
def special_values_expected() -> np.ndarray:
    return np.array([[np.nan, np.nan, np.nan], [np.nan, np.nan, 2.5]])


@pytest.mark.parametrize("verbosity", [0, 1])
def test_detect_special_values_deprecated(special_values_data: np.ndarray, verbosity: int) -> None:
    """The public wrapper warns about its deprecation and returns the same mask as the private detector."""
    expected_mask = _detect_special_values(special_values_data, verbosity=verbosity)

    with pytest.warns(FutureWarning, match="deprecated since version 0.6.0 and will be removed in version 0.7.0"):
        result_mask = detect_special_values(special_values_data, verbosity=verbosity)

    np.testing.assert_array_equal(result_mask, expected_mask)


def test_nanlog_does_not_emit_deprecation_warning(log_dummy_data: ad.AnnData) -> None:
    """Internal callers use the private detector and must not trigger the deprecation warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        nanlog(log_dummy_data)


@pytest.fixture
def special_values_adata(special_values_data: np.ndarray) -> ad.AnnData:
    return ad.AnnData(X=special_values_data.copy(), layers={"counts": special_values_data.copy()})


@pytest.mark.parametrize(
    ("input_data", "expected"),
    [
        pytest.param(np.array([[np.nan, 1.0]]), np.array([[np.nan, 1.0]]), id="nan"),
        pytest.param(np.array([[0.0, 1.0]]), np.array([[np.nan, 1.0]]), id="zero"),
        pytest.param(np.array([[-3.0, 1.0]]), np.array([[np.nan, 1.0]]), id="negative"),
        pytest.param(np.array([[np.inf, 1.0]]), np.array([[np.nan, 1.0]]), id="inf"),
        pytest.param(np.array([[-np.inf, 1.0]]), np.array([[np.nan, 1.0]]), id="negative_inf"),
        pytest.param(np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]), id="no_special_values"),
    ],
)
@pytest.mark.parametrize("layer", [None, "counts"])
def test_drop_special_values(input_data: np.ndarray, expected: np.ndarray, layer: str | None) -> None:
    adata = ad.AnnData(X=input_data.copy(), layers={"counts": input_data.copy()})
    untouched_key = "counts" if layer is None else None

    result = drop_special_values(adata, layer=layer)

    assert result is None
    np.testing.assert_array_equal(adata.X if layer is None else adata.layers[layer], expected)
    untouched = adata.X if untouched_key is None else adata.layers[untouched_key]
    np.testing.assert_array_equal(untouched, input_data)


@pytest.mark.parametrize("layer", [None, "counts"])
def test_drop_special_values_mixed(
    special_values_adata: ad.AnnData, special_values_expected: np.ndarray, layer: str | None
) -> None:
    drop_special_values(special_values_adata, layer=layer)

    result = special_values_adata.X if layer is None else special_values_adata.layers[layer]
    np.testing.assert_array_equal(result, special_values_expected)


@pytest.mark.parametrize("layer", [None, "counts"])
def test_drop_special_values_inplace_false_matches_inplace_true(
    special_values_adata: ad.AnnData, layer: str | None
) -> None:
    adata_inplace = special_values_adata.copy()
    original = special_values_adata.copy()

    adata_copy = drop_special_values(special_values_adata, layer=layer, inplace=False)
    drop_special_values(adata_inplace, layer=layer, inplace=True)

    assert isinstance(adata_copy, ad.AnnData)
    np.testing.assert_array_equal(adata_copy.X, adata_inplace.X)
    np.testing.assert_array_equal(adata_copy.layers["counts"], adata_inplace.layers["counts"])
    np.testing.assert_array_equal(special_values_adata.X, original.X)
    np.testing.assert_array_equal(special_values_adata.layers["counts"], original.layers["counts"])


@pytest.mark.parametrize(
    "inplace",
    [
        pytest.param(
            True,
            marks=pytest.mark.xfail(
                Version(version("anndata")) < Version("0.13"),
                reason="anndata < 0.13 writes modifications of a view through to its parent object. "
                "View handling of inplace functions is currently not addressed (#270)",
                strict=True,
            ),
        ),
        False,
    ],
)
def test_drop_special_values_view(
    special_values_adata: ad.AnnData, special_values_expected: np.ndarray, *, inplace: bool
) -> None:
    """Views are handled like actual objects and the parent object stays unchanged."""
    parent_original = special_values_adata.copy()
    view = special_values_adata[:, [0, 2]]

    result = drop_special_values(view, inplace=inplace)

    modified = view if inplace else result
    np.testing.assert_array_equal(modified.X, special_values_expected[:, [0, 2]])
    np.testing.assert_array_equal(special_values_adata.X, parent_original.X)


@pytest.mark.parametrize(
    ("input_dtype", "expected_dtype"),
    [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.int64, np.float64),
        (np.int32, np.float64),
    ],
)
def test_drop_special_values_dtype(input_dtype: type, expected_dtype: type) -> None:
    adata = ad.AnnData(X=np.array([[0, 1], [-2, 3]], dtype=input_dtype))

    drop_special_values(adata)

    assert adata.X.dtype == expected_dtype
    np.testing.assert_array_equal(adata.X, np.array([[np.nan, 1.0], [np.nan, 3.0]]))


def test_drop_special_values_sparse() -> None:
    """Sparse input is densified since implicit zeros are special values."""
    adata = ad.AnnData(X=sparse.csr_matrix(np.array([[0.0, 1.0], [2.0, 0.0]])))

    drop_special_values(adata)

    assert isinstance(adata.X, np.ndarray)
    np.testing.assert_array_equal(adata.X, np.array([[np.nan, 1.0], [2.0, np.nan]]))


def test_drop_special_values_missing_layer(special_values_adata: ad.AnnData) -> None:
    with pytest.raises(ValueError, match=r"not found in adata\.layers"):
        drop_special_values(special_values_adata, layer="missing")


def test_detect_special_values_invalid_type():
    """Non-ndarray input should raise TypeError."""
    with pytest.raises(TypeError, match="numpy.ndarray"):
        detect_special_values([1.0, 2.0, 3.0])
