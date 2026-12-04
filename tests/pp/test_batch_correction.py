import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy
from anndata.tests.helpers import assert_adata_equal

from alphapepttools.pp.batch_correction import coerce_nans_to_batch, drop_singleton_batches, scanpy_pycombat
from alphapepttools.pp.impute import impute_gaussian


# Test AnnData wrapper for Scanpy's PyCombat implementation
@pytest.fixture
def pycombat_test_data_simple():
    def make_dummy_data():
        df = pd.DataFrame(
            {"A": [1, 2, 4, 8, 16, 128, 256, 512, 1024], "B": [1, 2, 3, 4, 5, 6, 7, 8, 9]},
            index=list("ABCDEFGHI"),
            dtype=np.float64,
        )
        md = pd.DataFrame({"batch": list("xxxxxyyyy")}, index=list("ABCDEFGHI"))
        return df, md

    return make_dummy_data()


@pytest.fixture
def pycombat_test_data_complex():
    def make_dummy_data():
        df = pd.DataFrame(
            {"A": [1, 2, 4, 8, 16, 128, 256, 512, np.nan, 1024], "B": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]},
            index=list("ABCDEFGHIJ"),
            dtype=np.float64,
        )
        md = pd.DataFrame({"batch": [*list("xxx"), np.nan, np.nan, *list("yyyyz")]}, index=list("ABCDEFGHIJ"))
        return df, md

    return make_dummy_data()


def test_drop_singleton_batches():
    df = pd.DataFrame({"A": [1, 2, 3, 4, 5], "B": [1, 1, 2, 2, 3]}, index=list("ABCDE"))
    md = pd.DataFrame({"batch": ["x", "x", "y", "y", "z"]}, index=list("ABCDE"))
    adata = ad.AnnData(df, obs=md)

    result = drop_singleton_batches(adata, "batch")

    expected_batch = ["x", "x", "y", "y"]
    assert result.obs["batch"].tolist() == expected_batch


def test_convert_na_to_batch():
    df = pd.DataFrame({"A": [1, 2, 3], "B": [1, 2, 3]}, index=list("ABC"))
    md = pd.DataFrame({"batch": ["x", np.nan, "y"]}, index=list("ABC"))
    adata = ad.AnnData(df, obs=md)

    result = coerce_nans_to_batch(adata, "batch")

    expected_batch = ["x", "NA", "y"]
    assert result.obs["batch"].tolist() == expected_batch


def _expected_combat(adata: ad.AnnData, batch: str, covariates: list[str] | None, layer: str | None) -> ad.AnnData:
    """Reference result: copy of `adata` where only the target matrix is replaced by its scanpy.pp.combat correction."""
    proxy = coerce_nans_to_batch(ad.AnnData(X=adata.to_df(layer=layer).to_numpy(), obs=adata.obs.copy()), batch)
    corrected = scanpy.pp.combat(proxy, key=batch, covariates=covariates, inplace=False)

    expected = adata.copy()
    if layer is None:
        expected.X = corrected
    else:
        expected.layers[layer] = corrected
    return expected


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("layer", [None, "new_layer"])
@pytest.mark.parametrize("covariates", [None])
@pytest.mark.parametrize(
    ("datatype"),
    [
        # Basic case: No NaNs, adequately sized batches
        ("simple"),
        # Complex case: NaNs in data and batch and singleton batches present
        ("complex"),
    ],
)
def test_scanpy_pycombat(
    datatype, pycombat_test_data_simple, pycombat_test_data_complex, covariates, layer: str, *, inplace: bool
):
    """
    Test the scanpy_pycombat function with various scenarios.
    """

    if datatype == "simple":
        df, md = pycombat_test_data_simple
    elif datatype == "complex":
        df, md = pycombat_test_data_complex

    adata = ad.AnnData(df, obs=md)
    adata = impute_gaussian(adata, inplace=False)
    adata = drop_singleton_batches(adata, batch="batch")
    # Layer must differ from X, otherwise correcting the wrong matrix goes unnoticed
    adata.layers["new_layer"] = adata.X * 2 + 3
    original = adata.copy()

    expected = _expected_combat(original, batch="batch", covariates=covariates, layer=layer)

    result = scanpy_pycombat(adata, batch="batch", covariates=covariates, layer=layer, inplace=inplace)

    if not inplace:
        assert isinstance(result, ad.AnnData)
        assert_adata_equal(adata, original)
        adata = result
    else:
        assert result is None

    assert_adata_equal(adata, expected)


def test_scanpy_pycombat_layer_none(pycombat_test_data_simple):
    """When layer=None, the corrected matrix is written back to adata.X (not a layer)."""
    df, md = pycombat_test_data_simple
    adata = ad.AnnData(df, obs=md)
    X_before = adata.X.copy()

    result = scanpy_pycombat(adata, batch="batch", layer=None)

    # in-place modification on the local `adata` rebound in the function — returns None
    assert result is None
    # caller's adata.X was modified before the rebind (astype on line 184), and copy=False
    # path still mutates the caller's X via line 212 when no NaN-coerce is needed
    assert not np.array_equal(adata.X, X_before)


def test_scanpy_pycombat_coerces_nan_batches():
    """NaN values in the batch column should be coerced to an 'NA' batch."""
    df = pd.DataFrame(
        {"A": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0], "B": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
        index=list("ABCDEF"),
    )
    md = pd.DataFrame({"batch": ["x", "x", "x", np.nan, np.nan, np.nan]}, index=list("ABCDEF"))
    adata = ad.AnnData(df, obs=md)

    # expected: NaN batches become one "NA" batch, then combat corrects on that grouping
    expected_adata = coerce_nans_to_batch(adata.copy(), "batch")
    expected_adata.X = expected_adata.X.astype(float)
    scanpy.pp.combat(expected_adata, key="batch", inplace=True)

    result = scanpy_pycombat(adata, batch="batch", copy=True)

    assert result.obs["batch"].tolist() == ["x", "x", "x", "NA", "NA", "NA"]
    pd.testing.assert_frame_equal(result.to_df(), expected_adata.to_df())


def test_scanpy_pycombat_raises_on_nan_data(pycombat_test_data_simple):
    """If adata.X contains NaNs, scanpy_pycombat raises ValueError."""
    df, md = pycombat_test_data_simple
    df_with_nan = df.copy()
    df_with_nan.iloc[0, 0] = np.nan
    adata = ad.AnnData(df_with_nan, obs=md)

    with pytest.raises(ValueError, match="contains NaN"):
        scanpy_pycombat(adata, batch="batch")


def test_scanpy_pycombat_raises_on_singleton_batch():
    """If a batch contains only one sample, scanpy_pycombat raises ValueError."""
    df = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0, 4.0, 5.0], "B": [1.0, 2.0, 3.0, 4.0, 5.0]},
        index=list("ABCDE"),
    )
    md = pd.DataFrame({"batch": ["x", "x", "y", "y", "z"]}, index=list("ABCDE"))  # z is singleton
    adata = ad.AnnData(df, obs=md)

    with pytest.raises(ValueError, match="only one single sample"):
        scanpy_pycombat(adata, batch="batch")
