import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy
from anndata.tests.helpers import assert_adata_equal

from alphapepttools.pp.batch_correction import _coerce_nans_to_batch, drop_singleton_batches, scanpy_pycombat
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


@pytest.fixture
def adata_with_singleton_batches() -> ad.AnnData:
    """AnnData with singleton batches (`b`, `c`), missing batch labels and a layer"""
    X = np.arange(12, dtype=float).reshape(6, 2)
    obs = pd.DataFrame({"batch": ["a", "a", "b", np.nan, np.nan, "c"]}, index=[f"s{i}" for i in range(1, 7)])
    return ad.AnnData(X=X, obs=obs, layers={"raw": X * 2})


def test_drop_singleton_batches():
    df = pd.DataFrame({"A": [1, 2, 3, 4, 5], "B": [1, 1, 2, 2, 3]}, index=list("ABCDE"))
    md = pd.DataFrame({"batch": ["x", "x", "y", "y", "z"]}, index=list("ABCDE"))
    adata = ad.AnnData(df, obs=md)

    result = drop_singleton_batches(adata, "batch", inplace=False)

    expected_batch = ["x", "x", "y", "y"]
    assert result.obs["batch"].tolist() == expected_batch


@pytest.mark.parametrize("batch_dtype", [object, "category"])
def test_convert_na_to_batch(batch_dtype):
    batch_values = pd.Series(["x", np.nan, "y"], index=list("ABC")).astype(batch_dtype)

    result = _coerce_nans_to_batch(batch_values)

    assert result.tolist() == ["x", "NA", "y"]


def _expected_combat(adata: ad.AnnData, batch: str, covariates: list[str] | None, layer: str | None) -> ad.AnnData:
    """Reference result: copy of `adata` where only the target matrix is replaced by its scanpy.pp.combat correction."""
    proxy = ad.AnnData(X=adata.to_df(layer=layer).to_numpy(), obs=adata.obs.copy())
    proxy.obs[batch] = _coerce_nans_to_batch(proxy.obs[batch])
    corrected = scanpy.pp.combat(proxy, key=batch, covariates=covariates, inplace=False)

    expected = adata.copy()
    if layer is None:
        expected.X = corrected
    else:
        expected.layers[layer] = corrected
    return expected


@pytest.mark.parametrize("as_view", [False, True], ids=["actual", "view"])
def test_drop_singleton_batches_inplace_false_returns_modified_copy(
    adata_with_singleton_batches: ad.AnnData, *, as_view: bool
) -> None:
    """`inplace=False` returns a subset actual object and leaves the input (and the parent of a view) unchanged."""
    adata_input = adata_with_singleton_batches[:5] if as_view else adata_with_singleton_batches
    adata_input_before = adata_input.copy()
    parent_before = adata_with_singleton_batches.copy()

    result = drop_singleton_batches(adata_input, batch="batch", inplace=False)

    assert isinstance(result, ad.AnnData)
    assert not result.is_view
    assert result.n_obs < adata_input.n_obs
    assert adata_input.is_view == as_view
    assert_adata_equal(adata_input, adata_input_before)
    assert_adata_equal(adata_with_singleton_batches, parent_before)


# Writing metadata to a view initializes it as an actual object, which anndata reports with a warning
@pytest.mark.filterwarnings("ignore::anndata.ImplicitModificationWarning")
@pytest.mark.parametrize("as_view", [False, True], ids=["actual", "view"])
def test_drop_singleton_batches_inplace_true_matches_inplace_false(
    adata_with_singleton_batches: ad.AnnData, *, as_view: bool
) -> None:
    """`inplace=True` returns None and subsets the input to match the `inplace=False` result.

    A view input becomes an actual object and its parent stays unchanged.
    """
    adata_input = adata_with_singleton_batches[:5] if as_view else adata_with_singleton_batches
    expected = drop_singleton_batches(adata_input, batch="batch", inplace=False)
    parent_before = adata_with_singleton_batches.copy()

    result = drop_singleton_batches(adata_input, batch="batch", inplace=True)

    assert result is None
    assert not adata_input.is_view
    assert_adata_equal(adata_input, expected)
    if as_view:
        assert_adata_equal(adata_with_singleton_batches, parent_before)


@pytest.mark.parametrize("inplace", [True, False])
def test_drop_singleton_batches_coerces_missing_batch(
    adata_with_singleton_batches: ad.AnnData, *, inplace: bool
) -> None:
    """Missing batch labels are grouped into an `NA` batch, which is kept if it has more than one sample."""
    result = drop_singleton_batches(adata_with_singleton_batches, batch="batch", inplace=inplace)

    adata_result = adata_with_singleton_batches if inplace else result
    assert adata_result.obs_names.tolist() == ["s1", "s2", "s4", "s5"]
    assert adata_result.obs["batch"].tolist() == ["a", "a", "NA", "NA"]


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
    drop_singleton_batches(adata, batch="batch", inplace=True)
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


@pytest.mark.parametrize("batch_dtype", [object, "category"])
@pytest.mark.parametrize("inplace", [False, True])
def test_scanpy_pycombat_nan_batch(pycombat_test_data_simple, batch_dtype, *, inplace: bool):
    """NaNs in the batch column are corrected as a single 'NA' batch, also when modifying inplace."""
    df, _ = pycombat_test_data_simple
    md = pd.DataFrame({"batch": ["x", "x", "x", np.nan, np.nan, "y", "y", "y", "y"]}, index=df.index).astype(
        batch_dtype
    )
    adata = ad.AnnData(df, obs=md)
    original = adata.copy()

    expected = _expected_combat(original, batch="batch", covariates=None, layer=None)

    result = scanpy_pycombat(adata, batch="batch", inplace=inplace)
    adata = adata if inplace else result

    assert_adata_equal(adata, expected)
