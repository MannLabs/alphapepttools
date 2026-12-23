import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from alphapepttools.metrics import principal_component_regression


@pytest.fixture
def adata_dummy():
    """Minimal anndata object with PCA results."""
    np.random.seed(0)
    n_cells = 100
    n_genes = 50
    n_pcs = 10

    X = np.random.randn(n_cells, n_genes)
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(n_cells)])

    # Add covariates
    obs["continuous"] = np.random.randn(n_cells)
    obs["categorical"] = pd.Series(np.random.choice(["A", "B", "C"], size=n_cells), dtype="category")
    obs["string"] = ["label"] * n_cells  # unsupported type

    obsm = {"X_pca": np.random.randn(n_cells, n_pcs), "custom_pca": np.random.randn(n_cells, n_pcs)}
    uns = {
        "variance_pca": {"variance_ratio": np.linspace(0.1, 0.01, n_pcs)},
        "custom_pca": {"variance_ratio": np.linspace(0.1, 0.01, n_pcs)},
    }

    return ad.AnnData(
        X=X,
        obs=obs,
        obsm=obsm,
        uns=uns,
    )


def _pcr_score(adata: ad.AnnData, covariate: str, **kwargs) -> float:
    return principal_component_regression(adata, covariate=covariate, inplace=False, **kwargs).loc[
        covariate, "explained_variance"
    ]


@pytest.mark.parametrize(("covariate", "expected_score"), [("continuous", 0.0067), ("categorical", 0.0)])
def test_principal_component_regression_score(adata_dummy, covariate, expected_score):
    score = _pcr_score(adata_dummy, covariate)

    assert np.isclose(score, expected_score, atol=1e-4)


@pytest.mark.parametrize("pca_keys", [{}, {"pca_key": "custom_pca", "pca_key_uns": "custom_pca"}])
def test_principal_component_regression_subset_components(adata_dummy, pca_keys):
    score_all = _pcr_score(adata_dummy, "continuous", **pca_keys)

    score_subset = _pcr_score(adata_dummy, "continuous", n_components=5, **pca_keys)

    assert score_subset <= score_all


def test_principal_component_regression_inplace_false_returns_one_row_dataframe(adata_dummy):
    result = principal_component_regression(adata_dummy, covariate="continuous", inplace=False)

    assert isinstance(result, pd.DataFrame)
    assert list(result.index) == ["continuous"]
    assert list(result.columns) == ["explained_variance"]


def test_principal_component_regression_inplace_false_leaves_adata_unchanged(adata_dummy):
    uns_keys_before = set(adata_dummy.uns.keys())

    principal_component_regression(adata_dummy, covariate="continuous", inplace=False)

    assert set(adata_dummy.uns.keys()) == uns_keys_before


@pytest.mark.parametrize(
    ("kwargs", "expected_key"),
    [({}, "principal_component_regression"), ({"key_added": "pcr_continuous"}, "pcr_continuous")],
)
def test_principal_component_regression_inplace_true_matches_inplace_false(adata_dummy, kwargs, expected_key):
    returned = principal_component_regression(adata_dummy, covariate="continuous", inplace=False)

    stored_return = principal_component_regression(adata_dummy, covariate="continuous", inplace=True, **kwargs)

    assert stored_return is None
    pd.testing.assert_frame_equal(adata_dummy.uns[expected_key], returned)


def test_principal_component_regression__unset_inplace_warns_and_returns_result(adata_dummy):
    """Until the default changes, omitting `inplace` warns and behaves like `inplace=False`"""
    expected = principal_component_regression(adata_dummy, covariate="continuous", inplace=False)

    with pytest.warns(FutureWarning, match=r"argument inplace will change.*`True` in version 0\.7\.0\. Pass `inplace`"):
        result = principal_component_regression(adata_dummy, covariate="continuous")

    pd.testing.assert_frame_equal(result, expected)
    assert "principal_component_regression" not in adata_dummy.uns


@pytest.mark.parametrize("inplace", [True, False])
def test_principal_component_regression__explicit_inplace_does_not_warn(adata_dummy, *, inplace: bool):
    """Setting `inplace` explicitly silences the warning about the changing default"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        principal_component_regression(adata_dummy, covariate="continuous", inplace=inplace)


def test_principal_component_regression_missing_covariate(adata_dummy):
    with pytest.raises(KeyError, match="not found in `adata.obs`"):
        principal_component_regression(adata_dummy, covariate="missing")


def test_principal_component_regression_missing_pca_key_obsm(adata_dummy):
    with pytest.raises(KeyError, match="was not found in `adata.obsm`"):
        principal_component_regression(adata_dummy, covariate="continuous", pca_key="missing_key")


def test_principal_component_regression_missing_pca_uns_key(adata_dummy):
    with pytest.raises(KeyError, match="was not found in `adata.uns`"):
        principal_component_regression(adata_dummy, covariate="continuous", pca_key_uns="missing_key")


def test_principal_component_regression_unsupported_dtype(adata_dummy):
    with pytest.raises(TypeError, match="not supported. Must be numeric or categorical"):
        principal_component_regression(adata_dummy, covariate="string")
