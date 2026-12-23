"""Principal component regression"""

from typing import cast

import anndata as ad
import numpy as np
import pandas as pd
from scverse_misc import Deprecation
from sklearn.linear_model import LinearRegression

from alphapepttools._decorator import warn_future_default

_PCA_VARIANCE_RATIO = "variance_ratio"
_PCR_SCORE = "explained_variance"


def _verify_keys__principal_component_regression(
    adata: ad.AnnData, covariate: str, pca_key: str, pca_uns_key: str
) -> None:
    """Validate keys required for PCR

    Raises
    ------
    KeyError
        For missing keys
    """
    if pca_key not in adata.obsm:
        raise KeyError(
            f"Key `pca_key={pca_key}` was not found in `adata.obsm`. Run `alphapepttools.tl.pca` first or specify correct key."
        )

    if pca_uns_key not in adata.uns:
        raise KeyError(
            f"Key `pca_key_uns={pca_uns_key}` was not found in `adata.uns`. Run `alphapepttools.tl.pca` first or specify correct key."
        )

    if covariate not in adata.obs:
        raise KeyError(f"Column `{covariate}` not found in `adata.obs`")


def _pcr(principal_component_embeddings: np.ndarray, covariate: np.ndarray, explained_variance: np.ndarray) -> float:
    """Weighted mean of explained variance

    Parameters
    ----------
    principal_component_embeddings
        PCA embeddings matrix (N observations x C components)
    covariate
        Values of covariate (N observations x 1 | L levels if categorical, encoded)
    explained_variance
        Explained variance per component/weighting factor (C components x 1)

    Returns
    -------
    Explained variance of covariate over C components assuming a linear relationship

    Notes
    -----
    The R2 per component is clamped at a minimum of 0 as done in the reference implementation :cite:p:`Luecken.2022`,
    since a negative explained variance is non-sensical. It follows that the implementation
    tends to overestimate the explained variance by a covariate.

    References
    ----------
    - :cite:p:`Luecken.2022` Luecken, M.D., Büttner, M., Chaichoompu, K. et al. Benchmarking atlas-level data integration in single-cell genomics. Nat Methods 19, 41-50 (2022). https://doi.org/10.1038/s41592-021-01336-8

    """
    # Transpose from (samples, PCs) to (PCs, samples) to easily iterate through PCs
    principal_component_embeddings = principal_component_embeddings.T

    return sum(
        var_explained * max(0, LinearRegression(fit_intercept=True).fit(covariate, pc_i).score(covariate, pc_i))
        for pc_i, var_explained in zip(principal_component_embeddings, explained_variance, strict=True)
    )


@warn_future_default("inplace", Deprecation("0.6.0", "It will change to `True` in version 0.7.0."))
def principal_component_regression(
    adata: ad.AnnData,
    covariate: str,
    n_components: int | None = None,
    pca_key: str = "X_pca",
    pca_key_uns: str = "variance_pca",
    *,
    key_added: str = "principal_component_regression",
    inplace: bool | None = None,
) -> pd.DataFrame | None:
    r"""Compute principal component regression (PCR) score.

    Estimates how much of the variation in a given covariate is captured in PCA space,
    based on the correlation between the covariate and each principal component (PC).
    The final score is computed as a weighted sum of squared correlations between the covariate
    and the first `n_components` PCs, with weights given by the variance explained by each PC:

    .. math::

        \mathrm{PCR} = \sum_{n=1}^{N} \left( \mathrm{PCC}(C, PC_n)^2 \cdot \mathrm{Var}(PC_n) \right)

    where :math:`\mathrm{PCC}(C, PC_n)` is the Pearson correlation coefficient between the covariate :math:`C`
    and the :math:`n`-th principal component, and :math:`\mathrm{Var}(PC_n)` is the proportion of variance explained
    by that component.

    Parameters
    ----------
    adata
        AnnData object
    covariate
        Covariate of interest as column in `adata.obs`. For continuous covariates, the pearson correlation coefficient (PCC) is computed between covariate and
        principal component. Categorical covariates (`dtype=category`) are one hot encoded
    n_components
        Number of principal components to consider. If `None`, uses all available components
    pca_key
        Key in `adata.obsm` that stores PCA embeddings
    pca_key_uns
        Key in `adata.uns` that stores information on the PCA
    key_added
        Key in `adata.uns` under which the result is stored if `inplace=True`
    inplace
        If True, stores the result in `adata.uns[key_added]` and returns None.
        If False, returns the result without modifying `adata`.
        If not set, behaves like `False` and emits a `FutureWarning`: the default will change to `True` in version 0.7.0

    Returns
    -------
    None if `inplace=True`. Otherwise, a one-row :class:`pandas.DataFrame` indexed by the name of the covariate
    with the column `explained_variance`: the principal component regression score, i.e. an estimate of how much
    variance in PCA space is explained by the covariate

    Raises
    ------
    KeyError
        For missing keys
    TypeError
        If `covariate` dtype is not numeric or categorical


    Example
    -------

    .. code-block:: python

        import alphapepttools as at

        at.tl.pca(adata)
        at.metrics.principal_component_regression(adata, covariate="batch", inplace=True)
        adata.uns["principal_component_regression"]

        # Return the result instead of storing it
        pcr = at.metrics.principal_component_regression(adata, covariate="batch", inplace=False)
        pcr.loc["batch", "explained_variance"]

        # With custom PCA keys
        at.tl.pca(adata, layer="layer_batch_corrected", embeddings_name="pca_batch_corrected")
        at.metrics.principal_component_regression(
            adata,
            covariate="batch",
            pca_key="pca_batch_corrected",
            pca_key_uns="pca_batch_corrected",
            inplace=True,
        )

    Notes
    -----
    As originally discussed in Büttner et al. :cite:p:`Buttner.2019`, principal component regression assumes
    a linear relationship between the covariate and the principal components. This assumption may not hold in all cases.
    Furthermore, because this method captures both true and spurious correlations, it can potentially overestimate
    the contribution of the covariate to variation in PCA space.

    References
    ----------
    - :cite:p:`Luecken.2022` Luecken, M.D., Büttner, M., Chaichoompu, K. et al. Benchmarking atlas-level data integration in single-cell genomics. Nat Methods 19, 41-50 (2022). https://doi.org/10.1038/s41592-021-01336-8
    - :cite:p:`Buttner.2019` Büttner, M., Miao, Z., Wolf, F.A. et al. A test metric for assessing single-cell RNA-seq batch correction. Nat Methods 16, 43-49 (2019). https://doi.org/10.1038/s41592-018-0254-1
    """
    _verify_keys__principal_component_regression(adata, covariate=covariate, pca_key=pca_key, pca_uns_key=pca_key_uns)

    pca_embeddings = cast("np.ndarray", adata.obsm[pca_key])
    explained_variance = adata.uns[pca_key_uns][_PCA_VARIANCE_RATIO]

    if n_components is not None:
        pca_embeddings = pca_embeddings[:, :n_components]
        explained_variance = explained_variance[:n_components]

    y = adata.obs[covariate]
    if pd.api.types.is_numeric_dtype(y):
        y = y.to_numpy().reshape(-1, 1)
    elif pd.api.types.is_categorical_dtype(y):
        y = pd.get_dummies(y).to_numpy()
    else:
        raise TypeError(f"Dtype of column {y.dtype} not supported. Must be numeric or categorical")

    score = _pcr(pca_embeddings, y, explained_variance)
    result = pd.DataFrame({_PCR_SCORE: [score]}, index=pd.Index([covariate], name="covariate"))

    if inplace:
        adata.uns[key_added] = result
        return None
    return result
