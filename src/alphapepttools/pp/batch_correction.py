import anndata as ad
import numpy as np
import scanpy

from alphapepttools._decorator import deprecated_copy
from alphapepttools._layers import get_matrix
from alphapepttools._logging import get_logger

logger = get_logger()


def coerce_nans_to_batch(
    adata: ad.AnnData,
    batch: str,
) -> ad.AnnData:
    """Coerce NaN values in a batch column to a single "NA" batch.

    Parameters
    ----------
    adata
        Annotated data matrix, where rows are cells and columns are features
    batch
        Name of the batch feature in obs, the variation associated with this feature will be corrected

    Returns
    -------
    Annotated data matrix with NaN values in the batch column replaced by "NA"

    Examples
    --------
    Missing values in the batch column are assigned to their own batch `"NA"`:

    >>> adata = ad.AnnData(
    ...     X=np.ones((5, 3)),
    ...     obs=pd.DataFrame({"batch": ["A", "B", np.nan, "A", np.nan]}, index=[f"sample{i}" for i in range(5)]),
    ... )
    >>> adata_corrected = coerce_nans_to_batch(adata, batch="batch")
    >>> adata_corrected.obs["batch"].unique().tolist()
    ['A', 'B', 'NA']

    """
    adata = adata.copy()

    if adata.obs[batch].isna().sum() > 0:
        logger.info(f" coerce_nans_to_batch: Replacing NaNs in {batch} with 'NA'...")
        # Categorical columns reject fill values that are not among their categories
        adata.obs[batch] = adata.obs[batch].astype(object).fillna("NA")
    else:
        logger.info(f" No NaNs found in {batch}.")

    return adata


def drop_singleton_batches(
    adata: ad.AnnData,
    batch: str,
) -> ad.AnnData:
    """Drop samples from batches that contain only a single sample.

    Parameters
    ----------
    adata
        Annotated data matrix, where rows are cells and columns are features
    batch
        Name of the batch feature in obs, the variation associated with this feature will be corrected

    Returns
    -------
    Annotated data matrix with samples from singleton batches removed

    Examples
    --------
    Only the samples from batch `"B"` remain, all other batches contain a single sample:

    >>> adata = ad.AnnData(
    ...     X=np.ones((5, 3)),
    ...     obs=pd.DataFrame({"batch": ["A", "B", "B", "C", "D"]}, index=[f"sample{i}" for i in range(5)]),
    ... )
    >>> adata_filtered = apt.pp.drop_singleton_batches(adata, batch="batch")
    >>> adata_filtered.shape
    (2, 3)

    """
    adata = adata.copy()

    # Always coerce NA values in the batch column into a single "NA" batch
    # suppress logging here:
    adata = coerce_nans_to_batch(adata, batch)

    # If any level of the to-correct data has only one level, drop it
    batch_level_count = adata.obs.groupby(batch)[batch].transform("count")

    if any(batch_level_count == 1):
        singleton_batch_samples = adata.obs.loc[batch_level_count == 1, batch]
        logger.info(
            f" coerce_nans_to_batch: Some levels of batch '{batch}' have only one sample. Dropped samples and their respective value in '{batch}': {list(zip(singleton_batch_samples.index.tolist(), singleton_batch_samples.tolist(), strict=False))}"
        )
        return adata[batch_level_count > 1, :].copy()
    logger.info(f" coerce_nans_to_batch: No singleton batches found for {batch}.")

    return adata


@deprecated_copy(since="0.5.0", removed_in="0.6.0")
def scanpy_pycombat(
    adata: ad.AnnData,
    batch: str,
    covariates: list[str] | None = None,
    layer: str | None = None,
    *,
    inplace: bool = True,
) -> ad.AnnData | None:
    """Correct batch effects using the ComBat method :cite:p:`Johnson.2007`.

    Applies empirical Bayes batch correction to remove systematic
    non-biological variation associated with a batch variable in
    ``adata.obs``. The input data must be free of NaN values. Remove features with missing values or run an appropriate imputation method before calling this function.

    Uses :func:`scanpy.pp.combat` under the hood :cite:p:`Wolf.2018`.

    Parameters
    ----------
    adata
        Annotated data matrix, where rows are cells and columns are features. The data matrix
        cannot contain NaN values
    batch
        Name of the batch feature in obs, the variation associated with this feature will be corrected.
        Missing values in this column are treated as one single "NA" batch.
    covariates
        Columns in `adata.obs` indicating biological variation. Variation associated with these columns will be retained.
    layer
        Name of the layer to batch correct. The corrected values overwrite this layer.
        If None (default), adata.X is corrected
    inplace
        If `True` (default), modifies `adata` inplace and returns `None`. If `False`, returns a modified copy
        of `adata`.

    Returns
    -------
    AnnData with batch correction applied to layer.
    If `inplace=True` modifies the anndata object at layer inplace and returns None. If `inplace=False`,
    returns a modified copy

    Examples
    --------
    Create example data in which the two batches are offset from each other:

    >>> rng = np.random.default_rng(0)
    >>> adata = ad.AnnData(
    ...     X=np.vstack([rng.normal(loc=1, size=(3, 4)), rng.normal(loc=-1, size=(3, 4))]),
    ...     obs=pd.DataFrame({"batch": ["B1", "B1", "B1", "B2", "B2", "B2"]}, index=[f"sample{i}" for i in range(6)]),
    ...     var=pd.DataFrame(index=["protein1", "protein2", "protein3", "protein4"]),
    ... )
    >>> batch_difference = adata.X[:3].mean() - adata.X[3:].mean()
    >>> round(float(batch_difference), 2)
    2.27

    Apply the batch correction to `adata.X`, which removes the offset:

    >>> apt.pp.scanpy_pycombat(adata, batch="batch")
    >>> batch_difference = adata.X[:3].mean() - adata.X[3:].mean()
    >>> abs(round(float(batch_difference), 2))
    0.0

    References
    ----------
    - :cite:p:`Johnson.2007` Johnson, W. E., Li, C., & Rabinovic, A. (2007). Adjusting batch effects in microarray expression data using empirical Bayes methods. Biostatistics (Oxford, England), 8(1), 118-127. https://doi.org/10.1093/biostatistics/kxj037
    - :cite:p:`Wolf.2018` Wolf, F. A., Angerer, P., & Theis, F. J. (2018). SCANPY: large-scale single-cell gene expression data analysis. Genome biology, 19(1), 15. https://doi.org/10.1186/s13059-017-1382-0
    """
    adata = adata if inplace else adata.copy()

    logger.info(f" scanpy_pycombat: Apply pyComBat to correct for {batch}")
    data = get_matrix(adata, layer=layer)
    # NaN check: if any nans are present in the data, batch correction cannot be performed
    if np.isnan(data).any():
        logger.warning(
            " scanpy_pycombat: Error in batch correction: Data matrix contains NaN values. This causes scanpy.pp.combat to fail and return all nans, therefore batch correction can not be performed. Consider running 'impute_gaussian' or another imputation prior to batch correction to remove the missing values."
        )
        raise ValueError(" scanpy_pycombat: Data matrix contains NaN values.")

    # scanpy.pp.combat only operates on .X and casts obs[batch] to categorical, so it runs on a minimal
    # proxy holding the target matrix as .X. This keeps all side effects off the caller's object.
    proxy = ad.AnnData(X=data, obs=adata.obs[[batch, *(covariates or [])]].copy())

    # Harmonize NA values in the batch column into a single "NA" batch
    if proxy.obs[batch].isna().any():
        logger.info(f" scanpy_pycombat: Found NaNs in {batch}, coercing them into a 'NA' batch...")
        proxy = coerce_nans_to_batch(proxy, batch)

    # Batch correct; apparently pyCombat from scanpy sets everything to nan if there is a batch that contains only one cell
    # i.e. if a sample only occurs once per plate, everything fails and we get all nans
    # this is a known issue, but it is not clear how to fix it https://github.com/scverse/scanpy/issues/1175
    # for now, we will just catch the error and report it.
    if (proxy.obs[batch].value_counts() == 1).any():
        logger.warning(
            f" scanpy_pycombat: Error in batch correction: At least one batch of {batch} contains only one single sample. This causes scanpy.pp.combat to fail and return all nans, therefore batch correction can not be performed. Consider running 'drop_singleton_batches' prior to batch correction to remove these samples."
        )
        raise ValueError(" scanpy_pycombat: At least one batch contains only one single sample.")

    batch_corrected_result = scanpy.pp.combat(proxy, key=batch, covariates=covariates, inplace=False)

    if layer is None:
        adata.X = batch_corrected_result
    else:
        adata.layers[layer] = batch_corrected_result

    return None if inplace else adata
