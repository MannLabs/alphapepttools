"""Metrics for the evaluation of imputation"""

import anndata as ad
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

from alphapepttools.metrics.feature_level import METRICS_KEY, _set_nested_dict

NEIGHBORHOOD_PRESERVATION_KEY = "neighborhood_preservation"


def _knn_adjacency(embedding: np.ndarray, n_neighbors: int) -> csr_matrix:
    """Binary observations x observations adjacency matrix of the k nearest neighbours, excluding self.

    Parameters
    ----------
    embedding
        Array of shape (observations, dimensions)
    n_neighbors
        Number of nearest neighbours per observation, excluding the observation itself

    Returns
    -------
    Sparse boolean matrix of shape (observations, observations), with `True` where the column
    observation is one of the `n_neighbors` nearest neighbours of the row observation.
    """
    # Querying without arguments makes scikit-learn exclude every observation from its own neighbourhood,
    # which stays correct when duplicate observations make the self-match ambiguous.
    indices = NearestNeighbors(n_neighbors=n_neighbors).fit(embedding).kneighbors(return_distance=False)

    n_obs = indices.shape[0]
    indptr = np.arange(n_obs + 1) * n_neighbors
    return csr_matrix(
        (np.ones(indices.size, dtype=bool), indices.ravel(), indptr),
        shape=(n_obs, n_obs),
    )


def _neighborhood_overlap(before: np.ndarray, after: np.ndarray, n_neighbors: int) -> dict[str, np.ndarray | float]:
    """Overlap of the k nearest neighbours of every observation between two embeddings.

    Parameters
    ----------
    before
        Array of shape (observations, dimensions) with the embedding before the processing step
    after
        Array of shape (observations, dimensions) with the embedding after the processing step
    n_neighbors
        Number of nearest neighbours per observation, excluding the observation itself

    Returns
    -------
    dict with `per_observation`, `mean_overlap`, `chance_overlap` and `adjusted_overlap`,
    as described in :func:`neighborhood_preservation`.
    """
    n_obs = before.shape[0]

    # Element-wise product of the binary neighbour graphs: 1 where a neighbour is shared, 0 otherwise
    shared = _knn_adjacency(before, n_neighbors).multiply(_knn_adjacency(after, n_neighbors))
    per_observation = np.asarray(shared.sum(axis=1)).ravel() / n_neighbors

    mean_overlap = float(per_observation.mean())
    chance_overlap = n_neighbors / (n_obs - 1)
    adjusted_overlap = (mean_overlap - chance_overlap) / (1 - chance_overlap) if chance_overlap < 1 else np.nan

    return {
        "per_observation": per_observation,
        "mean_overlap": mean_overlap,
        "chance_overlap": chance_overlap,
        "adjusted_overlap": float(adjusted_overlap),
    }


def neighborhood_preservation(
    adata: ad.AnnData,
    before: str,
    after: str,
    *,
    n_neighbors: int = 5,
    key_added: str | None = None,
    inplace: bool = True,
) -> dict[str, np.ndarray | float] | None:
    r"""Neighborhood preservation between two embeddings of the same observations.

    Quantifies how strongly a processing step, e.g. imputation, rearranged the local structure of the data,
    by comparing the k nearest neighbours of every observation in two embeddings stored in `adata.obsm`,
    e.g. the sample PCA before and after imputation:

    .. math::

        \text{overlap}_i = \frac{|N_{\text{before}}(i) \cap N_{\text{after}}(i)|}{k}

    where :math:`N(i)` is the set of the k nearest neighbours of observation :math:`i`, excluding itself.

    Two unrelated embeddings still share neighbours by chance, so the mean overlap is corrected for that
    chance level, in the spirit of the adjusted Rand index:

    .. math::

        \text{adjusted overlap} = \frac{\overline{\text{overlap}} - \text{chance}}{1 - \text{chance}},
        \qquad \text{chance} = \frac{k}{n_{\text{obs}} - 1}

    An adjusted overlap of 1 means that every neighbourhood is preserved; 0 means that the embedding after the
    step is no more similar to the one before than a random embedding would be.

    Parameters
    ----------
    adata
        AnnData object holding both embeddings in `adata.obsm`
    before
        Key in `adata.obsm` of the embedding before the processing step, e.g. the PCA coordinates computed
        with :func:`alphapepttools.tl.pca` and `embeddings_name="pca_log2"`
    after
        Key in `adata.obsm` of the embedding after the processing step. The number of dimensions may differ
        from `before`.
    n_neighbors
        Number of nearest neighbours per observation, excluding the observation itself. Must be smaller than
        the number of observations. A natural choice is the number of replicates per group minus one.
    key_added
        Name under which the results are stored if `inplace=True`. Defaults to `"<before>_vs_<after>"`.
    inplace
        If `True` (default), stores the overlap per observation in `adata.obs[f"{key_added}_overlap"]` and the
        summary (`mean_overlap`, `chance_overlap`, `adjusted_overlap`, `n_neighbors`) in
        `adata.uns["metrics"]["neighborhood_preservation"][key_added]`, and returns `None`.
        If `False`, returns the results as a dictionary and leaves `adata` unchanged.

    Returns
    -------
    If `inplace=True`, `None`. If `inplace=False`, a dictionary with the keys

    - `per_observation`: overlap fraction per observation, between 0 and 1
    - `mean_overlap`: mean overlap across observations
    - `chance_overlap`: overlap expected for two unrelated embeddings, `n_neighbors / (n_obs - 1)`
    - `adjusted_overlap`: mean overlap rescaled so that 1 is perfect preservation and 0 is chance level;
      `NaN` if the correction is undefined, i.e. if every observation neighbours every other one

    Raises
    ------
    KeyError
        If `before` or `after` is not a key of `adata.obsm`
    ValueError
        If `n_neighbors` is not between 1 and the number of observations minus one

    Examples
    --------
    Compare the sample PCA before imputation (complete proteins only) with the PCA after imputation:

    .. code-block:: python

        import numpy as np
        import alphapepttools as apt

        # PCA before imputation, on the proteins without missing values
        adata.var["complete"] = np.isfinite(adata.layers["log2"]).all(axis=0)
        apt.tl.pca(adata, layer="log2", embeddings_name="pca_log2", meta_data_mask_column_name="complete")

        # Impute a copy of the layer and run PCA on all proteins
        adata.layers["imputed_knn"] = adata.layers["log2"].copy()
        apt.pp.impute_knn(adata, layer="imputed_knn")
        apt.tl.pca(adata, layer="imputed_knn", embeddings_name="pca_imputed_knn")

        # Store the results in adata ...
        apt.metrics.neighborhood_preservation(adata, before="pca_log2", after="pca_imputed_knn")
        print(adata.uns["metrics"]["neighborhood_preservation"]["pca_log2_vs_pca_imputed_knn"])

        # ... or get them as a dictionary
        result = apt.metrics.neighborhood_preservation(adata, before="pca_log2", after="pca_imputed_knn", inplace=False)
        print(result["adjusted_overlap"])

    Notes
    -----
    The chance overlap grows with the neighbourhood size relative to the number of observations, so values are
    only comparable between datasets with similar numbers of observations and the same `n_neighbors`.
    """
    for key in (before, after):
        if key not in adata.obsm:
            raise KeyError(f"'{key}' is not in adata.obsm; available keys are {list(adata.obsm)}.")

    n_obs = adata.n_obs
    if not 1 <= n_neighbors < n_obs:
        raise ValueError(f"`n_neighbors` must be between 1 and {n_obs - 1} (n_obs - 1), got {n_neighbors}.")

    result = _neighborhood_overlap(
        np.asarray(adata.obsm[before], dtype=float),
        np.asarray(adata.obsm[after], dtype=float),
        n_neighbors=n_neighbors,
    )
    if not inplace:
        return result

    key_added = key_added or f"{before}_vs_{after}"
    adata.obs[f"{key_added}_overlap"] = result["per_observation"]
    summary = {key: value for key, value in result.items() if key != "per_observation"} | {"n_neighbors": n_neighbors}
    adata.uns = _set_nested_dict(adata.uns, keys=[METRICS_KEY, NEIGHBORHOOD_PRESERVATION_KEY, key_added], value=summary)
    return None
