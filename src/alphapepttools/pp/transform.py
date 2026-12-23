# Data transformations


import warnings

import anndata as ad
import numpy as np
import pandas as pd

from alphapepttools._decorator import deprecated_copy
from alphapepttools._layers import get_matrix, validate_layer
from alphapepttools._logging import get_logger

logger = get_logger()


def _special_value_masks(data: np.ndarray) -> dict[str, np.ndarray]:
    """Compute one boolean mask per category of special values.

    Parameters
    ----------
    data
        Input data to check for special values.

    Returns
    -------
    Mapping from special value category (``nan``, ``zero``, ``negative``, ``inf``, ``negative_inf``) to a
    boolean mask of the same shape as `data`. Categories can overlap, e.g. ``-inf`` is both ``negative`` and
    ``negative_inf``.

    Raises
    ------
    TypeError
        If `data` is not a `numpy.ndarray`.
    """
    if not isinstance(data, np.ndarray):
        raise TypeError("Input data must be a numpy.ndarray.")

    return {
        "nan": np.isnan(data),
        "zero": data == 0,
        "negative": data < 0,
        "inf": data == np.inf,
        "negative_inf": data == -np.inf,
    }


def _detect_special_values(
    data: np.ndarray,
    verbosity: int = 0,
) -> np.ndarray:
    """Detect special values such as NaN, zero, negative, and infinite values in the data.

    This function checks for nonstandard values in the input data and returns a boolean mask indicating
    their position. Additionally, it provides a log summary for the number and kind of nonstandard values found.
    This function is useful for upfront checks of data integrity, e.g. prior to transformations or analyses like
    PCA or clustering.

    Current nonstandard values include:
    - NaN values
    - Zero values
    - Negative values
    - Positive infinity
    - Negative infinity

    If `warn` is True, log warnings for found nonstandard values.

    Parameters
    ----------
    data
        Input data to check for nonstandard values.
    verbosity
        If 1, log warnings for nonstandard values found in the data.

    Returns
    -------
    np.ndarray
        A boolean mask indicating the positions of nonstandard values in the data.
        True indicates a nonstandard value.

    Examples
    --------
    Detect special values in a data array:

    .. code-block:: python

        import numpy as np
        from alphapepttools.pp.transform import _detect_special_values

        # Create array with various special values
        data = np.array([[1.0, 0.0, -2.0], [np.nan, 5.0, np.inf], [3.0, -np.inf, 10.0]])

        # Get mask of special values
        mask = _detect_special_values(data, verbosity=0)

        # With verbosity to see counts
        mask = _detect_special_values(data, verbosity=1)
        # Logs warnings about found special values

    """
    special_values = _special_value_masks(data)

    special_values_mask = np.zeros_like(data, dtype=bool)
    for parameter, status in special_values.items():
        if np.any(status):
            if verbosity > 0:
                logger.warning(f"Found {sum(status.flatten())} {parameter} values in the data.")
            special_values_mask |= status

    return special_values_mask


# TODO: Drop with 0.7.0
def detect_special_values(
    data: np.ndarray,
    verbosity: int = 0,
) -> np.ndarray:
    """Detect special values such as NaN, zero, negative, and infinite values in the data.

    .. deprecated:: 0.6.0
        `detect_special_values` will be removed in version 0.7.0. Use
        :func:`alphapepttools.pp.drop_special_values` to replace special values in an
        :class:`anndata.AnnData` object with NaN

    Current nonstandard values include:
    - NaN values
    - Zero values
    - Negative values
    - Positive infinity
    - Negative infinity

    Parameters
    ----------
    data
        Input data to check for nonstandard values.
    verbosity
        If 1, log warnings for nonstandard values found in the data.

    Returns
    -------
    np.ndarray
        A boolean mask indicating the positions of nonstandard values in the data.
        True indicates a nonstandard value

    Raises
    ------
    TypeError
        If `data` is not a `numpy.ndarray`

    Examples
    --------
    .. code-block:: python

        import numpy as np
        import alphapepttools as apt

        data = np.array([[1.0, 0.0, -2.0], [np.nan, 5.0, np.inf], [3.0, -np.inf, 10.0]])
        mask = apt.pp.detect_special_values(data, verbosity=1)

    """
    warnings.warn(
        "`detect_special_values` is deprecated since version 0.6.0 and will be removed in version 0.7.0. "
        "Use `alphapepttools.pp.drop_special_values` to remove special values and `alphapepttools.metrics.special_values` to count special values.",
        FutureWarning,
        stacklevel=2,
    )
    return _detect_special_values(data, verbosity=verbosity)


def drop_special_values(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    inplace: bool = True,
) -> ad.AnnData | None:
    """Replace special values in a data matrix with NaN.

    Special values are values that are not valid abundance measurements:

    - NaN values
    - Zero values
    - Negative values
    - Positive infinity
    - Negative infinity

    The modified matrix is always a dense, floating point `numpy.ndarray`. Floating point matrices keep
    their precision, while integer and boolean matrices are cast to `float64` as they cannot represent NaN.
    Sparse matrices are densified, since their implicit zeros are special values themselves.

    Parameters
    ----------
    adata
        Annotated data matrix.
    layer
        Name of the layer to modify. If None (default), `adata.X` is modified.
    inplace
        If `True` (default), modifies `adata` inplace and returns `None`. If `False`, returns a modified copy
        of `adata` and leaves `adata` unchanged.

    Returns
    -------
    If `inplace=False`, a copy of `adata` in which special values in `adata.X` or `adata.layers[layer]`
    are replaced with NaN. If `inplace=True`, `None`

    Raises
    ------
    ValueError
        If `layer` is not in `adata.layers`

    Examples
    --------
    .. code-block:: python

        import anndata as ad
        import numpy as np
        import alphapepttools as apt

        adata = ad.AnnData(X=np.array([[100.0, 0.0, 10.0], [50.0, -5.0, np.inf]]))

        # Replace special values in adata.X inplace
        apt.pp.drop_special_values(adata)

        # Replace special values in a layer and return a modified copy
        adata.layers["raw"] = np.array([[1.0, -np.inf, 3.0], [4.0, 5.0, 0.0]])
        adata_clean = apt.pp.drop_special_values(adata, layer="raw", inplace=False)

    """
    validate_layer(adata, layer)

    adata = adata if inplace else adata.copy()

    data = get_matrix(adata, layer)
    special_values_mask = _detect_special_values(data)

    # Integer and boolean dtypes cannot hold NaN; floating dtypes are kept to preserve precision and memory
    target_dtype = data.dtype if np.issubdtype(data.dtype, np.floating) else np.float64
    cleaned = np.where(special_values_mask, np.nan, data).astype(target_dtype, copy=False)

    if layer is None:
        adata.X = cleaned
    else:
        adata.layers[layer] = cleaned

    return None if inplace else adata


@deprecated_copy(since="0.5.0", removed_in="0.6.0")
def nanlog(
    adata: ad.AnnData,
    base: int = 2,
    verbosity: int = 1,
    layer: str | None = None,
    *,
    inplace: bool = True,
) -> ad.AnnData | None:
    """Logarithmize a data matrix.

    Apply arbitrary base logarithm transformation to AnnData.X, replacing invalid values with np.nan.
    Similar to the underlying numpy log functions, invalid values are replaced with np.nan, but a more
    detailed summary of which values were replaced is provided.

    Current invalid values include:
        - NaN values
        - Zero values
        - Negative values
        - Positive infinity
        - Negative infinity

    Parameters
    ----------
    adata
        Input data; negatives and/or zeros are converted to np.nan
    base
        Base of the logarithm. Defaults to 2 (log2).
    verbosity
        If 1, log warnings for invalid values found in the data.
    layer
        Name of the layer to transform. If None (default), the data matrix X is used.
    inplace
        If `True` (default), modifies `adata` inplace and returns `None`. If `False`, returns a modified copy
        of `adata`.

    Returns
    -------
    Log-transformed data with invalid values replaced by np.nan.
    If `inplace=True` modifies the anndata object at layer inplace and returns None. If `inplace=False`,
    returns a modified copy.

    Examples
    --------
    Apply log transformation with different bases:

    .. code-block:: python

        import anndata as ad
        import numpy as np
        import pandas as pd
        from alphapepttools.pp.transform import nanlog

        # Create sample data with some invalid values
        adata = ad.AnnData(
            X=np.array([[100, 0, 10], [50, -5, 20], [200, 100, 30]]),
            obs=pd.DataFrame({"sample": ["S1", "S2", "S3"]}),
            var=pd.DataFrame(index=["protein1", "protein2", "protein3"]),
        )

        # Apply log2 transformation (default)
        nanlog(adata)
        # Zero and negative values are replaced with NaN

        # Apply log10 transformation on a layer
        adata.layers["raw"] = adata.X.copy()
        nanlog(adata, base=10, layer="raw")

        # With `inplace=False`, leave `adata` unchanged and return a transformed object
        adata_log = nanlog(adata, base=2, inplace=False)

    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError("Input must be a anndata.AnnData.")

    if base in {0, 1} or base < 0:
        raise ValueError("Base cannot be 0 (divide by -Inf) or 1 (divide by 0) or negative (invalid log).")

    adata = adata if inplace else adata.copy()

    def _log_func(
        x: np.ndarray | pd.DataFrame | pd.Series,
        base: float,
    ) -> np.ndarray | pd.DataFrame | pd.Series:
        """Apply logarithm transformation; for base 2 and 10 use dedicated numpy functions"""
        if base == 2:  # NOQA: PLR2004, log2 is standard jargon
            return np.log2(x)
        if base == 10:  # NOQA: PLR2004, log10 is standard jargon
            return np.log10(x)
        return np.log(x) / np.log(base)

    input_data = get_matrix(adata, layer)

    # Handle subtleties with filtering and assignment of different datatypes
    special_values_mask = _detect_special_values(input_data, verbosity)

    if layer is None:
        adata.X = _log_func(np.where(~special_values_mask, input_data, np.nan), base)
    else:
        adata.layers[layer] = _log_func(np.where(~special_values_mask, input_data, np.nan), base)

    return None if inplace else adata
