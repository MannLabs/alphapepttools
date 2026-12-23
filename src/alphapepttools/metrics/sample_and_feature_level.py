"""Summary metrics that operate on observations or features"""

import warnings

import anndata as ad
import numpy as np
import pandas as pd

from alphapepttools._layers import _resolve_axis, get_matrix, validate_layer
from alphapepttools.metrics.feature_level import METRICS_KEY, _set_nested_dict
from alphapepttools.pp.transform import _detect_special_values, _special_value_masks

SPECIAL_VALUES_KEY = "special_values"


def total_intensity(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    axis: str | int = "obs",
    features: list[str] | None = None,
    column: str = "total_intensity",
    inplace: bool = True,
) -> np.ndarray | None:
    """Calculate sum of intensity per observation or per feature.

    Parameters
    ----------
    adata
        AnnData object
    layer
        Name of the layer to compute the sum on. If None (default), the data matrix X is used.
    axis
        Axis along which to calculate the sum.

        - "obs" or 0 (default): Calculate total intensity per observation.
          Result is added to adata.obs if `inplace=True`.
        - "var" or 1: Calculate total intensity per feature.
          Result is added to adata.var if `inplace=True`.
    features
        Optional list of specific features (var_names) to include in the sum.
        If None (default), all features are used. Valid only when `axis="obs"`.
    column
        Name of the column to add. Default is "total_intensity".
    inplace
        If True (default), modifies adata inplace and adds the result to adata.obs or adata.var.
        If False, returns the calculated values without modifying adata.

    Returns
    -------
    np.ndarray | None
        If inplace is False, returns the sum values as an array.
        If inplace is True, modifies adata inplace and returns None.
    """
    axis = _resolve_axis(axis)

    validate_layer(adata, layer)

    data = get_matrix(adata, layer)

    if features is not None and axis == "obs":
        missing = set(features) - set(adata.var_names)
        if missing == set(features):
            raise ValueError("None of the specified features were found in adata.var_names")
        if missing:
            warnings.warn(f"The following features were not found in adata.var_names: {missing}")
        feature_mask = adata.var_names.isin(features)
        data = data[:, feature_mask]

    result = np.nansum(data, axis=1) if axis == "obs" else np.nansum(data, axis=0)

    if inplace:
        if axis == "obs":
            adata.obs[column] = result
        else:
            adata.var[column] = result
        return None
    return result


def number_detected(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    axis: str | int = "obs",
    column: str = "number_detected",
    inplace: bool = True,
) -> np.ndarray | None:
    """Count the number of detected features per observation or detected observations per feature.

    A value is considered detected if it is not a special value
    (NaN, zero, negative, or infinite).

    Parameters
    ----------
    adata
        AnnData object
    layer
        Name of the layer to use. If None (default), the data matrix X is used.
    axis
        Axis along which to calculate the count.

        - "obs" or 0 (default): Count detected features per observation.
          Result is added to adata.obs.
        - "var" or 1: Count detected observations per feature.
          Result is added to adata.var.
    column
        Name of the column to add. Default is "number_detected".
    inplace
        If True (default), modifies adata inplace and adds the result to adata.obs or adata.var.
        If False, returns the calculated values without modifying adata.

    Returns
    -------
    np.ndarray | None
        If inplace is False, returns the count values as an array.
        If inplace is True, modifies adata inplace and returns None.
    """
    axis = _resolve_axis(axis)

    validate_layer(adata, layer)

    data = get_matrix(adata, layer)
    special_values_mask = _detect_special_values(data, verbosity=0)

    result = np.sum(~special_values_mask, axis=1) if axis == "obs" else np.sum(~special_values_mask, axis=0)

    if inplace:
        if axis == "obs":
            adata.obs[column] = result
        else:
            adata.var[column] = result
        return None
    return result


def fraction_complete(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    axis: str | int = "obs",
    column: str = "fraction_complete",
    inplace: bool = True,
) -> np.ndarray | None:
    """Calculate the fraction of detected values per observation or per feature.

    A value is considered detected if it is not a special value
    (NaN, zero, negative, or infinite).

    Parameters
    ----------
    adata
        AnnData object
    layer
        Name of the layer to use. If None (default), the data matrix X is used.
    axis
        Axis along which to calculate the fraction.

        - "obs" or 0 (default): Calculate fraction of detected features per observation.
          Result is added to adata.obs.
        - "var" or 1: Calculate fraction of detected observations per feature.
          Result is added to adata.var.
    column
        Name of the column to add. Default is "fraction_complete".
    inplace
        If True (default), modifies adata inplace and adds the result to adata.obs or adata.var.
        If False, returns the calculated values without modifying adata.

    Returns
    -------
    np.ndarray | None
        If inplace is False, returns the fraction values as an array.
        If inplace is True, modifies adata inplace and returns None.
    """
    axis = _resolve_axis(axis)

    validate_layer(adata, layer)

    data = get_matrix(adata, layer)
    special_values_mask = _detect_special_values(data, verbosity=0)

    # Fraction of detected features per feature or observation
    sum_axis = 1 if axis == "obs" else 0
    result = np.mean(~special_values_mask, axis=sum_axis)

    if inplace:
        if axis == "obs":
            adata.obs[column] = result
        else:
            adata.var[column] = result
        return None
    return result


def special_values(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    inplace: bool = True,
) -> pd.DataFrame | None:
    """Count special values in the data matrix.

    Special values are values that are not valid abundance measurements. They are counted per category:

    - ``nan``: NaN values
    - ``zero``: Zero values
    - ``negative``: Negative values, including negative infinity
    - ``inf``: Positive infinity
    - ``negative_inf``: Negative infinity

    Parameters
    ----------
    adata
        AnnData object
    layer
        Name of the layer to use. If None (default), the data matrix X is used.
    inplace
        If True (default), adds the result to ``adata.uns["metrics"]["special_values"]``.
        If False, returns the result without modifying adata.

    Returns
    -------
    pd.DataFrame | None
        If inplace is False, returns a DataFrame indexed by special value category with a single
        column ``count``. If inplace is True, modifies adata inplace and returns None.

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

        adata = ad.AnnData(X=np.array([[100.0, 0.0, np.nan], [50.0, -5.0, np.inf]]))

        apt.metrics.special_values(adata, inplace=False)
        #               count
        # special_value
        # nan               1
        # zero              1
        # negative          1
        # inf               1
        # negative_inf      0
    """
    validate_layer(adata, layer)

    data = get_matrix(adata, layer)
    counts = {category: int(mask.sum()) for category, mask in _special_value_masks(data).items()}

    result = pd.DataFrame.from_dict(counts, orient="index", columns=pd.Index(["count"])).rename_axis(
        "special_value", axis=0
    )

    if inplace:
        adata.uns = _set_nested_dict(adata.uns, value=result, keys=[METRICS_KEY, SPECIAL_VALUES_KEY])
        return None
    return result


def calculate_qc_metrics(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
) -> None:
    """Calculate all QC metrics and add them to adata.obs.

    This function computes and adds the following metrics:
    - total_intensity: Sum of intensities per observation and per feature
    - num_features_detected: Number of detected features per observation and per feature
    - fraction_complete: Fraction of detected features per observation and per feature

    Parameters
    ----------
    adata
        AnnData object
    layer
        Name of the layer to use. If None (default), the data matrix X is used.

    Returns
    -------
    None
        Modifies adata inplace by adding the following columns to adata.obs:
        - ``adata.obs["total_sample_intensity"]``: Sum of intensities per observation
        - ``adata.obs["num_features_detected"]``: Number of detected features per observation
        - ``adata.obs["fraction_detected_features"]``: Fraction of detected features per observation
        - ``adata.var["total_feature_intensity"]``: Sum of intensities per feature across all observations
        - ``adata.var["num_samples_detected"]``: Number of samples in which the features was detected
        - ``adata.var["fraction_detected_samples"]``: Fraction of detected observations per feature (across all observations)

    """
    total_intensity(adata, layer=layer, axis="obs", column="total_sample_intensity")
    number_detected(adata, layer=layer, axis="obs", column="num_features_detected")
    fraction_complete(adata, layer=layer, axis="obs", column="fraction_detected_features")

    total_intensity(adata, layer=layer, axis="var", column="total_feature_intensity")
    number_detected(adata, layer=layer, axis="var", column="num_samples_detected")
    fraction_complete(adata, layer=layer, axis="var", column="fraction_detected_samples")
