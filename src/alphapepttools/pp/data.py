# Create and manipulate AnnData objects

import numbers
import warnings
from typing import Literal, cast

import anndata as ad
import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.api.types import is_numeric_dtype
from scverse_misc import Deprecation
from sklearn.preprocessing import RobustScaler, StandardScaler

from alphapepttools._decorator import deprecated_copy, warn_future_default
from alphapepttools._layers import _resolve_axis, get_matrix
from alphapepttools._logging import get_logger

logger = get_logger()


def _to_anndata(
    data: np.ndarray | pd.DataFrame,
) -> ad.AnnData:
    """Create an AnnData object from a data array and optional sample & feature metadata

    Parameters
    ----------
    data
        The data array, where rows correspond to samples and columns correspond to features.
        If data is a pd.DataFrame, row and column indices are used for inner join with obs and var.
        If data is a np.ndarray, obs and var are not assigned

    Returns
    -------
    AnnData object with data, obs, and var

    Examples
    --------
    .. code-block:: python

        import numpy as np
        import pandas as pd
        from alphapepttools.pp.data import _to_anndata

        # From numpy array
        data_array = np.random.randn(5, 3)
        adata = _to_anndata(data_array)
        print(adata.shape)  # (5, 3)

        # From DataFrame with labeled indices
        df = pd.DataFrame(
            np.random.randn(4, 3),
            index=["sample1", "sample2", "sample3", "sample4"],
            columns=["protein1", "protein2", "protein3"],
        )
        adata = _to_anndata(df)
        print(adata.obs.index.tolist())  # ['sample1', 'sample2', 'sample3', 'sample4']
        print(adata.var.index.tolist())  # ['protein1', 'protein2', 'protein3']

    """
    # If data is a dataframe, convert row and col indices to obs and var
    if isinstance(data, pd.DataFrame):
        adata = ad.AnnData(data.values)
        adata.obs = data.index.to_frame(name="obs")
        adata.var = data.columns.to_frame(name="var")
    elif isinstance(data, np.ndarray):
        adata = ad.AnnData(data)

    return adata


def _subset_adata(
    adata: ad.AnnData,
    index: npt.ArrayLike | pd.Index,
    *,
    axis: str | int,
    inplace: bool,
) -> ad.AnnData:
    """Subset observations or features of an AnnData object

    Parameters
    ----------
    adata
        AnnData object to subset
    index
        Boolean mask or labels along `axis` selecting the entries to keep
    axis
        "obs" or 0 to subset observations, "var" or 1 to subset features
    inplace
        If `True`, `adata` itself is subset and returned. If `False`, `adata` is left unchanged
        and a subset copy is returned

    Returns
    -------
    The subset AnnData object, which is never a view

    Raises
    ------
    ValueError
        If `axis` is not one of `{"obs", "var", 0, 1}`
    """
    axis = _resolve_axis(axis)

    if not inplace:
        # Copying only the subset avoids duplicating the full object before slicing it
        return adata[index, :].copy() if axis == "obs" else adata[:, index].copy()

    # Private anndata API (as used by scanpy): plain slicing would return a view instead of
    # modifying the passed object
    if axis == "obs":
        adata._inplace_subset_obs(index)  # noqa: SLF001
    else:
        adata._inplace_subset_var(index)  # noqa: SLF001
    return adata


def add_metadata(  # noqa: C901
    adata: ad.AnnData,
    incoming_metadata: pd.DataFrame,
    *,
    axis: str | int,
    keep_data_shape: bool = False,
    keep_existing_metadata: bool = False,
    verbose: bool = False,
    inplace: bool = True,
) -> ad.AnnData | None:
    """Add metadata to an AnnData object.

    Incoming DataFrame with metadata is added to the existing AnnData object. The axis parameter determines whether the metadata is added to observations (.obs) or features (.var). Incoming metadata must have an index that matches the corresponding axis of the AnnData object to be added.

    If axis is "obs" or 0, the incoming_metadata index is matched against the observation index (.obs.index) of the AnnData object.
    If axis is "var" or 1, the incoming_metadata index is matched against the feature index (.var.index) of the AnnData object.

    Parameters
    ----------
    adata
        AnnData object to add metadata to
    incoming_metadata
        Metadata dataframe to add. The matching entity is always the index, depending on axis it is
        matched against the index of obs (axis = "obs") or var (axis = "var")
    axis
        Axis to add metadata to.
        - "obs" or 0: Add metadata to adata.obs, matching against the observation index.
        - "var" or 1: Add metadata to adata.var, matching against the feature index.
    keep_data_shape
        If True, the incoming data is left-joined to the existing data, which may result in nan-padded
        rows in the incoming data. If False, incoming data is added via inner join, which may change the
        shape of the adata object
    keep_existing_metadata
        If True, incoming metadata is added to the existing metadata. If False, incoming metadata replaces
        existing metadata. If columns between existing and incoming metadata are synonymous, the corresponding
        incoming metadata columns are ignored.
    verbose
        If True, print additional information about the operation
    inplace
        If True (default), modifies adata inplace, adding metadata to the existing .obs or .var, depending on `axis`.
        Note that with `keep_data_shape=False` this may also shrink `adata` in place.
        If False, returns a modified copy without touching the original adata.

    Returns
    -------
    ad.AnnData | None
        If inplace is False, returns a copy of adata with the metadata added.
        If inplace is True, modifies adata inplace and returns None.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        import anndata as ad
        import pandas as pd
        from alphapepttools.pp.data import add_metadata

        # Create example AnnData
        adata = ad.AnnData(
            X=np.array([[1, 2], [5, 1], [6, 6], [9, 3]]),
            obs=pd.DataFrame({"batch": ["A", "A", "B", "B"]}, index=["sample1", "sample2", "sample3", "sample4"]),
            var=pd.DataFrame(index=["protein1", "protein2"]),
        )

        # New metadata to add
        new_metadata = pd.DataFrame(
            {"condition": ["control", "control", "treated", "treated"]},
            index=["sample1", "sample2", "sample3", "sample4"],
        )

        # Method 1: Replace existing metadata (keep_existing_metadata=False, default)
        adata1 = adata.copy()
        add_metadata(adata1, new_metadata, axis=0)
        print(adata1.obs.columns.tolist())  # ['condition'] - batch is replaced

        # Method 1 without inplace change
        adata1 = adata.copy()
        adata1_with_metadata = add_metadata(adata1, new_metadata, axis=0, inplace=False)
        print(adata1.obs.columns.tolist())  # ['batch'] - adata1 is untouched
        print(adata1_with_metadata.obs.columns.tolist())  # ['condition'] - only the copy is modified

        # Method 2: Add to existing metadata (keep_existing_metadata=True)
        adata2 = adata.copy()
        add_metadata(adata2, new_metadata, axis=0, keep_existing_metadata=True)
        print(adata2.obs.columns.tolist())  # ['batch', 'condition'] - both preserved

    """
    # Basic checks
    axis = _resolve_axis(axis)

    if not inplace:
        adata = adata.copy()

    if adata.shape == (0, 0):
        logger.info("adata is empty")
        return None if inplace else adata

    if not isinstance(incoming_metadata, pd.DataFrame) or incoming_metadata.index.nlevels > 1:
        raise TypeError("metadata must be a pd.DataFrame with single-level index.")

    if any(incoming_metadata.index.duplicated()):
        raise ValueError("Duplicated metadata indices are not supported.")

    _raise_nonoverlapping_indices(
        data=pd.DataFrame(index=adata.obs_names, columns=adata.var_names), metadata=incoming_metadata, axis=axis
    )

    # set join type
    join = "left" if keep_data_shape else "inner"

    ### Emulate join on AnnData level without copying
    # 1. Subset the AnnData object for inner join
    if join == "inner":
        existing_fields = adata.obs.index if axis == "obs" else adata.var.index
        shared_fields = existing_fields.intersection(incoming_metadata.index)

        if not existing_fields.equals(shared_fields):
            warnings.warn(
                f"pp.add_metadata(): Dropping {len(existing_fields) - len(shared_fields)} of {len(existing_fields)} "
                f"entries from adata.{axis} that are missing in incoming metadata. "
                "Set keep_data_shape=True to keep them.",
                stacklevel=2,
            )
            # `adata` is already a copy if `inplace=False`
            _subset_adata(adata, shared_fields, axis=axis, inplace=True)

    # Handle alignment of incoming and existing metadata
    if keep_existing_metadata:
        existing_metadata = cast("pd.DataFrame", adata.obs if axis == "obs" else adata.var)

        # if existing metadata should be kept and new metadata contains synonymous fields to existing metadata, drop incoming fields
        incoming_metadata = _handle_overlapping_columns(metadata=incoming_metadata, _inplace_metadata=existing_metadata)

        # join new to existing metadata to have one unified incoming metadata DataFrame
        if verbose:
            logger.info(f"pp.add_metadata(): Join incoming to existing metadata via {join} join on axis  {axis}.")

        incoming_metadata = existing_metadata.join(incoming_metadata, how=join)

    # 2. Align the new metadata to obs or var of the AnnData object
    existing_index = adata.obs.index if axis == "obs" else adata.var.index
    incoming_metadata = incoming_metadata.reindex(existing_index)

    # 3. assign the new metadata to the adata object's obs or var attribute
    # Defensive: after the reindex in step 2, indices are guaranteed to match. This raise
    # exists to make that invariant explicit to readers — unreachable, hence pragma.
    if not existing_index.equals(incoming_metadata.index):
        raise ValueError("Index mismatch between data and metadata.")  # pragma: no cover

    if axis == "obs":
        adata.obs = incoming_metadata
    else:
        adata.var = incoming_metadata

    return None if inplace else adata


def _filter_by_dict(
    data: pd.DataFrame,
    filter_dict: dict,
    logic: str = "and",
) -> pd.Series:
    """Core filtering function to operate on metadata

    Versatile filtering for pd.DataFrames, where different filtering logic
    can be applied: The filter_dict contains keys, which are column names,
    and values, which can be either strings, lists or tuples (see below).
    The 'logic' parameter determines whether multiple filters operate on
    an 'and' or 'or' basis. Returns indices of samples that match the filter
    conditions.

    Parameters
    ----------
    data
        Dataframe to filter. Columns must match with filter_dict keys
    filter_dict
        Dictionary with column names as keys and filter values as values.
        Values can be either string, list or tuple. For strings, exact matches
        are performed. For lists, matches are performed on any element in the
        list. Tuples specify value ranges and must consist of numeric values,
        where 'None' is interpreted as an open end. Ranges are inclusive on
        the lower end and exclusive on the upper end to prevent double counting
        with adjacent filters
    logic
        Filtering logic to apply in case of multiple filters. Default to 'and'.
        Can be 'and' or 'or'

    Returns
    -------
    Boolean mask to filter the dataframe

    """
    # data must have unique indices
    if any(data.index.duplicated()):
        raise ValueError("pp.filter_by_dict(): Duplicated indices in data, reassigning index.")

    if not filter_dict:
        return pd.Series(True, index=data.index)  # noqa: FBT003

    _verify_filter_dict(filter_dict, data)

    filter_masks = []
    for k, v in filter_dict.items():
        feature = data[k] if k != "index" else data.index
        # TODO: add function evaluation here if v is a callable, so that users can pass things like np.isnan or lambdas
        if isinstance(v, str | numbers.Number):
            current_mask = feature == v
        elif isinstance(v, list):
            current_mask = feature.isin(v)
        elif isinstance(v, tuple):
            current_mask = _tuple_based_filter(feature, v)

        filter_masks.append(current_mask)

    # if 'and', all masks must be True to keep a row
    # if 'or', at least one mask must be True to keep a row
    if logic == "and":
        merged_filter_mask = np.all(filter_masks, axis=0)
    elif logic == "or":
        merged_filter_mask = np.any(filter_masks, axis=0)
    else:
        raise ValueError(f"Supported logics are `and` and `or`, passed {logic}")

    return pd.Series(merged_filter_mask, index=data.index)


def _tuple_based_filter(
    feature: pd.Series | pd.Index,
    input_tuple: tuple,
) -> pd.Series:
    """Tuple-based filtering of numeric features

    Parameters
    ----------
    feature
        Series to filter, must be numeric
    input_tuple
        Tuple of (lower, upper) bounds for filtering. None values are treated as open bounds

    Returns
    -------
    Boolean mask for filtering

    """
    errors = []
    if not is_numeric_dtype(feature):
        errors.append("Tuple-based filtering only works on numeric features.")
    if len(input_tuple) != 2:  # noqa: PLR2004
        errors.append("Tuple-based filtering requires a tuple of length 2.")
    if not all(isinstance(x, numbers.Number) or x is None for x in input_tuple):
        errors.append("Tuple-based filtering requires numeric values or None.")

    if errors:
        raise ValueError("Errors found in tuple-based filtering:\n" + "\n".join(errors))

    lower, upper = input_tuple
    if lower is not None and upper is not None:
        current_mask = (feature >= lower) & (feature < upper)
    elif lower is not None:
        current_mask = feature >= lower
    elif upper is not None:
        current_mask = feature < upper
    else:
        # feature is a Series for normal columns but a pd.Index for the "index" key; the
        # latter has no `.index`, so derive the alignment index from the feature itself.
        alignment_index = feature.index if isinstance(feature, pd.Series) else feature
        current_mask = pd.Series(True, index=alignment_index)  # noqa: FBT003

    return current_mask


def _verify_filter_dict(
    filter_dict: dict,
    data: pd.DataFrame,
) -> None:
    """Validate filter dictionary against data

    Parameters
    ----------
    filter_dict
        Dictionary with column names as keys and filter values as values
    data
        DataFrame to validate filter_dict against

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If filter_dict contains invalid keys or values

    """
    errors = []
    for k, v in filter_dict.items():
        if not isinstance(k, str):
            errors.append(f"Filter keys must be string, not {type(k).__name__}.")
        if k not in data.columns and k != "index":
            errors.append(f"Filter key '{k}' is not 'index' and also not found in data columns.")
        if not isinstance(v, str | numbers.Number | list | tuple):
            errors.append(f"Filter values must be of type str, number, list or tuple, not {type(v)}.")

    if errors:
        raise ValueError("Errors found in filter_dict:\n" + "\n".join(errors))


@warn_future_default("inplace", Deprecation("0.6.0", "It will change to `True` in version 0.7.0."))
def filter_by_metadata(
    adata: ad.AnnData,
    filter_dict: dict,
    axis: int,
    logic: str = "and",
    action: str = "keep",
    *,
    inplace: bool = False,
) -> ad.AnnData | None:
    """Filter based on metadata

    Filter or drop rows/columns from an adata object based on filter conditions
    specified in a filter_dict. The filter_dict contains keys, which are column
    names, and values, which can be either strings, lists or tuples. The 'logic'
    parameter determines whether multiple filters operate on an 'and' or 'or'
    basis.

    Parameters
    ----------
    adata
        AnnData object to filter
    filter_dict
        Dictionary with column names as keys and filter values as values.
        Values can be either string, list or tuple. For strings, exact matches
        are performed. For lists, matches are performed on any element in the
        list. Tuples specify value ranges and must consist of numeric values,
        where 'None' is interpreted as an open end. Ranges are inclusive on
        the lower end and exclusive on the upper end to prevent double counting
        with adjacent filters
    axis
        Axis to filter on. 0 for obs and 1 for var
    logic
        Filtering logic to apply in case of multiple filters. Default to 'and'.
        Can be 'and' or 'or'
    action
        If "keep", extract rows/columns that match the filter conditions.
        If "drop", extract rows/columns outside the filter conditions.
        Default to "keep"
    inplace
        If `True`, subsets `adata` inplace and returns `None`. If `False`, returns a filtered copy
        of `adata` and leaves `adata` unchanged.

        .. versionchanged:: 0.7.0
            The default will change to `True`.

    Returns
    -------
    If `inplace=True`, `None`. If `inplace=False`, a filtered copy of `adata`

    Examples
    --------
    .. code-block:: python

        import numpy as np
        import pandas as pd
        import anndata as ad
        import alphapepttools as at

        # Create test data
        X = pd.DataFrame({f"gene_{i}": np.random.randn(6) for i in range(5)}, index=[f"cell_{i}" for i in range(6)])

        sample_metadata = pd.DataFrame(
            {"column1": ["A", "B", "C", "D", "E", "F"], "column2": [50, 200, 50, 200, 50, 200]},
            index=[f"cell_{i}" for i in range(6)],
        )

        test_adata = ad.AnnData(X, obs=sample_metadata)

        # Filter: keep cells with column1 in ["A", "B", "C"] OR column2 between 20-100
        adata_filtered = at.pp.filter_by_metadata(
            test_adata,
            {"column1": ["A", "B", "C"], "column2": (20, 100)},
            axis=0,
            logic="or",
            action="keep",
            inplace=False,
        )
        print(adata_filtered.shape)  # (4, 5) - cells 0,1,2,4 match the criteria

    """
    if axis not in (0, 1):
        raise ValueError("Invalid 'axis' parameter, must be 0 or 1.")

    metadata_to_filter = cast("pd.DataFrame", adata.obs if axis == 0 else adata.var)
    filter_mask = _filter_by_dict(metadata_to_filter, filter_dict, logic)

    if action == "drop":
        filter_mask = ~filter_mask

    adata = _subset_adata(adata, filter_mask, axis=axis, inplace=inplace)
    return None if inplace else adata


def _raise_nonoverlapping_indices(
    data: pd.DataFrame,
    metadata: pd.DataFrame,
    axis: str,
) -> None:
    """Check if any fields overlap between two dataframes on respective axes.

    Parameters
    ----------
    data
        DataFrame to check.
    metadata
        Metadata DataFrame to check against.
    axis
        Axis to check ("obs" for rows, "var" for columns), as returned by `_resolve_axis`.
    """
    if axis == "obs":
        shared_idx_len = len(data.index.intersection(metadata.index))
    else:
        shared_idx_len = len(data.columns.intersection(metadata.index))

    if shared_idx_len == 0:
        raise ValueError(f"No matching fields found between data and metadata (axis = {axis}).")


# TODO: Refactor to handle indices with suffixes
def _handle_overlapping_columns(
    metadata: pd.DataFrame,
    _inplace_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Drop overlapping fields from incoming metadata to avoid name collisions.

    Parameters
    ----------
    metadata
        Incoming metadata DataFrame.
    _inplace_metadata
        Existing metadata DataFrame to check against.

    Returns
    -------
    pd.DataFrame
        Metadata with overlapping columns removed.
    """
    overlapping_fields = metadata.columns.intersection(_inplace_metadata.columns)
    if not overlapping_fields.size:
        return metadata
    warnings.warn(
        f"pp.add_metadata(): Synonymous fields, dropping {overlapping_fields.to_list()} from incoming metadata."
    )
    return metadata.drop(
        overlapping_fields,
        axis=1,
        errors="ignore",
    )


def data_column_to_array(
    data: pd.DataFrame | ad.AnnData,
    column: str | None,
) -> np.ndarray:
    """Get a column from a DataFrame or an AnnData object.

    Parameters
    ----------
    data
        Data to extract the column from.
    column : str | None
        Column to extract. If None, the index is returned. If data is of type ad.AnnData, the hierarchy to match fields is
        - var_names first
        - obs columns
        - var columns
        If the column is not found in either, a ValueError is raised.

    Returns
    -------
    np.ndarray
        The column data as a numpy array

    Examples
    --------
    Extract from DataFrame:

    .. code-block:: python

        import pandas as pd
        import numpy as np
        from alphapepttools.pp.data import data_column_to_array

        df = pd.DataFrame({"intensity": [100, 200, 150], "protein_id": ["P1", "P2", "P3"]})
        arr = data_column_to_array(df, "intensity")
        print(arr)  # [100 200 150]

    Extract from AnnData:

    .. code-block:: python

        import anndata as ad
        import pandas as pd
        import numpy as np
        from alphapepttools.pp.data import data_column_to_array

        adata = ad.AnnData(
            X=np.array([[1, 2], [3, 4], [5, 6]]),
            obs=pd.DataFrame({"batch": ["A", "A", "B"]}),
            var=pd.DataFrame(index=["protein1", "protein2"]),
        )
        # Get feature data from X
        arr = data_column_to_array(adata, "protein1")
        print(arr)  # [1 3 5]

        # Get metadata from obs
        arr = data_column_to_array(adata, "batch")
        print(arr)  # ['A' 'A' 'B']

    """
    if column is None:
        return data_index_to_array(data=data, dim_space="obs")

    if isinstance(data, pd.DataFrame):
        if column not in data.columns:
            raise ValueError(f"Column {column} not found in DataFrame.")

        return data[column].to_numpy()

    if isinstance(data, ad.AnnData):
        if column in data.var_names:
            col_idx = data.var_names.get_loc(column)
            return data.X[:, col_idx].flatten()

        if column in data.obs.columns:
            return data.obs[column].to_numpy()

        if column in data.var.columns:
            return data.var[column].to_numpy()

        raise ValueError(
            f"Column {column} not found in AnnData object (checked var_names and obs.columns and var.columns)."
        )

    raise TypeError(f"Expected pd.DataFrame or ad.AnnData, got {type(data)}")


def data_index_to_array(
    data: pd.DataFrame | ad.AnnData,
    dim_space: str = "obs",
) -> np.ndarray:
    """Get indices from a DataFrame or an AnnData object

    Parameters
    ----------
    data : pd.DataFrame | ad.AnnData
        Data to extract indices from.
    dim_space : str, optional
        Dimension space to extract indices from. Either "obs" for observation/row indices
        or "var" for variable/column indices. By default "obs".

    Returns
    -------
    np.ndarray
        The indices as a numpy array

    Raises
    ------
    ValueError
        If dim_space is not "obs" or "var"
    TypeError
        If data is not a DataFrame or AnnData object

    Examples
    --------
    >>> import pandas as pd
    >>> import anndata as ad
    >>> import numpy as np
    >>>
    >>> # DataFrame example
    >>> df = pd.DataFrame({"A": [1, 2, 3]}, index=["row1", "row2", "row3"])
    >>> data_index_to_array(df, "obs")
    array(['row1', 'row2', 'row3'], dtype=object)
    >>> data_index_to_array(df, "var")
    array(['A'], dtype=object)
    >>>
    >>> # AnnData example
    >>> adata = ad.AnnData(np.random.rand(3, 2))
    >>> adata.obs_names = ["cell1", "cell2", "cell3"]
    >>> adata.var_names = ["gene1", "gene2"]
    >>> data_index_to_array(adata, "obs")
    array(['cell1', 'cell2', 'cell3'], dtype=object)
    >>> data_index_to_array(adata, "var")
    array(['gene1', 'gene2'], dtype=object)
    """
    if dim_space not in ["obs", "var"]:
        raise ValueError(f"dim_space must be 'obs' or 'var', got '{dim_space}'")

    if isinstance(data, pd.DataFrame):
        if dim_space == "obs":
            return data.index.to_numpy()
        # dim_space == "var"
        return data.columns.to_numpy()

    if isinstance(data, ad.AnnData):
        if dim_space == "obs":
            return data.obs_names.to_numpy()
        # dim_space == "var"
        return data.var_names.to_numpy()

    raise TypeError(f"Expected pd.DataFrame or ad.AnnData, got {type(data)}")


def _tolist(
    obj: str | int | list,
) -> list:
    return obj if isinstance(obj, list) else [obj]


def subset_data(
    data: pd.DataFrame | ad.AnnData,
    idxs: pd.Index | list[int],
) -> pd.DataFrame | ad.AnnData:
    """Subset data based on indices

    filtering data based on provided indices, handle both pd.DataFrame and AnnData objects.
    The returned object is a copy of the input data with only the specified indices.

    Parameters
    ----------
    data : pd.DataFrame | ad.AnnData
        Data to subset.
    idxs : pd.Index | list[int]
        Indices to subset the data.

    Returns
    -------
    pd.DataFrame | ad.AnnData
        Subsetted data.

    """
    if isinstance(data, pd.DataFrame):
        return data.iloc[idxs].copy()
    # AnnData
    return data[idxs].copy()


def coerce_to_dataframe(
    data: pd.DataFrame | ad.AnnData,
) -> pd.DataFrame:
    """Coerce data to a DataFrame

    If data is already a DataFrame, it is returned as is. If data is an AnnData object, the default .to_df() method is used to convert the X matrix to a DataFrame with obs index and var names as columns.

    Parameters
    ----------
    data : pd.DataFrame | ad.AnnData
        Data to coerce.

    Returns
    -------
    pd.DataFrame
        Coerced DataFrame.

    """
    if isinstance(data, pd.DataFrame):
        return data
    # AnnData case: convert X to DataFrame with obs index and var names as columns
    return pd.concat([data.to_df(), data.obs], axis=1)


def data_columns_to_df(
    data: ad.AnnData | pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Extract selected columns from AnnData or DataFrame

    Adapter function for matplotlib plotting that extracts columns from either
    AnnData's X matrix/obs or from a DataFrame. Validates there are no duplicates
    when extracting from AnnData.

    Parameters
    ----------
    data
        Input data object (AnnData or DataFrame)
    columns
        Column names to extract. If `None`, returns all columns (DataFrame)
        or all columns in X (AnnData)

    Returns
    -------
    :class:`pandas.DataFrame`
        DataFrame containing the selected columns

    Examples
    --------
    Extract from DataFrame:

    .. code-block:: python

        df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
        result = data_columns_to_df(df, columns=["A"])

    Extract from AnnData (searches both X and obs):

    .. code-block:: python

        # Get protein intensities from X and sample metadata from obs
        df = data_columns_to_df(adata, columns=["Protein1", "sample_type"])

    Use in plotting:

    .. code-block:: python

        # Prepare data for violin plot
        df = data_columns_to_df(adata, columns=["group", "intensity"])
        ax.violinplot(df.groupby("group")["intensity"].apply(list))
    """
    # Prevent double extraction of the same column
    if columns is not None:
        columns = pd.Series(columns).drop_duplicates().tolist()

    if isinstance(data, pd.DataFrame):
        columns = columns or data.columns.tolist()
        try:
            dataset = data[columns]
        except KeyError as e:
            raise KeyError(f"Columns {columns} not found in dataframe.") from e

    elif isinstance(data, ad.AnnData):
        if columns is None:
            dataset = data.to_df()
        else:
            # Partition columns by source
            x_cols = [col for col in columns if col in data.var_names]
            obs_cols = [col for col in columns if col in data.obs.columns]

            # Check for duplicate columns across sources
            duplicates = set(x_cols) & set(obs_cols)
            if duplicates:
                raise KeyError(
                    f"Columns {duplicates} found in both AnnData X and obs. Please ensure unique column names."
                )

            # Check for missing columns
            missing_cols = set(columns) - set(x_cols) - set(obs_cols)
            if missing_cols:
                raise KeyError(f"Columns {missing_cols} not found in AnnData X or obs.")

            # Build dataset from available sources
            parts = []
            if x_cols:
                parts.append(data.to_df()[x_cols])
            if obs_cols:
                parts.append(data.obs[obs_cols])

            dataset = pd.concat(parts, axis=1) if len(parts) > 1 else parts[0]

    else:
        raise TypeError(f"Expected pd.DataFrame or ad.AnnData, got {type(data)}")

    return cast("pd.DataFrame", dataset)


@deprecated_copy(since="0.5.0", removed_in="0.6.0")
def scale_and_center(
    adata: ad.AnnData,
    scaler: Literal["standard", "robust"] = "standard",
    layer: str | None = None,
    *,
    center: bool = True,
    scale: bool = True,
    inplace: bool = True,
) -> ad.AnnData | None:
    """Scale and center features

    Parameters
    ----------
    adata
        AnnData object with data to scale.
    scaler
        Sklearn scaler to use. Available scalers are

        - `standard`: Mean centering and scaling by standard deviation
        - `robust`: Median centering and scaling by interquartile range.

    layer
        Name of the layer to scale. If None (default), the data matrix X is used.
    center
        Whether to center the feature distribution at zero.
        If `True`:

        - `standard`: Mean-centering of the feature distribution.
        - `robust`: Median-centering of the feature distribution.

        Not applied if set to `False`.
    scale
        Whether to scale the feature distribution.
        If `True`:

        - `standard`: Divides the feature distribution by its standard deviation to unit variance.
        - `robust`: Divides the feature distribution by its interquartile range, i.e. range between quantile (0.25, 0.75).

        Not applied if set to `False`.
    inplace
        If `True` (default), modifies `adata` inplace and returns `None`. If `False`, returns a modified copy
        of `adata`.

    Returns
    -------
    If `inplace=True` modifies the anndata object at layer inplace and returns None.
    If `inplace=False`, returns a modified copy.

    Examples
    --------
    Apply standard scaling to data:

    .. code-block:: python

        import anndata as ad
        import pandas as pd
        import numpy as np
        import alphapepttools as apt

        adata = ad.AnnData(
            X=np.array([[1, 10], [2, 20], [3, 30], [4, 40]]),
            obs=pd.DataFrame({"sample": ["S1", "S2", "S3", "S4"]}),
            var=pd.DataFrame(index=["protein1", "protein2"]),
        )

        # Standard scaling (in-place)
        apt.pp.scale_and_center(adata, scaler="standard")

        # Robust scaling on a specific layer
        adata.layers["processed"] = adata.X.copy()
        apt.pp.scale_and_center(adata, scaler="robust", layer="processed")

    You can selectively center or scale the layer:

    .. code-block:: python

        # Only apply median centering
        apt.pp.scale_and_center(adata, scaler="robust", center=True, scale=False)

        # Only scale, do not center
        apt.pp.scale_and_center(adata, scaler="standard", center=False, scale=True)

    See Also
    --------
    :class:`sklearn.preprocessing.StandardScaler`
    :class:`sklearn.preprocessing.RobustScaler`

    """
    if not (center or scale):
        raise ValueError(
            "Setting `center=False` and `scale=False` leaves data unchanged. Set at least one argument to `True`"
        )
    adata = adata if inplace else adata.copy()
    logger.info(f"pp.scale_and_center(): Scaling data with {scaler} scaler.")

    if scaler == "standard":
        scaler = StandardScaler(with_mean=center, with_std=scale)
    elif scaler == "robust":
        interquantile_range = (25.0, 75.0)
        scaler = RobustScaler(with_centering=center, with_scaling=scale, quantile_range=interquantile_range)
    else:
        raise NotImplementedError(f"Scaler {scaler} not implemented.")

    input_data = get_matrix(adata, layer)
    result = scaler.fit_transform(input_data)
    if layer is None:
        adata.X = result
    else:
        adata.layers[layer] = result

    return None if inplace else adata


# TODO: Abstract class for validation of AnnData objects?
def _validate_adata_for_completeness_filter(
    adata: ad.AnnData,
    action: str,
    var_colname: str,
) -> None:
    """Validate AnnData object for data completeness filtering.

    Checks that the AnnData object meets requirements for completeness filtering:
    - Object is an actual AnnData instance
    - Contains at least one feature (column)
    - Data matrix X contains numeric values only
    - No duplicated indices in obs
    - Action parameter is either 'flag' or 'drop'
    - Warns if var_colname already exists when action is 'flag'

    Parameters
    ----------
    adata
        AnnData object to validate.
    action
        Action to perform ('flag' or 'drop').
    var_colname
        Name of the column in var to flag features.

    Raises
    ------
    TypeError
        If adata is not an AnnData object or X is not numeric.
    ValueError
        If adata has no features, has duplicated indices, or action is invalid.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError("adata must be an AnnData object.")

    if adata.shape[1] == 0:
        raise ValueError("adata has no features (columns).")

    if not is_numeric_dtype(adata.X):
        raise ValueError("adata.X must be numeric.")

    if any(adata.obs.index.duplicated()):
        raise ValueError("pp.filter_data_completeness(): Duplicated indices in obs")

    if action not in ["flag", "drop"]:
        raise ValueError("pp.filter_data_completeness(): action must be 'flag' or 'drop'.")

    if var_colname in adata.var.columns and action == "flag":
        logger.info(
            f"pp.filter_data_completeness(): `adata.var` column '{var_colname}' already exists, will overwrite."
        )


def _resolve_max_missing(
    max_missing_fraction: float | None,
    max_missing_count: int | None,
) -> tuple[float | int, bool]:
    """Validate the missingness thresholds and resolve them into a single threshold.

    Exactly one of the two thresholds must be provided. The interpretation of the
    threshold is determined by *which* argument was passed, never by the runtime type
    of the value.

    Parameters
    ----------
    max_missing_fraction
        Maximum fraction of missing values allowed, in the interval [0.0, 1.0].
    max_missing_count
        Maximum absolute number of missing values allowed.

    Returns
    -------
    tuple[float | int, bool]
        The resolved threshold and whether it is an absolute count (`True`) or a
        fraction (`False`).

    Raises
    ------
    ValueError
        If not exactly one threshold is provided, or if a threshold is out of range.
    """
    exactly_one_error = "Exactly one of `max_missing_fraction` or `max_missing_count` must be provided."

    # Branch on each argument separately (rather than on a precomputed `is_count_mode` flag) so
    # that the non-None-ness of the threshold in use is visible to the type checker.
    if max_missing_fraction is not None and max_missing_count is not None:
        raise ValueError(exactly_one_error)

    if max_missing_count is not None:
        if max_missing_count < 0:
            raise ValueError("`max_missing_count` must be non-negative.")
        return int(max_missing_count), True

    if max_missing_fraction is None:
        raise ValueError(exactly_one_error)
    if max_missing_fraction < 0 or max_missing_fraction > 1:
        raise ValueError("`max_missing_fraction` must be between 0 and 1.")
    return float(max_missing_fraction), False


def _reject_unexpected_kwargs(kwargs: dict) -> None:
    """Raise a helpful error for the removed `max_missing` argument, or any other stray kwarg.

    `max_missing` was split into `max_missing_fraction` and `max_missing_count`. Without this
    check a stale `max_missing=...` call would fail with the unrelated "exactly one threshold"
    error, which does not hint at what to change.
    """
    if "max_missing" in kwargs:
        raise TypeError(
            "`max_missing` has been replaced by `max_missing_fraction` and `max_missing_count`. "
            "Use `max_missing_fraction=<float in [0.0, 1.0]>` to keep the previous behaviour, or "
            "`max_missing_count=<int>` to filter by an absolute number of missing values instead."
        )

    if kwargs:
        raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(kwargs))}.")


def _count_or_fraction_missing(
    x: np.ndarray,
    *,
    is_count_mode: bool,
) -> np.ndarray:
    """Per-feature missing values, as an absolute count (count_mode) or as a fraction."""
    nan = np.isnan(x)
    return nan.sum(axis=0) if is_count_mode else nan.mean(axis=0)


@warn_future_default("inplace", Deprecation("0.6.0", "It will change to `True` in version 0.7.0."))
def filter_data_completeness(
    adata: ad.AnnData,
    max_missing_fraction: float | None = None,
    max_missing_count: int | None = None,
    group_column: str | None = None,
    groups: list[str] | None = None,
    keep_strategy: Literal["any", "all"] = "all",
    action: Literal["flag", "drop"] = "flag",
    var_colname: str = "passed_threshold_missing_values",
    *,
    inplace: bool | None = None,
    **kwargs,
) -> ad.AnnData | None:
    """Filter features based on missing values.

    The missingness threshold is given either as a fraction (`max_missing_fraction`) or as an
    absolute number of missing values (`max_missing_count`). Exactly one of the two must be
    provided.

    Operates globally, or per-group when `group_column` is set.

    Under group-wise filtering the threshold is evaluated within each group, not across
    the whole dataset. For `max_missing_count` this means the same absolute count
    corresponds to different completeness levels in groups of different size - e.g.
    `max_missing_count=1` allows 1 of 3 missing in a three-sample group and 1 of 20 in a
    twenty-sample group. Use `max_missing_fraction` if you want a size-independent
    criterion.

    Parameters
    ----------
    adata
        AnnData object
    max_missing_fraction
        Maximum fraction of missing values allowed to pass, in the interval [0.0, 1.0].
        Features with a fraction of missing values greater than (`>`) `max_missing_fraction` are filtered out.
        Mutually exclusive with `max_missing_count`; exactly one of the two must be provided.
    max_missing_count
        Maximum absolute number of missing values allowed to pass.
        Features with more than (`>`) `max_missing_count` missing values are filtered out.
        Mutually exclusive with `max_missing_fraction`; exactly one of the two must be provided.
    group_column
        Column name in `adata.obs` defining groups for group-wise filtering.
        If `None` (default), computes missingness across all samples.
        If specified, computes statistics separately for each group.
        This is useful to retain features that are exclusive to a specific sample group.
    groups
        List of levels of the group_column to consider in filtering. E.g. if the column has the levels
        `['A', 'B', 'C']`, and `groups = ['A', 'B']`, only missingness of features in these
        groups is considered. If `None`, all groups are considered.
        Silently ignored if `group_column` is `None`.
    keep_strategy
        Only relevant for groupwise filtering: it decides how the per-group results are combined.
        Silently ignored if `group_column` is `None`, since there is only one result to combine.
        - `all` : keep a feature only if it passes in every group.
        - `any` : keep a feature if it passes the threshold in at least one group.
    action
        Action to perform. Can be `flag` (default) or `drop`. If `flag`, a boolean column in `adata.var`
        is added to indicate whether the feature passed the missingness threshold. If `drop`,
        features that do not pass the threshold are dropped from the AnnData object.
    var_colname
        Name of the `adata.var` boolean column to add if action is `flag`.
    inplace
        If `True`, modifies `adata` inplace and returns `None`. If `False`, returns a modified copy
        of `adata` and leaves `adata` unchanged. If `None` (default), `flag` adds the column to `adata`
        and returns `adata`, whereas `drop` leaves `adata` unchanged and returns a filtered copy.

        .. versionchanged:: 0.7.0
            The default will change to `True`.

    Returns
    -------
    If `inplace=True`, `None`. Otherwise, an AnnData object with either a new `adata.var` column added
    (if `flag`) or filtered features (if `drop`)

    Raises
    ------
    TypeError
        If `adata` is not an AnnData object.
    ValueError
        If not exactly one of `max_missing_fraction` / `max_missing_count` is provided, if a
        threshold is out of range, if `keep_strategy` or `action` is invalid, if `adata` has no
        features, non-numeric values in `X` or duplicated indices in `obs`.
    KeyError
        If a requested group is not present in `group_column`.

    Examples
    --------
    Flag features with too many missing values:

    .. code-block:: python

        import anndata as ad
        import pandas as pd
        import numpy as np
        import alphapepttools as apt

        # Create data with missing values
        X = np.array(
            [[1.0, np.nan, 3.0, 4.0], [2.0, np.nan, 6.0, 8.0], [3.0, 5.0, np.nan, 12.0], [4.0, 6.0, 9.0, 16.0]]
        )
        adata = ad.AnnData(
            X=X,
            obs=pd.DataFrame({"group": ["A", "A", "B", "B"]}),
            var=pd.DataFrame(index=["prot1", "prot2", "prot3", "prot4"]),
        )

        # Missing values per feature: prot1=0, prot2=2, prot3=1, prot4=0 (out of 4 samples)

        # Mark which features have <=30% missing values in `adata.var`, without dropping any:
        # prot2 (50% missing) is marked False, the rest True
        adata = apt.pp.filter_data_completeness(adata, max_missing_fraction=0.3, action="flag", inplace=False)

        # Drop features with more than 1 missing value: removes prot2
        adata = apt.pp.filter_data_completeness(adata, max_missing_count=1, action="drop", inplace=False)

        # Consider missingness in group B only: removes prot3, which is missing in 1 of the 2
        # group-B samples (50%) even though it is only 25% missing overall
        adata = apt.pp.filter_data_completeness(
            adata, max_missing_fraction=0.3, group_column="group", groups=["B"], action="drop", inplace=False
        )

    Groupwise filtering — `keep_strategy` controls how per-group results are combined:

    .. code-block:: python

        # No grouping: keep features with ≤50% missingness across the whole study
        apt.pp.filter_data_completeness(adata, max_missing_fraction=0.5, inplace=True)

        # Logical AND (default): keep features with ≤50% missingness in *every* condition.
        # A feature with 5/5 missing in condition A and 0/995 missing in condition B is removed
        # despite being 99.5% complete overall.
        apt.pp.filter_data_completeness(
            adata, max_missing_fraction=0.5, group_column="condition", keep_strategy="all", inplace=True
        )

        # Logical OR: keep features with ≤50% missingness in *at least one* condition.
        # Retains condition-specific features, which are often the most interesting
        # candidates in clinical studies.
        apt.pp.filter_data_completeness(
            adata, max_missing_fraction=0.5, group_column="condition", keep_strategy="any", inplace=True
        )
    """
    # Checked first so that a stale `max_missing=...` call gets the migration hint rather than
    # the unrelated "exactly one threshold" error below.
    _reject_unexpected_kwargs(kwargs)

    # Funnel both thresholds into a single variable for downstream processing. The argument
    # that was passed - not the type of its value - decides how the threshold is interpreted.
    max_missing, is_count_mode = _resolve_max_missing(max_missing_fraction, max_missing_count)

    if keep_strategy not in ("all", "any"):
        raise ValueError(f"Supported keep_strategies are `all` and `any`, passed {keep_strategy}")

    _validate_adata_for_completeness_filter(adata, action, var_colname)

    x = get_matrix(adata)

    if group_column is None:
        keep_mask = _count_or_fraction_missing(x, is_count_mode=is_count_mode) <= max_missing
    else:
        available_groups = adata.obs.groupby(group_column, observed=True, dropna=True).indices

        selected_groups = groups or list(available_groups.keys())
        if not set(selected_groups).issubset(set(available_groups.keys())):
            raise ValueError(f"Some groups in {groups} not found in '{group_column}'.")

        keep_mask = np.full(shape=(len(selected_groups), adata.n_vars), fill_value=True, dtype=bool)

        for group_nr, group in enumerate(selected_groups):
            group_indices = available_groups[group]
            keep_mask[group_nr, :] = (
                _count_or_fraction_missing(x[group_indices, :], is_count_mode=is_count_mode) <= max_missing
            )

        # Aggregate to decision
        # - any: Any group passes
        # - all: All groups pass
        keep_mask = keep_mask.any(axis=0) if keep_strategy == "any" else keep_mask.all(axis=0)

    # depending on action, either flag or drop features
    if action == "drop":
        adata = _subset_adata(adata, keep_mask, axis=1, inplace=bool(inplace))
    else:
        # Unlike `drop`, `flag` modifies the passed object by default (`inplace=None`)
        adata = adata.copy() if inplace is False else adata
        adata.var[var_colname] = keep_mask

    n_dropped = (~keep_mask).sum()
    threshold_desc = f"{max_missing} missing values" if is_count_mode else f"{max_missing:.2f} missing fraction"
    logger.info(
        f"pp.filter_data_completeness(): {action} {n_dropped} / {keep_mask.size} features with >{threshold_desc}."
    )
    return None if inplace else adata
