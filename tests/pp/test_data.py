import warnings
from collections.abc import Callable

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from anndata.tests.helpers import assert_adata_equal

import alphapepttools as apt
from alphapepttools.pp.data import (
    _count_or_fraction_missing,
    _filter_by_dict,
    _handle_overlapping_columns,
    _resolve_max_missing,
    _to_anndata,
    _tolist,
    _tuple_based_filter,
    _validate_adata_for_completeness_filter,
    _verify_filter_dict,
    coerce_to_dataframe,
    data_column_to_array,
    data_columns_to_df,
    data_index_to_array,
    subset_data,
)


# example data
@pytest.fixture
def example_data():
    def make_dummy_data():
        X = pd.DataFrame(
            {
                "A": [1, 2, 3],
                "B": [4, 5, 6],
                "C": [7, 8, 9],
            }
        )
        X.index = ["cell1", "cell2", "cell3"]
        X.columns = ["G1", "G2", "G3"]
        return X

    return make_dummy_data()


# example sample metadata: one more sample than data
@pytest.fixture
def example_sample_metadata():
    def make_dummy_data():
        sample_metadata = pd.DataFrame({"cell_type": ["A", "C", "B", "D"], "batch": ["1", "3", "2", "4"]})
        sample_metadata.index = ["cell1", "cell3", "cell2", "cell4"]
        return sample_metadata

    return make_dummy_data()


# example feature metadata: one more feature than data
@pytest.fixture
def example_feature_metadata():
    def make_dummy_data():
        feature_metadata = pd.DataFrame(
            {
                "gene_name": ["gene1", "gene3", "gene2", "gene4"],
                "UniProtID": ["P12345", "P34567", "P23456", "P45678"],
            }
        )
        feature_metadata.index = ["G1", "G3", "G2", "G4"]
        return feature_metadata

    return make_dummy_data()


### Tests ###


# test adding metadata to data
@pytest.mark.parametrize(
    (
        "expected_data",
        "expected_sample_metadata",
        "expected_feature_metadata",
        "metadata_size",  # 1 = incoming metadata has more keys than existing metadata; 0 = existing metadata has more keys than incoming metadata.
        "keep_data_shape",  # 1 = keep data shape, i.e. pad incoming metadata if it is missing keys; 0 = subset entire adata object to incoming keys.
        "keep_existing_metadata",  # 1 = append incoming metadata to existing metadata; 0 = overwrite existing metadata with incoming metadata.
    ),
    [
        # 1.: 100
        (
            pd.DataFrame(
                {"G1": [1, 2, 3], "G2": [4, 5, 6], "G3": [7, 8, 9]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {"cell_type": ["A", "B", "C"], "batch": ["1", "2", "3"]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {
                    "gene_name": ["gene1", "gene2", "gene3"],
                    "UniProtID": ["P12345", "P23456", "P34567"],
                },
                index=["G1", "G2", "G3"],
            ),
            1,
            0,
            0,
        ),
        # 2.: 110
        (
            pd.DataFrame(
                {"G1": [1, 2, 3], "G2": [4, 5, 6], "G3": [7, 8, 9]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {"cell_type": ["A", "B", "C"], "batch": ["1", "2", "3"]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {
                    "gene_name": ["gene1", "gene2", "gene3"],
                    "UniProtID": ["P12345", "P23456", "P34567"],
                },
                index=["G1", "G2", "G3"],
            ),
            1,
            1,
            0,
        ),
        # 3.: 101
        (
            pd.DataFrame(
                {"G1": [1, 2, 3], "G2": [4, 5, 6], "G3": [7, 8, 9]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {"batch_new": ["11", "22", "33"], "cell_type": ["A", "B", "C"], "batch": ["1", "2", "3"]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {
                    "UniProtID_new": ["P23456", "P34567", "P45678"],
                    "gene_name": ["gene1", "gene2", "gene3"],
                    "UniProtID": ["P12345", "P23456", "P34567"],
                },
                index=["G1", "G2", "G3"],
            ),
            1,
            0,
            1,
        ),
        # 4.: 111
        (
            pd.DataFrame(
                {"G1": [1, 2, 3], "G2": [4, 5, 6], "G3": [7, 8, 9]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {"batch_new": ["11", "22", "33"], "cell_type": ["A", "B", "C"], "batch": ["1", "2", "3"]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {
                    "UniProtID_new": ["P23456", "P34567", "P45678"],
                    "gene_name": ["gene1", "gene2", "gene3"],
                    "UniProtID": ["P12345", "P23456", "P34567"],
                },
                index=["G1", "G2", "G3"],
            ),
            1,
            1,
            1,
        ),
        # 5.: 000
        (
            pd.DataFrame(
                {"G1": [1, 3], "G3": [7, 9]},
                index=["cell1", "cell3"],
            ),
            pd.DataFrame(
                {"cell_type": ["A", "C"], "batch": ["1", "3"]},
                index=["cell1", "cell3"],
            ),
            pd.DataFrame(
                {
                    "gene_name": ["gene1", "gene3"],
                    "UniProtID": ["P12345", "P34567"],
                },
                index=["G1", "G3"],
            ),
            0,
            0,
            0,
        ),
        # 6.: 010
        (
            pd.DataFrame(
                {"G1": [1, 2, 3], "G2": [4, 5, 6], "G3": [7, 8, 9]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {"cell_type": ["A", np.nan, "C"], "batch": ["1", np.nan, "3"]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {
                    "gene_name": ["gene1", np.nan, "gene3"],
                    "UniProtID": ["P12345", np.nan, "P34567"],
                },
                index=["G1", "G2", "G3"],
            ),
            0,
            1,
            0,
        ),
        # 7.: 001
        (
            pd.DataFrame(
                {"G1": [1, 3], "G3": [7, 9]},
                index=["cell1", "cell3"],
            ),
            pd.DataFrame(
                {"batch_new": ["11", "33"], "cell_type": ["A", "C"], "batch": ["1", "3"]},
                index=["cell1", "cell3"],
            ),
            pd.DataFrame(
                {
                    "UniProtID_new": ["P23456", "P45678"],
                    "gene_name": ["gene1", "gene3"],
                    "UniProtID": ["P12345", "P34567"],
                },
                index=["G1", "G3"],
            ),
            0,
            0,
            1,
        ),
        # 8.: 011
        (
            pd.DataFrame(
                {"G1": [1, 2, 3], "G2": [4, 5, 6], "G3": [7, 8, 9]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {"batch_new": ["11", "22", "33"], "cell_type": ["A", np.nan, "C"], "batch": ["1", np.nan, "3"]},
                index=["cell1", "cell2", "cell3"],
            ),
            pd.DataFrame(
                {
                    "UniProtID_new": ["P23456", "P34567", "P45678"],
                    "gene_name": ["gene1", np.nan, "gene3"],
                    "UniProtID": ["P12345", np.nan, "P34567"],
                },
                index=["G1", "G2", "G3"],
            ),
            0,
            1,
            1,
        ),
    ],
)
@pytest.mark.parametrize("inplace", [True, False])
def test_add_metadata(
    example_data,
    example_sample_metadata,
    example_feature_metadata,
    expected_data,
    expected_sample_metadata,
    expected_feature_metadata,
    metadata_size,
    keep_data_shape,
    keep_existing_metadata,
    inplace,
):
    """Step through parametrized cases of adding metadata to an anndata object via 'add_metadata'"""

    # Restrict example metadata to the required size
    if metadata_size == 1:
        df = example_data.copy()
        sample_metadata = example_sample_metadata.copy()
        feature_metadata = example_feature_metadata.copy()
    elif metadata_size == 0:
        df = example_data.copy()
        sample_metadata = example_sample_metadata.loc[["cell1", "cell3"], :].copy()
        feature_metadata = example_feature_metadata.loc[["G1", "G3"], :].copy()

    # create original copies of the data and metadata to assert that the following operations do not change them
    df_original = df.copy()
    sample_metadata_original = sample_metadata.copy()
    feature_metadata_original = feature_metadata.copy()

    # create AnnData object (this would already be done during data loading; here substituted with a private method)
    adata = _to_anndata(df)

    # add some existing metadata to check whether it is kept
    adata.obs = pd.DataFrame({"batch_new": ["11", "22", "33"]}, index=["cell1", "cell2", "cell3"])
    adata.var = pd.DataFrame({"UniProtID_new": ["P23456", "P34567", "P45678"]}, index=["G1", "G2", "G3"])

    # keep a reference and a copy of the incoming adata to assert the inplace/copy contract below
    adata_incoming = adata
    adata_incoming_original = adata.copy()

    # Add metadata to data
    result_obs = apt.pp.add_metadata(
        adata,
        sample_metadata,
        axis=0,
        keep_data_shape=keep_data_shape,
        keep_existing_metadata=keep_existing_metadata,
        inplace=inplace,
    )
    if not inplace:
        adata = result_obs
    result_var = apt.pp.add_metadata(
        adata,
        feature_metadata,
        axis=1,
        keep_data_shape=keep_data_shape,
        keep_existing_metadata=keep_existing_metadata,
        inplace=inplace,
    )
    if not inplace:
        adata = result_var

    # assert the return contract: inplace modifies the incoming object and returns None,
    # while inplace=False returns a new object and leaves the incoming one untouched
    if inplace:
        assert result_obs is None, "add_metadata() should return None when inplace=True"
        assert result_var is None, "add_metadata() should return None when inplace=True"
        assert adata is adata_incoming, "The incoming adata object should be modified in place"
    else:
        assert isinstance(result_obs, ad.AnnData), "add_metadata() should return an AnnData when inplace=False"
        assert isinstance(result_var, ad.AnnData), "add_metadata() should return an AnnData when inplace=False"
        assert adata is not adata_incoming, "The incoming adata object should not be returned when inplace=False"
        # raises if the incoming adata object was changed when inplace=False
        assert_adata_equal(adata_incoming, adata_incoming_original)

    # main tests for data, sample-, and feature metadata
    assert adata.to_df().equals(expected_data), "Data should be aligned with sample and feature metadata"
    assert adata.obs.equals(expected_sample_metadata), "Sample metadata should be aligned with data"
    assert adata.var.equals(expected_feature_metadata), "Feature metadata should be aligned with data"

    # assert whether input data was changed
    assert df_original.equals(example_data), "Data should not be changed by adding it to Data object"
    assert sample_metadata.equals(sample_metadata_original), (
        "Sample metadata should not be changed by adding it to Data object"
    )
    assert feature_metadata.equals(feature_metadata_original), (
        "Feature metadata should not be changed by adding it to Data object"
    )


# Test proper failing behavior if resulting anndata object would be empty
# axis is parametrized over both the integer and the string alias accepted by _resolve_axis
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize(
    ("axis", "mismatching_metadata"),
    [
        (0, True),
        (1, True),
        (0, False),
        (1, False),
        ("obs", True),
        ("var", True),
        ("obs", False),
        ("var", False),
    ],
)
def test_add_metadata_nonmatching_sample_metadata(
    example_data,
    example_sample_metadata,
    example_feature_metadata,
    axis,
    mismatching_metadata,
    inplace,
):
    """Adding metadata via 'add_metadata' depends on matching indices, i.e. only matching indices are merged. In case no indices match, the function raises an error"""
    # get input datasets
    df = example_data.copy()

    # change sample metadata indices
    if axis in (0, "obs"):
        md = example_sample_metadata.copy()
        if mismatching_metadata:
            md.index = md.index + "_changed"
    elif axis in (1, "var"):
        md = example_feature_metadata.copy()
        if mismatching_metadata:
            md.index = md.index + "_changed"

    # create AnnData object (this would already be done during data loading; here substituted with a private method)
    adata = _to_anndata(df)

    # If indices do not overlap, raise an error and do not change the incoming adata object
    if mismatching_metadata:
        adata_before = adata.copy()
        with pytest.raises(ValueError):
            # when
            adata = apt.pp.add_metadata(adata, md, axis=axis, inplace=inplace)
        assert adata.obs.equals(adata_before.obs)
        assert adata.var.equals(adata_before.var)
        assert np.array_equal(adata.X, adata_before.X)
    else:
        result = apt.pp.add_metadata(adata, md, axis=axis, inplace=inplace)
        assert result is None if inplace else isinstance(result, ad.AnnData)


# Test that dropping entries via inner join warns, and that keeping the data shape does not
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("axis", ["obs", "var"])
def test_add_metadata_warns_when_dropping_entries(
    example_data,
    example_sample_metadata,
    example_feature_metadata,
    axis,
    inplace,
):
    # incoming metadata covers two of the three existing entries
    md = (example_sample_metadata if axis == "obs" else example_feature_metadata).iloc[:2]

    adata = _to_anndata(data=example_data.copy())
    with pytest.warns(UserWarning, match=f"Dropping 1 of 3 entries from adata.{axis}"):
        apt.pp.add_metadata(adata=adata, incoming_metadata=md, axis=axis, keep_data_shape=False, inplace=inplace)

    adata = _to_anndata(data=example_data.copy())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        apt.pp.add_metadata(adata=adata, incoming_metadata=md, axis=axis, keep_data_shape=True, inplace=inplace)


# Test that metadata can be added to an AnnData object without X
def test_add_metadata_without_x(example_sample_metadata):
    adata = ad.AnnData(obs=pd.DataFrame(index=["cell1", "cell2", "cell3"]), var=pd.DataFrame(index=["G1", "G2", "G3"]))

    apt.pp.add_metadata(adata=adata, incoming_metadata=example_sample_metadata, axis="obs", inplace=True)

    assert adata.X is None
    assert adata.obs.equals(example_sample_metadata.loc[["cell1", "cell2", "cell3"]])


# Test that existing categorical metadata does not keep the categories of entries dropped by an inner join
def test_add_metadata_removes_categories_of_dropped_entries(example_data, example_sample_metadata):
    adata = _to_anndata(data=example_data.copy())
    adata.obs = pd.DataFrame({"batch_new": pd.Categorical(["11", "22", "33"])}, index=["cell1", "cell2", "cell3"])

    # incoming metadata covers cell1 and cell3, so cell2 with category "22" is dropped
    with pytest.warns(UserWarning, match="Dropping 1 of 3 entries from adata.obs"):
        apt.pp.add_metadata(
            adata=adata,
            incoming_metadata=example_sample_metadata.iloc[:2],
            axis="obs",
            keep_existing_metadata=True,
            inplace=True,
        )

    assert adata.obs["batch_new"].cat.categories.tolist() == ["11", "33"]


# Test that an unknown axis specifier is rejected
@pytest.mark.parametrize("bad_axis", ["invalid", 2, -1, "0"])
def test_add_metadata_invalid_axis(example_data, example_sample_metadata, bad_axis):
    adata = _to_anndata(example_data.copy())

    with pytest.raises(ValueError, match="axis must be 'obs', 'var', 0, or 1"):
        apt.pp.add_metadata(adata, example_sample_metadata, axis=bad_axis, inplace=True)


# Test handling of incoming columns that overlap with existing metadata
@pytest.mark.parametrize(
    ("metadata", "inplace_metadata", "expected_result", "expected_warning"),
    [
        # Test case 1: No overlapping columns
        (
            pd.DataFrame({"A": [1, 2], "B": [3, 4]}),
            pd.DataFrame({"C": [5, 6], "D": [7, 8]}),
            pd.DataFrame({"A": [1, 2], "B": [3, 4]}),
            None,
        ),
        # Test case 2: Partial overlap
        (
            pd.DataFrame({"A": [1, 2], "B": [3, 4]}),
            pd.DataFrame({"B": [5, 6], "C": [7, 8]}),
            pd.DataFrame({"A": [1, 2]}),
            "pp.add_metadata(): Synonymous fields, dropping ['B'] from incoming metadata.",
        ),
        # Test case 3: Complete overlap
        (
            pd.DataFrame({"A": [1, 2], "B": [3, 4]}),
            pd.DataFrame({"A": [5, 6], "B": [7, 8]}),
            pd.DataFrame(index=[0, 1]),
            "pp.add_metadata(): Synonymous fields, dropping ['A', 'B'] from incoming metadata.",
        ),
    ],
)
def test_handle_overlapping_columns(metadata, inplace_metadata, expected_result, expected_warning):
    """If there is metadata present already, adding new metadata with synonymous columns must be handled predictably. Currently, this means dropping the duplicate columns from the incoming metadata"""
    if expected_warning:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            # when
            result = _handle_overlapping_columns(metadata=metadata, _inplace_metadata=inplace_metadata)
            assert result.equals(expected_result)
            assert len(w) == 1
            assert expected_warning in str(w[0].message)
    else:
        with warnings.catch_warnings(record=True) as w:
            # when
            result = _handle_overlapping_columns(metadata=metadata, _inplace_metadata=inplace_metadata)
            assert result.equals(expected_result)
            assert len(w) == 0


# test filtering of data based on metadata
@pytest.fixture
def adata_for_filtering():
    def make_dummy_data():
        size = 5
        # important: unique values for each row and column index
        df = pd.DataFrame(
            data=np.ones((size, size)),
            index=[f"cell{i + 1}" for i in range(size)],
            columns=[f"G{i + 1}" for i in range(size)],
        )
        sample_md = pd.DataFrame(
            {
                "sample_level": ["A", "A", "B", "B", "C"],
                "sample_level_na": ["A", None, "B", "B", "C"],
                "sample_value": [1, 2, 1, 2, 3],
                "sample_value_na": [1, 2, 1, np.nan, 3],
            },
            index=df.index,
        )
        feature_md = pd.DataFrame(
            {
                "feature_level": ["X", "X", "Y", "Y", "Z"],
                "feature_level_na": ["X", None, "Y", "Y", "Z"],
                "feature_value": [10, 20, 10, 20, 30],
                "feature_value_na": [10, 20, 10, np.nan, 30],
            },
            index=df.columns,
        )
        adata = apt.pp.data._to_anndata(df)
        apt.pp.add_metadata(adata, sample_md, axis=0, inplace=True)
        apt.pp.add_metadata(adata, feature_md, axis=1, inplace=True)
        return adata

    return make_dummy_data()


# 1. Establish that filtering works with "keep" and "drop" settings on sample and feature metadata
@pytest.mark.parametrize(
    ("expected_adata_index", "filter_dict", "axis", "logic", "action"),
    [
        # 1.1. Sample metadata establish basic functionality with "keep" setting
        # 1.1.1. "and" works on strings & numbers, strings & lists and strings & tuples
        (
            np.array(["cell1"]),
            {"sample_level": "A", "sample_value": 1},
            0,
            "and",
            "keep",
        ),
        (
            np.array(["cell1", "cell2"]),
            {"sample_level": "A", "sample_value": [1, 2]},
            0,
            "and",
            "keep",
        ),
        (
            np.array(["cell1", "cell2"]),
            {"sample_level": "A", "sample_value": (1, 3)},
            0,
            "and",
            "keep",
        ),
        # 1.1.2. "or" works on strings & numbers, strings & lists and strings & tuples
        (
            np.array(["cell1", "cell2", "cell3"]),
            {"sample_level": "A", "sample_value": 1},
            0,
            "or",
            "keep",
        ),
        (
            np.array(["cell1", "cell2", "cell3", "cell4"]),
            {"sample_level": "A", "sample_value": [1, 2]},
            0,
            "or",
            "keep",
        ),
        (
            np.array(["cell1", "cell2", "cell3", "cell4"]),
            {"sample_level": "A", "sample_value": (1, 3)},
            0,
            "or",
            "keep",
        ),
        # 1.2. establish basic functionality with "drop" setting
        # 1.2.1. "and" works on strings & numbers, strings & lists and strings & tuples
        (
            np.array(["cell2", "cell3", "cell4", "cell5"]),
            {"sample_level": "A", "sample_value": 1},
            0,
            "and",
            "drop",
        ),
        (
            np.array(["cell3", "cell4", "cell5"]),
            {"sample_level": "A", "sample_value": [1, 2]},
            0,
            "and",
            "drop",
        ),
        (
            np.array(["cell3", "cell4", "cell5"]),
            {"sample_level": "A", "sample_value": (1, 3)},
            0,
            "and",
            "drop",
        ),
        # 1.2.2. "or" works on strings & numbers, strings & lists and strings & tuples
        (
            np.array(["cell4", "cell5"]),
            {"sample_level": "A", "sample_value": 1},
            0,
            "or",
            "drop",
        ),
        (
            np.array(["cell5"]),
            {"sample_level": "A", "sample_value": [1, 2]},
            0,
            "or",
            "drop",
        ),
        (
            np.array(["cell5"]),
            {"sample_level": "A", "sample_value": (1, 3)},
            0,
            "or",
            "drop",
        ),
        # 2.1. Feature metadata: establish basic functionality with "keep" setting
        # 2.1.1. "and" works on strings & numbers, strings & lists and strings & tuples
        (
            np.array(["G1"]),
            {"feature_level": "X", "feature_value": 10},
            1,
            "and",
            "keep",
        ),
        (
            np.array(["G1", "G2"]),
            {"feature_level": "X", "feature_value": [10, 20]},
            1,
            "and",
            "keep",
        ),
        (
            np.array(["G1", "G2"]),
            {"feature_level": "X", "feature_value": (10, 30)},
            1,
            "and",
            "keep",
        ),
        # 2.1.2. "or" works on strings & numbers, strings & lists and strings & tuples
        (
            np.array(["G1", "G2", "G3"]),
            {"feature_level": "X", "feature_value": 10},
            1,
            "or",
            "keep",
        ),
        (
            np.array(["G1", "G2", "G3", "G4"]),
            {"feature_level": "X", "feature_value": [10, 20]},
            1,
            "or",
            "keep",
        ),
        (
            np.array(["G1", "G2", "G3", "G4"]),
            {"feature_level": "X", "feature_value": (10, 30)},
            1,
            "or",
            "keep",
        ),
        # 2.2. establish basic functionality with "drop" setting
        # 2.2.1. "and" works strings & numbers, strings & lists and strings & tuples
        (
            np.array(["G2", "G3", "G4", "G5"]),
            {"feature_level": "X", "feature_value": 10},
            1,
            "and",
            "drop",
        ),
        (
            np.array(["G3", "G4", "G5"]),
            {"feature_level": "X", "feature_value": [10, 20]},
            1,
            "and",
            "drop",
        ),
        (
            np.array(["G3", "G4", "G5"]),
            {"feature_level": "X", "feature_value": (10, 30)},
            1,
            "and",
            "drop",
        ),
        # 2.2.2. "or" works on strings & numbers, strings & lists and strings & tuples
        (
            np.array(["G4", "G5"]),
            {"feature_level": "X", "feature_value": 10},
            1,
            "or",
            "drop",
        ),
        (
            np.array(["G5"]),
            {"feature_level": "X", "feature_value": [10, 20]},
            1,
            "or",
            "drop",
        ),
        (
            np.array(["G5"]),
            {"feature_level": "X", "feature_value": (10, 30)},
            1,
            "or",
            "drop",
        ),
        # 3. Evaluate special cases on sample metadata
        # 3.1. tuple range open to the right
        (
            np.array(["cell2", "cell4", "cell5"]),
            {"sample_value": (2, None)},
            0,
            "and",
            "keep",
        ),
        # 3.2. tuple range open to the left
        (
            np.array(["cell1", "cell2", "cell3", "cell4"]),
            {"sample_value": (None, 3)},
            0,
            "and",
            "keep",
        ),
        # 3.3. tuple range open on both sides
        (
            np.array(["cell1", "cell2", "cell3", "cell4", "cell5"]),
            {"sample_value": (None, None)},
            0,
            "and",
            "keep",
        ),
        # 3.4. empty filter_dict
        (
            np.array(["cell1", "cell2", "cell3", "cell4", "cell5"]),
            {},
            0,
            "and",
            "keep",
        ),
        # 3.5. no matches to keep
        (
            np.array([]),
            {"sample_level": "E", "sample_value": 99},
            0,
            "and",
            "keep",
        ),
        # 3.6. no matches to drop
        (
            np.array(["cell1", "cell2", "cell3", "cell4", "cell5"]),
            {"sample_level": "E", "sample_value": 99},
            0,
            "and",
            "drop",
        ),
        # 3.7. all data removed
        (
            np.array([]),
            {"sample_level": ["A", "B", "C"]},
            0,
            "or",
            "drop",
        ),
        # 3.8. NA in numeric column (tuple based filtering)
        (
            np.array(["cell1", "cell2", "cell3", "cell5"]),
            {"sample_value_na": (1, 4)},
            0,
            "and",
            "keep",
        ),
        # 3.9. NA in numeric column (list based filtering)
        (
            np.array(["cell1", "cell2", "cell3"]),
            {"sample_value_na": [1, 2]},
            0,
            "and",
            "keep",
        ),
        # 3.10. NA in string column (string based filtering)
        (
            np.array(["cell1"]),
            {"sample_level_na": "A"},
            0,
            "and",
            "keep",
        ),
        # 3.11. NA in string column (list based filtering)
        (
            np.array(["cell1", "cell3", "cell4"]),
            {"sample_level_na": ["A", "B"]},
            0,
            "and",
            "keep",
        ),
    ],
)
def test_filter_by_metadata(adata_for_filtering, expected_adata_index, filter_dict, axis, logic, action):
    """Evaluate parametrized filtering of metadata"""
    adata = adata_for_filtering.copy()
    # when
    adata = apt.pp.filter_by_metadata(adata, filter_dict, axis=axis, logic=logic, action=action, inplace=False)
    # then
    if len(expected_adata_index) == 0:
        assert adata.n_obs == 0 if axis == 0 else adata.n_vars == 0
    else:
        assert np.array_equal(adata.obs.index if axis == 0 else adata.var.index, expected_adata_index)


class TestScaleAndCenter:
    @pytest.fixture
    def anndata_scale_and_center(self, example_data) -> tuple[ad.AnnData, dict[str, pd.DataFrame]]:
        """Generate example anndata with ground truths"""
        adata = _to_anndata(example_data)
        adata.layers["new_layer"] = adata.X.copy()

        expected = {
            "standard": pd.DataFrame(
                {"G1": [-1.224745, 0.0, 1.224745], "G2": [-1.224745, 0.0, 1.224745], "G3": [-1.224745, 0.0, 1.224745]},
                index=["cell1", "cell2", "cell3"],
            ),
            "robust": pd.DataFrame(
                {"G1": [-1.0, 0.0, 1.0], "G2": [-1.0, 0.0, 1.0], "G3": [-1.0, 0.0, 1.0]},
                index=["cell1", "cell2", "cell3"],
            ),
        }

        return adata, expected

    @pytest.fixture
    def anndata_center_only(self, example_data) -> tuple[ad.AnnData, dict[str, pd.DataFrame]]:
        """Generate example anndata with ground truths (center only)"""
        adata = _to_anndata(example_data)
        adata.layers["new_layer"] = adata.X.copy()

        expected = {
            "standard": pd.DataFrame(
                {"G1": [-1.0, 0.0, 1.0], "G2": [-1.0, 0.0, 1.0], "G3": [-1.0, 0.0, 1.0]},
                index=["cell1", "cell2", "cell3"],
            ),
            "robust": pd.DataFrame(
                {"G1": [-1.0, 0.0, 1.0], "G2": [-1.0, 0.0, 1.0], "G3": [-1.0, 0.0, 1.0]},
                index=["cell1", "cell2", "cell3"],
            ),
        }

        return adata, expected

    @pytest.fixture
    def anndata_scale_only(self, example_data) -> tuple[ad.AnnData, dict[str, pd.DataFrame]]:
        """Generate example anndata with ground truths (scaling only)"""
        adata = _to_anndata(example_data)
        adata.layers["new_layer"] = adata.X.copy()

        expected = {
            "standard": pd.DataFrame(
                {
                    "G1": [1.22474487, 2.44948974, 3.67423461],
                    "G2": [4.89897949, 6.12372436, 7.34846923],
                    "G3": [8.5732141, 9.79795897, 11.02270384],
                },
                index=["cell1", "cell2", "cell3"],
            ),
            "robust": pd.DataFrame(
                {
                    "G1": [1.0, 2.0, 3.0],
                    "G2": [4.0, 5.0, 6.0],
                    "G3": [7.0, 8.0, 9.0],
                },
                index=["cell1", "cell2", "cell3"],
            ),
        }

        return adata, expected

    @pytest.mark.parametrize("layer", [None, "new_layer"])
    @pytest.mark.parametrize("scaler", ["standard", "robust"])
    def test_scale_and_center_inplace(self, anndata_scale_and_center, scaler: str, layer: str) -> None:
        """Test that alphapepttools.pp.scale_and_center modifies anndata correctly inplace"""
        adata, expected = anndata_scale_and_center

        return_value = apt.pp.scale_and_center(adata, scaler=scaler, layer=layer, inplace=True)

        assert return_value is None  # inplace expected

        if layer is None:
            assert np.all(np.isclose(adata.X, expected[scaler].values))
        else:
            assert np.all(np.isclose(adata.layers[layer], expected[scaler].values))

    @pytest.mark.parametrize("layer", [None, "new_layer"])
    @pytest.mark.parametrize("scaler", ["standard", "robust"])
    def test_scale_and_center_copy(self, anndata_scale_and_center, scaler: str, layer: str) -> None:
        """Test that alphapepttools.pp.scale_and_center correctly returns a copy"""
        adata, expected = anndata_scale_and_center
        adata_original = adata.copy()

        adata_new = apt.pp.scale_and_center(adata, scaler=scaler, layer=layer, inplace=False)

        assert isinstance(adata_new, ad.AnnData)

        if layer is None:
            assert np.all(np.isclose(adata_new.X, expected[scaler].values))
            # Original object was not modified
            assert np.all(np.isclose(adata.X, adata_original.X))

        else:
            assert np.all(np.isclose(adata_new.layers[layer], expected[scaler].values))
            # Original object was not modified
            assert np.all(np.isclose(adata.layers[layer], adata_original.layers[layer]))

    @pytest.mark.parametrize(
        "layer",
        [None, "new_layer"],
    )
    @pytest.mark.parametrize(
        "scaler",
        ["standard", "robust"],
    )
    def test_scale_and_center__center_only(self, anndata_center_only, scaler: str, layer: str) -> None:
        """Test that alphapepttools.pp.scale_and_center only centers the data if `scale=False`"""
        adata, expected = anndata_center_only
        adata_original = adata.copy()

        adata_new = apt.pp.scale_and_center(adata, scaler=scaler, layer=layer, center=True, scale=False, inplace=False)

        assert isinstance(adata_new, ad.AnnData)

        if layer is None:
            assert np.allclose(adata_new.X, expected[scaler].values)
            # Original object was not modified
            assert np.allclose(adata.X, adata_original.X)

        else:
            assert np.allclose(adata_new.layers[layer], expected[scaler].values)
            # Original object was not modified
            assert np.allclose(adata.layers[layer], adata_original.layers[layer])

    @pytest.mark.parametrize("layer", [None, "new_layer"])
    @pytest.mark.parametrize("scaler", ["standard", "robust"])
    def test_scale_and_center__scale_only(self, anndata_scale_only, scaler: str, layer: str) -> None:
        """Test that alphapepttools.pp.scale_and_center only scales the data if `center=False`"""
        adata, expected = anndata_scale_only
        adata_original = adata.copy()

        adata_new = apt.pp.scale_and_center(adata, scaler=scaler, layer=layer, center=False, scale=True, inplace=False)

        assert isinstance(adata_new, ad.AnnData)

        if layer is None:
            assert np.all(np.isclose(adata_new.X, expected[scaler].values))
            # Original object was not modified
            assert np.all(np.isclose(adata.X, adata_original.X))

        else:
            assert np.all(np.isclose(adata_new.layers[layer], expected[scaler].values))
            # Original object was not modified
            assert np.all(np.isclose(adata.layers[layer], adata_original.layers[layer]))

    def test_scale_and_center_raises(self, anndata_scale_and_center):
        """Test that scale_and_center raises when `center=False` and `scale=False`"""
        adata, _ = anndata_scale_and_center

        with pytest.raises(ValueError, match="Set at least one argument to `True`"):
            apt.pp.scale_and_center(adata, center=False, scale=False)


@pytest.fixture
def data_test_completeness_filter():
    def make_dummy_data():
        X = pd.DataFrame(
            {
                "A": [1, 2, 3, 4, 5],
                "B": [np.nan, 7, 6, 7, 8],
                "C": [np.nan, np.nan, 9, 10, 11],
                "D": [np.nan, np.nan, np.nan, 13, 14],
                "E": [np.nan, np.nan, np.nan, np.nan, 17],
            },
            index=["cell1", "cell2", "cell3", "cell4", "cell5"],
        )
        sample_metadata = pd.DataFrame(
            {
                "batch": ["1", "1", "1", "2", "2"],
            },
            index=["cell1", "cell2", "cell3", "cell4", "cell5"],
        )
        feature_metadata = pd.DataFrame(
            {
                "gene_name": ["GO1", "GO1", "GO1", "GO2", "GO2"],
            },
            index=["A", "B", "C", "D", "E"],
        )
        adata = _to_anndata(X)
        adata.obs = sample_metadata
        adata.var = feature_metadata
        return adata

    return make_dummy_data()


# test data completeness filtering
@pytest.mark.parametrize(
    ("expected_columns", "expected_rows", "max_missing_kwargs", "group_column", "groups", "action", "keep_strategy"),
    [
        # 1. Check filtering of columns (features)
        # 1.1. Filter columns with 0.5 threshold
        (
            ["A", "B", "C"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.5},
            None,
            None,
            "drop",
            "all",
        ),
        # 1.2. Filter columns with 0.6 threshold so that one value lies exactly on the threshold --> this should be kept since ">" is used
        (
            ["A", "B", "C", "D"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.6},
            None,
            None,
            "drop",
            "all",
        ),
        # 1.3. flag the columns with 0.5 threshold - not to drop them
        (
            ["A", "B", "C", "D", "E"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.5},
            None,
            None,
            "flag",
            "all",
        ),
        # 1.4. Filter columns with 1.0 threshold: keep all columns
        (
            ["A", "B", "C", "D", "E"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 1.0},
            None,
            None,
            "drop",
            "all",
        ),
        # 1.5. Filter columns with 0.0 threshold: remove columns with any missing values
        (
            ["A"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.0},
            None,
            None,
            "drop",
            "all",
        ),
        # 2. Group-wise filtering
        # 2.1. Group by 'batch' and filter columns with 0.5 threshold
        (
            ["A", "B"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.5},
            "batch",
            None,
            "drop",
            "all",
        ),
        # 2.2. Group by 'batch' and filter columns with 1.0 threshold: keep all columns
        (
            ["A", "B", "C", "D", "E"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 1.0},
            "batch",
            None,
            "drop",
            "all",
        ),
        # 2.3. Group by 'batch' and filter columns with 0.0 threshold: remove columns with any missing values in either batch
        (
            ["A"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.0},
            "batch",
            None,
            "drop",
            "all",
        ),
        # 3. Group-wise filtering with specific groups
        # 3.1. Group by 'batch' and filter only batch '2' with 0.5 threshold
        (
            ["A", "B", "C", "D", "E"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.5},
            "batch",
            ["2"],
            "drop",
            "all",
        ),
        # 3.2. Group by 'batch' and filter only batch '2' with 1.0 threshold: keep all columns
        (
            ["A", "B", "C", "D", "E"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 1.0},
            "batch",
            ["2"],
            "drop",
            "all",
        ),
        # 3.3. Group by 'batch' and filter only batch '2' with 0.0 threshold: remove columns with any missing values in that group
        (
            ["A", "B", "C", "D"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.0},
            "batch",
            ["2"],
            "drop",
            "all",
        ),
        # 3.4. Group by 'batch' and filter only batch '1' with 0.5 threshold
        (
            ["A", "B"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.5},
            "batch",
            ["1"],
            "drop",
            "all",
        ),
        # 3.5. Group by 'batch' and filter only batch '1' with 1.0 threshold: keep all columns
        (
            ["A", "B", "C", "D", "E"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 1.0},
            "batch",
            ["1"],
            "drop",
            "all",
        ),
        # 3.6. Group by 'batch' and filter only batch '1' with 0.0 threshold: remove columns with any missing values in that group
        (
            ["A"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.0},
            "batch",
            ["1"],
            "drop",
            "all",
        ),
        # 4. Test with two groups specified (should be the same as when only the 'batch' column is specified)
        # 4.1. Group by 'batch' and filter batches '1' and '2' with 0.5 threshold
        (
            ["A", "B"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.5},
            "batch",
            ["1", "2"],
            "drop",
            "all",
        ),
        # 4.2. Group by 'batch' and filter batches '1' and '2' with 1.0 threshold: keep all columns
        (
            ["A", "B", "C", "D", "E"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 1.0},
            "batch",
            ["1", "2"],
            "drop",
            "all",
        ),
        # 4.3. Group by 'batch' and filter batches '1' and '2' with 0.0 threshold: remove columns with any missing values in that group
        (
            ["A"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.0},
            "batch",
            ["1", "2"],
            "drop",
            "all",
        ),
        # 5. Group-wise filtering with keep_strategy="any" (logical OR) — diverges from "all"
        # 5.1. max_missing_fraction=0.5: batch 2 passes everything (<=0.5), so "any" keeps all features
        # (vs. "all" which gives ["A", "B"] — see 2.1)
        (
            ["A", "B", "C", "D", "E"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.5},
            "batch",
            None,
            "drop",
            "any",
        ),
        # 5.2. max_missing_fraction=0.0 with "any": A passes in batch 1; A,B,C,D pass in batch 2
        # → keep A,B,C,D (vs. "all" which gives ["A"] — see 2.3)
        (
            ["A", "B", "C", "D"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.0},
            "batch",
            None,
            "drop",
            "any",
        ),
        # 5.3. Single selected group: "any" reduces to the same result as "all"
        (
            ["A", "B"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.5},
            "batch",
            ["1"],
            "drop",
            "any",
        ),
        # 5.4. Two groups explicit: "any" matches the groups=None case 5.1
        (
            ["A", "B", "C", "D", "E"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_fraction": 0.5},
            "batch",
            ["1", "2"],
            "drop",
            "any",
        ),
        # 6. max_missing_count: absolute count of missing values allowed.
        # Per-feature missing counts (out of 5): A=0, B=1, C=2, D=3, E=4
        # 6.1. max_missing_count=0: keep only fully-complete features
        (
            ["A"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_count": 0},
            None,
            None,
            "drop",
            "all",
        ),
        # 6.2. max_missing_count=1: allow at most 1 missing value
        #      (contrast with 1.4: max_missing_fraction=1.0 keeps everything)
        (
            ["A", "B"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_count": 1},
            None,
            None,
            "drop",
            "all",
        ),
        # 6.3. max_missing_count=3: allow at most 3 missing values
        (
            ["A", "B", "C", "D"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_count": 3},
            None,
            None,
            "drop",
            "all",
        ),
        # 6.4. Group-wise count, keep_strategy="all": pass if <=1 missing in *every* batch.
        #      Batch 1 (3 samples) missing: A=0,B=1,C=2,D=3,E=3 ; Batch 2 (2 samples): A=0,B=0,C=0,D=0,E=1
        #      → only A,B satisfy <=1 in both batches
        (
            ["A", "B"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_count": 1},
            "batch",
            None,
            "drop",
            "all",
        ),
        # 6.5. Group-wise count, keep_strategy="any": pass if <=1 missing in *at least one* batch.
        #      Batch 2 has <=1 missing for all features → keep everything
        (
            ["A", "B", "C", "D", "E"],
            ["cell1", "cell2", "cell3", "cell4", "cell5"],
            {"max_missing_count": 1},
            "batch",
            None,
            "drop",
            "any",
        ),
    ],
)
def test_filter_data_completeness(
    data_test_completeness_filter,
    expected_columns,
    expected_rows,
    max_missing_kwargs,
    group_column,
    groups,
    action,
    keep_strategy,
):
    """Test filtering of data completeness when specifying either a max fraction of missing values or a max absolute count of missing values"""
    # given
    adata = data_test_completeness_filter.copy()

    # when
    adata_filtered = apt.pp.filter_data_completeness(
        adata=adata,
        **max_missing_kwargs,
        group_column=group_column,
        groups=groups,
        action=action,
        keep_strategy=keep_strategy,
        inplace=False,
    )

    # then
    assert adata_filtered.var.index.to_list() == expected_columns
    assert adata_filtered.obs.index.to_list() == expected_rows

    # assert whether input data was changed
    assert adata.var.index.to_list() == data_test_completeness_filter.var.index.to_list()
    assert adata.obs.index.to_list() == data_test_completeness_filter.obs.index.to_list()
    assert np.array_equal(adata.X, data_test_completeness_filter.X, equal_nan=True)


def test_filter_data_completeness_invalid_keep_strategy(data_test_completeness_filter):
    """Test that an invalid keep_strategy raises a ValueError"""
    with pytest.raises(ValueError, match="Supported keep_strategies"):
        apt.pp.filter_data_completeness(
            adata=data_test_completeness_filter,
            max_missing_fraction=0.5,
            group_column="batch",
            keep_strategy="invalid",
            inplace=False,
        )


def test_filter_data_completeness_fraction_out_of_range(data_test_completeness_filter):
    """Test that a max_missing_fraction outside the range [0, 1] raises a ValueError"""
    with pytest.raises(ValueError, match="between 0 and 1"):
        apt.pp.filter_data_completeness(data_test_completeness_filter, max_missing_fraction=1.5, inplace=False)


def test_filter_data_completeness_negative_count(data_test_completeness_filter):
    """Test that a max_missing_count that is negative raises a ValueError"""
    with pytest.raises(ValueError, match="non-negative"):
        apt.pp.filter_data_completeness(data_test_completeness_filter, max_missing_count=-1, inplace=False)


def test_filter_data_completeness_both_thresholds(data_test_completeness_filter):
    """Test that specifying both max_missing_fraction and max_missing_count raises a ValueError"""
    # the two thresholds are contradictory, so passing both is an error rather than a silent preference
    with pytest.raises(ValueError, match="Exactly one of"):
        apt.pp.filter_data_completeness(
            data_test_completeness_filter, max_missing_fraction=0.5, max_missing_count=1, inplace=False
        )


def test_filter_data_completeness_no_threshold(data_test_completeness_filter):
    """Test that not specifying any threshold raises a ValueError"""
    with pytest.raises(ValueError, match="Exactly one of"):
        apt.pp.filter_data_completeness(data_test_completeness_filter, inplace=False)


def test_filter_data_completeness_removed_max_missing(data_test_completeness_filter):
    """Test that using the removed max_missing argument raises a TypeError with a migration hint"""
    with pytest.raises(TypeError, match="`max_missing` has been replaced"):
        apt.pp.filter_data_completeness(data_test_completeness_filter, max_missing=0.5, action="drop", inplace=False)


def test_filter_data_completeness_unknown_kwarg(data_test_completeness_filter):
    """Test that passing an unexpected keyword argument raises a TypeError"""
    with pytest.raises(TypeError, match="Unexpected keyword argument"):
        apt.pp.filter_data_completeness(
            data_test_completeness_filter, max_missing_fraction=0.5, actoin="drop", inplace=False
        )


# the mode follows the argument that was passed, never the runtime type of its value
@pytest.mark.parametrize(
    ("expected_columns", "max_missing_kwargs"),
    [
        # an int fraction is still a fraction: 1 means 100% missing allowed -> keep everything
        (["A", "B", "C", "D", "E"], {"max_missing_fraction": 1}),
        # a numpy integer count behaves exactly like the equivalent python int (see case 6.2)
        (["A", "B"], {"max_missing_count": np.int64(1)}),
        # a numpy float fraction behaves exactly like the equivalent python float (see case 1.1)
        (["A", "B", "C"], {"max_missing_fraction": np.float32(0.5)}),
    ],
)
def test_filter_data_completeness_threshold_type_does_not_select_mode(
    data_test_completeness_filter, expected_columns, max_missing_kwargs
):
    """Test that the type of the threshold argument does not affect the selection mode"""
    adata_filtered = apt.pp.filter_data_completeness(
        data_test_completeness_filter, **max_missing_kwargs, action="drop", inplace=False
    )
    assert adata_filtered.var.index.to_list() == expected_columns


def test_filter_data_completeness_unused_categories_ignored(data_test_completeness_filter):
    """Test that unused categories in a categorical group column are ignored when filtering data completeness"""
    # unused levels of a categorical group column must not contribute empty groups:
    # an empty group has no missing values to count, and its mean is NaN
    adata = data_test_completeness_filter.copy()
    adata.obs["batch"] = pd.Categorical(adata.obs["batch"], categories=["1", "2", "3"])

    for max_missing_kwargs in ({"max_missing_fraction": 0.5}, {"max_missing_count": 1}):
        for keep_strategy in ("all", "any"):
            with_unused = apt.pp.filter_data_completeness(
                adata,
                **max_missing_kwargs,
                group_column="batch",
                keep_strategy=keep_strategy,
                action="drop",
                inplace=False,
            )
            without_unused = apt.pp.filter_data_completeness(
                data_test_completeness_filter,
                **max_missing_kwargs,
                group_column="batch",
                keep_strategy=keep_strategy,
                action="drop",
                inplace=False,
            )
            assert with_unused.var.index.to_list() == without_unused.var.index.to_list()


# test _resolve_max_missing
@pytest.mark.parametrize(
    ("max_missing_fraction", "max_missing_count", "expected"),
    [
        (0.0, None, (0.0, False)),
        (0.5, None, (0.5, False)),
        (1.0, None, (1.0, False)),
        (None, 0, (0, True)),
        (None, 1, (1, True)),
        (None, 5, (5, True)),
        # an int fraction stays a fraction, a numpy scalar is normalised to a python number
        (1, None, (1.0, False)),
        (None, np.int64(2), (2, True)),
    ],
)
def test_resolve_max_missing(max_missing_fraction, max_missing_count, expected):
    """Test the _resolve_max_missing function with various valid inputs."""
    threshold, is_count_mode = _resolve_max_missing(max_missing_fraction, max_missing_count)

    assert (threshold, is_count_mode) == expected
    assert isinstance(threshold, int if is_count_mode else float)


@pytest.mark.parametrize(
    ("max_missing_fraction", "max_missing_count", "match"),
    [
        (1.5, None, "between 0 and 1"),
        (-0.1, None, "between 0 and 1"),
        (None, -1, "non-negative"),
        (0.5, 1, "Exactly one of"),
        (None, None, "Exactly one of"),
    ],
)
def test_resolve_max_missing_invalid(max_missing_fraction, max_missing_count, match):
    """Test the _resolve_max_missing function with various invalid inputs that should raise a ValueError."""
    with pytest.raises(ValueError, match=match):
        _resolve_max_missing(max_missing_fraction, max_missing_count)


# test _count_or_fraction_missing
def test_count_or_fraction_missing():
    """Test decision switching between fraction and count-based missingness based on the is_count_mode flag for a given input array."""
    # per-feature missing values: A=0, B=1, C=2 (out of 3 rows)
    x = np.array([[1.0, np.nan, np.nan], [2.0, 5.0, np.nan], [3.0, 6.0, 9.0]])

    # is_count_mode=True -> absolute counts
    np.testing.assert_array_equal(_count_or_fraction_missing(x, is_count_mode=True), [0, 1, 2])

    # is_count_mode=False -> fractions
    np.testing.assert_allclose(_count_or_fraction_missing(x, is_count_mode=False), [0.0, 1 / 3, 2 / 3])


# test data_column_to_array
@pytest.mark.parametrize(
    ("expected_array", "column", "transpose"),
    [
        # 1. Extracting columns from either anndata values or observation metadata
        # 1.1. Column is in var_names
        (
            np.array([1, 2, 3]),
            "G1",
            False,
        ),
        # 1.2. Column is in obs.columns
        (
            np.array(["1", "2", "3"]),
            "batch",
            False,
        ),
        # 2. Transposed adata, as if to access rows
        # 2.1. Column is in original obs_names
        (
            np.array([2, 5, 8]),
            "cell2",
            True,
        ),
        # 2.2. Column is in original var.columns
        (
            np.array(["gene1", "gene2", "gene3"]),
            "gene_name",
            True,
        ),
    ],
)
def test_data_column_to_array(
    example_data,
    example_sample_metadata,
    example_feature_metadata,
    expected_array,
    column,
    transpose,
):
    """Test that the data_column_to_array function correctly extracts columns from both anndata and dataframe inputs, with optional transposition since it should work on obs and var dimensions."""
    # given
    adata = _to_anndata(example_data)
    apt.pp.add_metadata(adata, example_sample_metadata, axis=0, inplace=True)
    apt.pp.add_metadata(adata, example_feature_metadata, axis=1, inplace=True)

    # when
    array = data_column_to_array(adata, column) if not transpose else data_column_to_array(adata.transpose(), column)

    # then
    assert np.all(array == expected_array)


### Test data_index_to_array ###


@pytest.mark.parametrize(
    ("input_type", "dim_space", "expected"),
    [
        ("dataframe", "obs", np.array(["cell1", "cell2", "cell3"])),
        ("dataframe", "var", np.array(["G1", "G2", "G3"])),
        ("anndata", "obs", np.array(["cell1", "cell2", "cell3"])),
        ("anndata", "var", np.array(["G1", "G2", "G3"])),
    ],
)
def test_data_index_to_array(example_data, input_type, dim_space, expected):
    """Test that the data_index_to_array function correctly extracts the index from both anndata and dataframe inputs."""
    # given
    data = example_data if input_type == "dataframe" else _to_anndata(example_data)

    # when
    result = data_index_to_array(data, dim_space=dim_space)

    # then
    assert np.array_equal(result, expected)


def test_data_index_to_array_invalid_dim_space(example_data):
    """Test that providing an invalid dim_space raises a ValueError"""
    with pytest.raises(ValueError, match="dim_space must be"):
        data_index_to_array(example_data, dim_space="invalid")


def test_data_index_to_array_invalid_type():
    """Test that providing an invalid data type raises a TypeError"""
    with pytest.raises(TypeError, match="Expected pd.DataFrame or ad.AnnData"):
        data_index_to_array([1, 2, 3], dim_space="obs")


### Test subset_data ###


@pytest.mark.parametrize(
    ("input_type", "idxs", "expected_index", "expected_values"),
    [
        ("dataframe", [0, 2], ["cell1", "cell3"], [[1, 4, 7], [3, 6, 9]]),
        ("dataframe", [1], ["cell2"], [[2, 5, 8]]),
        ("anndata", [0, 2], ["cell1", "cell3"], [[1, 4, 7], [3, 6, 9]]),
        ("anndata", [1], ["cell2"], [[2, 5, 8]]),
    ],
)
def test_subset_data(example_data, input_type, idxs, expected_index, expected_values):
    """Test that the subset_data convenience function correctly subsets both anndata and dataframe inputs based on the provided indices."""
    # given
    data = example_data if input_type == "dataframe" else _to_anndata(example_data)

    # when
    result = subset_data(data, idxs)

    # then
    if isinstance(result, pd.DataFrame):
        pd.testing.assert_frame_equal(
            result,
            pd.DataFrame(expected_values, index=expected_index, columns=["G1", "G2", "G3"]),
        )
    else:
        assert list(result.obs_names) == expected_index
        np.testing.assert_allclose(result.X, expected_values)


def test_subset_data_returns_copy(example_data):
    """Test that the subset_data function returns a copy and does not mutate the original data."""
    # given
    df = example_data.copy()
    adata = _to_anndata(example_data)

    # when
    df_sub = subset_data(df, [0])
    adata_sub = subset_data(adata, [0])

    # then — mutating the subset must not affect the original
    df_sub.iloc[0, 0] = 999
    adata_sub.X[0, 0] = 999
    assert df.iloc[0, 0] != 999  # noqa: PLR2004
    assert adata.X[0, 0] != 999  # noqa: PLR2004


### Test coerce_to_dataframe ###


@pytest.fixture
def sample_dataframe():
    """Create a sample DataFrame for testing"""
    return pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [7, 8, 9]}, index=["row1", "row2", "row3"])


@pytest.fixture
def sample_anndata(sample_dataframe):
    """Create a sample AnnData object for testing"""
    # Create AnnData with X matrix and some obs data
    return ad.AnnData(
        X=sample_dataframe.values,
        obs=pd.DataFrame({"cell_type": ["type_A", "type_B", "type_C"]}, index=sample_dataframe.index),
        var=pd.DataFrame({"gene_name": sample_dataframe.columns.tolist()}, index=sample_dataframe.columns),
    )


@pytest.mark.parametrize(
    ("input_type", "expected_shape", "expected_columns"),
    [
        ("dataframe", (3, 3), ["A", "B", "C"]),  # DataFrame input
        ("anndata", (3, 4), ["A", "B", "C", "cell_type"]),  # AnnData input includes obs columns
    ],
)
def test_coerce_to_dataframe(
    sample_dataframe,
    sample_anndata,
    input_type,
    expected_shape,
    expected_columns,
):
    """Test that coerce_to_dataframe correctly handles DataFrame and AnnData inputs"""
    # given
    data = sample_dataframe if input_type == "dataframe" else sample_anndata

    # when
    result = coerce_to_dataframe(data)

    # then
    assert isinstance(result, pd.DataFrame)
    assert result.shape == expected_shape
    assert list(result.columns) == expected_columns

    # Check index is preserved
    assert list(result.index) == ["row1", "row2", "row3"]

    # Check data values for the main columns
    if input_type == "dataframe":
        pd.testing.assert_frame_equal(result, sample_dataframe)
    else:  # anndata
        # Check that X values are preserved
        pd.testing.assert_frame_equal(
            result[["A", "B", "C"]],
            pd.DataFrame(sample_anndata.X, index=sample_anndata.obs.index, columns=["A", "B", "C"]),
        )
        # Check that obs columns are included
        assert list(result["cell_type"]) == ["type_A", "type_B", "type_C"]


### Test _to_anndata ndarray branch ###


def test_to_anndata_from_ndarray():
    """Test that the _to_anndata helper function correctly converts a NumPy ndarray to an AnnData object."""
    # given
    arr = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    # when
    adata = _to_anndata(arr)

    # then
    assert np.array_equal(adata.X, arr)


### Test add_metadata validation branches ###


def test_add_metadata_empty_adata():
    """Test that add_metadata leaves an empty AnnData object unchanged and returns None."""
    # given
    adata = ad.AnnData(np.empty((0, 0)))
    md = pd.DataFrame({"x": []})

    # when
    result = apt.pp.add_metadata(adata, md, axis=0, inplace=True)

    # then
    assert result is None
    assert adata.shape == (0, 0)


@pytest.mark.parametrize(
    "bad_md",
    [
        # not a DataFrame
        {"col": [1, 2, 3]},
        # multi-level index
        pd.DataFrame(
            {"x": [1, 2, 3]},
            index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2), ("c", 3)]),
        ),
    ],
)
def test_add_metadata_bad_metadata_type(example_data, bad_md):
    """Test that add_metadata raises a TypeError when the metadata is not a valid DataFrame."""
    adata = _to_anndata(example_data)
    with pytest.raises(TypeError, match="metadata must be a pd.DataFrame"):
        apt.pp.add_metadata(adata, bad_md, axis=0, inplace=True)


def test_add_metadata_duplicated_metadata_index(example_data):
    """Test that add_metadata raises a ValueError when the metadata contains duplicated indices."""
    adata = _to_anndata(example_data)
    md = pd.DataFrame(
        {"cell_type": ["A", "B", "C"]},
        index=["cell1", "cell1", "cell3"],  # duplicate
    )
    with pytest.raises(ValueError, match="Duplicated metadata indices"):
        apt.pp.add_metadata(adata, md, axis=0, inplace=True)


### Test _filter_by_dict / _tuple_based_filter / _verify_filter_dict ###


def test_filter_by_dict_duplicated_indices():
    """Test that _filter_by_dict raises a ValueError when the DataFrame contains duplicated indices."""
    df = pd.DataFrame({"x": [1, 2, 3]}, index=["a", "a", "b"])
    with pytest.raises(ValueError, match="Duplicated indices"):
        _filter_by_dict(df, {"x": 1}, logic="and")


def test_filter_by_dict_invalid_logic():
    """Test that _filter_by_dict raises a ValueError when an unsupported logic is provided."""
    df = pd.DataFrame({"x": [1, 2, 3]}, index=["a", "b", "c"])
    with pytest.raises(ValueError, match="Supported logics"):
        _filter_by_dict(df, {"x": 1}, logic="xor")


@pytest.mark.parametrize(
    ("bad_tuple", "match"),
    [
        # length != 2
        ((1, 2, 3), "tuple of length 2"),
        # contains non-numeric, non-None value
        ((1, "x"), "numeric values or None"),
    ],
)
def test_tuple_based_filter_invalid_tuple(bad_tuple, match):
    """Test that _tuple_based_filter for ranges raises a ValueError when provided with an invalid tuple."""
    feature = pd.Series([1, 2, 3], index=["a", "b", "c"])
    with pytest.raises(ValueError, match=match):
        _tuple_based_filter(feature, bad_tuple)


def test_tuple_based_filter_non_numeric_feature():
    """Test that _tuple_based_filter raises a ValueError when the feature is non-numeric."""
    feature = pd.Series(["a", "b", "c"], index=["x", "y", "z"])
    with pytest.raises(ValueError, match="numeric features"):
        _tuple_based_filter(feature, (0, 1))


@pytest.mark.parametrize(
    ("bad_dict", "match"),
    [
        # non-string key
        ({1: "a"}, "Filter keys must be string"),
        # unknown column (key is a string, but not in data.columns and not "index")
        ({"missing_col": "a"}, "not found in data columns"),
        # bad value type (set is not str/number/list/tuple)
        ({"x": {"not", "allowed"}}, "must be of type str, number, list or tuple"),
    ],
)
def test_verify_filter_dict(bad_dict, match):
    """Test that _verify_filter_dict raises a ValueError when the filter dictionary is invalid."""
    df = pd.DataFrame({"x": [1, 2, 3]}, index=["a", "b", "c"])
    with pytest.raises(ValueError, match=match):
        _verify_filter_dict(bad_dict, df)


def test_filter_by_metadata_invalid_axis():
    """Test that filter_by_metadata raises a ValueError when an invalid axis is provided."""
    adata = _to_anndata(pd.DataFrame({"G1": [1.0, 2.0]}, index=["c1", "c2"]))
    with pytest.raises(ValueError, match="Invalid 'axis'"):
        apt.pp.filter_by_metadata(adata, {}, axis=2, inplace=False)


### Test data_column_to_array error branches ###


def test_data_column_to_array_dataframe_missing_column(example_data):
    """Test that data_column_to_array raises a ValueError when the column is missing in a DataFrame."""
    with pytest.raises(ValueError, match="not found in DataFrame"):
        data_column_to_array(example_data, "nonexistent")


def test_data_column_to_array_anndata_from_var_columns(example_data, example_feature_metadata):
    """Test that data_column_to_array correctly retrieves a column from adata.var.columns."""
    # given — `gene_name` lives only in adata.var.columns (not in var_names or obs.columns)
    adata = _to_anndata(example_data)
    apt.pp.add_metadata(adata, example_feature_metadata, axis=1, inplace=True)

    # when
    arr = data_column_to_array(adata, "gene_name")

    # then
    assert np.array_equal(arr, np.array(["gene1", "gene2", "gene3"]))


def test_data_column_to_array_anndata_not_found(example_data):
    """Test that data_column_to_array raises a ValueError when the column is not found in AnnData."""
    adata = _to_anndata(example_data)
    with pytest.raises(ValueError, match="not found in AnnData"):
        data_column_to_array(adata, "nonexistent")


def test_data_column_to_array_invalid_type():
    """Test that data_column_to_array raises a TypeError when the input is not a DataFrame or AnnData."""
    with pytest.raises(TypeError, match="Expected pd.DataFrame or ad.AnnData"):
        data_column_to_array([1, 2, 3], "x")


### Test _tolist ###


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        ("foo", ["foo"]),
        (1, [1]),
        ([], []),
        (["a", "b"], ["a", "b"]),
        (["a", "b", "c"], ["a", "b", "c"]),
        # only `list` passes through: a tuple is wrapped, not unpacked
        (("foo", "bar"), [("foo", "bar")]),
    ],
)
def test_tolist(obj, expected):
    """Test parametrized cases of _tolist for correctness"""
    assert _tolist(obj) == expected


### Test data_columns_to_df edge cases ###


def test_data_columns_to_df_anndata_columns_none(example_data):
    """Test that data_columns_to_df returns the whole X matrix when columns=None for an AnnData object."""
    adata = _to_anndata(example_data)

    # when
    result = data_columns_to_df(adata, columns=None)

    # then — `columns=None` returns the whole X matrix as a frame
    pd.testing.assert_frame_equal(
        result,
        pd.DataFrame(
            [[1, 4, 7], [2, 5, 8], [3, 6, 9]],
            index=["cell1", "cell2", "cell3"],
            columns=["G1", "G2", "G3"],
        ),
    )


def test_data_columns_to_df_invalid_type():
    """Test that data_columns_to_df raises a TypeError when the input is not a DataFrame or AnnData."""
    with pytest.raises(TypeError, match="Expected pd.DataFrame or ad.AnnData"):
        data_columns_to_df([1, 2, 3])


### Test scale_and_center unknown scaler ###


def test_scale_and_center_unknown_scaler(example_data):
    """Test that scale_and_center raises a NotImplementedError when an unknown scaler is provided."""
    adata = _to_anndata(example_data)
    with pytest.raises(NotImplementedError, match="Scaler .* not implemented"):
        apt.pp.scale_and_center(adata, scaler="unknown")


### Test _validate_adata_for_completeness_filter ###


def test_validate_completeness_not_anndata():
    """Test that _validate_adata_for_completeness_filter raises a TypeError when the input is not an AnnData object."""
    with pytest.raises(TypeError, match="adata must be an AnnData object"):
        _validate_adata_for_completeness_filter(pd.DataFrame({"x": [1, 2]}), action="drop", var_colname="x")


def test_validate_completeness_no_features():
    """Test that _validate_adata_for_completeness_filter raises a ValueError when there are no features."""
    adata = ad.AnnData(np.empty((3, 0)))
    with pytest.raises(ValueError, match="no features"):
        _validate_adata_for_completeness_filter(adata, action="drop", var_colname="x")


def test_validate_completeness_non_numeric_x():
    """Test that _validate_adata_for_completeness_filter raises a ValueError when the feature is non-numeric."""
    adata = ad.AnnData(np.array([["a", "b"], ["c", "d"]], dtype=object))
    with pytest.raises(ValueError, match="must be numeric"):
        _validate_adata_for_completeness_filter(adata, action="drop", var_colname="x")


def test_validate_completeness_duplicated_obs():
    """Test that _validate_adata_for_completeness_filter raises a ValueError when there are duplicated observation indices."""
    df = pd.DataFrame({"G1": [1.0, 2.0]}, index=["dup", "dup"])
    adata = _to_anndata(df)
    with pytest.raises(ValueError, match="Duplicated indices"):
        _validate_adata_for_completeness_filter(adata, action="drop", var_colname="x")


def test_validate_completeness_invalid_action():
    """Test that _validate_adata_for_completeness_filter raises a ValueError when the action is invalid."""
    adata = _to_anndata(pd.DataFrame({"G1": [1.0, 2.0]}, index=["c1", "c2"]))
    with pytest.raises(ValueError, match="must be 'flag' or 'drop'"):
        _validate_adata_for_completeness_filter(adata, action="bogus", var_colname="x")


### Test filter_data_completeness error branches ###


def test_filter_data_completeness_unknown_group(data_test_completeness_filter):
    """Test that filter_data_completeness raises a ValueError when the specified group is not found in the group column."""
    with pytest.raises(ValueError, match="not found in"):
        apt.pp.filter_data_completeness(
            data_test_completeness_filter,
            max_missing_fraction=0.5,
            group_column="batch",
            groups=["nonexistent_batch"],
            inplace=False,
        )


### Test the `inplace` argument of shape-changing functions on actual objects and views ###


@pytest.fixture
def adata_with_missing_values() -> ad.AnnData:
    """AnnData with missing values in the data and the metadata, and a layer"""
    X = np.array(
        [
            [1.0, np.nan, 3.0, 4.0, np.nan],
            [2.0, 2.0, np.nan, 5.0, np.nan],
            [3.0, 3.0, 3.0, np.nan, np.nan],
            [4.0, 4.0, 4.0, 4.0, 1.0],
            [5.0, np.nan, 5.0, 5.0, np.nan],
            [6.0, 6.0, 6.0, 6.0, 2.0],
        ]
    )
    obs = pd.DataFrame(
        {
            "batch": ["a", "a", "b", np.nan, np.nan, "c"],
            "condition": ["ctrl", "treat", "ctrl", np.nan, "treat", "ctrl"],
        },
        index=[f"s{i}" for i in range(1, 7)],
    )
    var = pd.DataFrame({"score": [0.1, np.nan, 0.7, 0.3, 0.9]}, index=[f"f{i}" for i in range(1, 6)])
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.layers["raw"] = X * 2
    return adata


def _assert_inplace_false_returns_modified_copy(
    func: Callable, parent: ad.AnnData, kwargs: dict, *, as_view: bool
) -> None:
    """Helper function to assert that function does not return views

    Assert that `inplace=False` returns a modified copy that is not a view
    and leaves the input and its parent unchanged.
    """
    adata = parent[:5] if as_view else parent
    adata_before = adata.copy()
    parent_before = parent.copy()

    result = func(adata, **kwargs, inplace=False)

    assert not result.is_view
    with pytest.raises(AssertionError):
        assert_adata_equal(result, adata_before)
    assert adata.is_view == as_view
    assert_adata_equal(adata, adata_before)
    assert_adata_equal(parent, parent_before)


def _assert_inplace_true_matches_inplace_false(
    func: Callable, parent: ad.AnnData, kwargs: dict, *, as_view: bool
) -> None:
    """Helper function to validate inplace behavior

    Assert that `inplace=True` returns None and modifies the input to match the `inplace=False` result.
    A view input becomes an actual object and its parent stays unchanged.
    """
    adata = parent[:5] if as_view else parent
    expected = func(adata, **kwargs, inplace=False)
    parent_before = parent.copy()

    result = func(adata, **kwargs, inplace=True)

    assert result is None
    assert not adata.is_view
    assert_adata_equal(adata, expected)
    if as_view:
        assert_adata_equal(parent, parent_before)


@pytest.mark.parametrize("as_view", [False, True])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"filter_dict": {"condition": ["ctrl"]}, "axis": 0},
        {"filter_dict": {"score": (None, 0.5)}, "axis": 1, "action": "drop"},
    ],
)
def test_filter_by_metadata_inplace(adata_with_missing_values, kwargs, as_view):
    """Test that `filter_by_metadata` respects `inplace` when filtering obs and var of actual objects and views.

    With `inplace=False`, it returns a modified copy that is not a view. With `inplace=True`, it returns None and
    modifies the input. In both cases, the parent of a view stays unchanged.
    """
    _assert_inplace_false_returns_modified_copy(
        apt.pp.filter_by_metadata, adata_with_missing_values, kwargs, as_view=as_view
    )
    _assert_inplace_true_matches_inplace_false(
        apt.pp.filter_by_metadata, adata_with_missing_values, kwargs, as_view=as_view
    )


# Writing metadata to a view initializes it as an actual object, which anndata reports with a warning
@pytest.mark.filterwarnings("ignore::anndata.ImplicitModificationWarning")
@pytest.mark.parametrize("as_view", [False, True])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_missing_fraction": 0.3, "action": "flag"},
        {"max_missing_fraction": 0.3, "action": "drop"},
        {"max_missing_count": 0, "group_column": "batch", "keep_strategy": "all", "action": "drop"},
    ],
)
def test_filter_data_completeness_inplace(adata_with_missing_values, kwargs, as_view):
    """Test that `filter_data_completeness` respects `inplace` when flagging and dropping features of actual objects and views.

    With `inplace=False`, it returns a modified copy that is not a view. With `inplace=True`, it returns None and
    modifies the input. In both cases, the parent of a view stays unchanged.
    """
    _assert_inplace_false_returns_modified_copy(
        apt.pp.filter_data_completeness, adata_with_missing_values, kwargs, as_view=as_view
    )
    _assert_inplace_true_matches_inplace_false(
        apt.pp.filter_data_completeness, adata_with_missing_values, kwargs, as_view=as_view
    )


# Writing metadata to a view initializes it as an actual object, which anndata reports with a warning
@pytest.mark.filterwarnings("ignore::anndata.ImplicitModificationWarning")
@pytest.mark.filterwarnings("ignore:pp.add_metadata:UserWarning")
@pytest.mark.parametrize("as_view", [False, True])
@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "incoming_metadata": pd.DataFrame({"age": [30, np.nan, 50, 60]}, index=["s1", "s2", "s4", "s6"]),
            "axis": 0,
            "keep_existing_metadata": True,
        },
        {
            "incoming_metadata": pd.DataFrame({"gene": ["g1", None, "g4"]}, index=["f1", "f2", "f4"]),
            "axis": 1,
            "keep_data_shape": True,
        },
    ],
)
def test_add_metadata_inplace(adata_with_missing_values, kwargs, as_view):
    """Test that `add_metadata` respects `inplace` for inner and left joins on actual objects and views.

    With `inplace=False`, it returns a modified copy that is not a view. With `inplace=True`, it returns None and
    modifies the input. In both cases, the parent of a view stays unchanged.
    """
    _assert_inplace_false_returns_modified_copy(apt.pp.add_metadata, adata_with_missing_values, kwargs, as_view=as_view)
    _assert_inplace_true_matches_inplace_false(apt.pp.add_metadata, adata_with_missing_values, kwargs, as_view=as_view)


def test_filter_by_metadata_copy_does_not_write_through(adata_with_missing_values):
    """Modifying the result of `filter_by_metadata(..., inplace=False)` inplace leaves the original object unchanged."""
    parent_before = adata_with_missing_values.copy()
    filtered = apt.pp.filter_by_metadata(adata_with_missing_values, {"condition": "ctrl"}, axis=0, inplace=False)

    apt.pp.nanlog(filtered)

    assert_adata_equal(adata_with_missing_values, parent_before)
