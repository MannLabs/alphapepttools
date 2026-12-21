from typing import Any

import anndata as ad
import pandas as pd
from alphabase.pg_reader import pg_reader_provider

SAMPLE_ID_NAME: str = "sample_id"


def read_pg_table(
    path: str,
    search_engine: str,
    *,
    additional_column_mapping: dict[str, Any] | None = None,
    **reader_provider_kwargs,
) -> ad.AnnData:
    """Read protein group table to the :class:`anndata.AnnData` format

    Read (features x observations) protein group matrices from proteomics search engines into
    the :class:`anndata.AnnData` format (observations x features). Per default,
    raw intensities are returned, which can be modified dependening on the search engine.
    If a single unique feature index could be derived from the input, the function
    will assign it as var index. Otherwise, an ascending integer var index will be used.

    Supported formats include

        - AlphaDIA (`alphadia`)
        - AlphaPept (`alphapept`, csv+hdf)
        - DIANN (`diann`)
        - MaxQuant (`maxquant`)
        - Spectronaut (`spectronaut`, parquet + tsv)
        - FragPipe (`fragpipe`)

    See `alphabase.pg_reader` module for more information

    Parameters
    ----------
    path
        Path to protein group matrix
    search_engine
        Name of engine output, pass the method name of the corresponding reader.
    additional_column_mapping
        Extend the default mapping of protein group table columns to standardized alphabase columns with custom columns.
        Passed as a dictionary of mapping the new column key to the corresponding columns in the
        search engine protein group table (values)
    reader_provider_kwargs
        Passed to :meth:`alphabase.pg_reader.pg_reader.PGReaderProvider.get_reader`, especially:

        - column_mapping
            A dictionary of mapping alphabase columns (keys) to the corresponding columns in the other
            search engine (values). If `None` will be loaded from the `column_mapping` key of the respective
            search engine in `pg_reader.yaml`.
        - measurement_regex
            Regular expression that identifies correct measurement type. Only relevant if PG matrix contains multiple
            measurement types. For example, alphapept returns the raw protein intensity per sample in column `A` and the
            LFQ corrected value in `A_LFQ`. If `None` loads raw intensities.

    Returns
    -------
    :class:`anndata.AnnData`
        AnnData object that can be further processed with scVerse packages.

        - adata.X
            Stores values of the intensity columns in the report of shape observations x features
        - adata.obs
            Stores observations with protein group matrix sample names as `sample_id` column.
        - adata.var
            Stores features and feature metadata.

    Example
    -------

    .. code-block:: python

        import alphapepttools as apt

        alphadia_path = ...
        adata = apt.io.read_pg_table(alphadia_path, search_engine="alphadia")

        maxquant_path = ...
        # Read LFQ values from MaxQuant report
        adata = apt.io.read_pg_table(maxquant_path, search_engine="maxquant", measurement_regex="lfq")

    If a specific column is missing in the output, you can add it via the `add_column_mapping` argument:

    .. code-block:: python

        # Spectronaut reports can contain custom columns, they might be missing in the alphabase default mapping
        spectronaut_path = ...
        apt.io.read_pg_table(
            spectronaut_path, search_engine="spectronaut", additional_column_mapping={"new_name": "name_in_pg_table"}
        )

    Read Protein groups MaxLFQ intensities from a FragPipe protein table:

    .. code-block:: python

        fragpipe_path = "path/to/combined_protein.tsv"
        adata = at.io.read_pg_table(fragpipe_path, search_engine="fragpipe", measurement_regex="lfq")

    Read other FragPipe feature tables, such as `combined_peptide.tsv`, by passing a custom `column_mapping`.
    The first column in the mapping is used as the feature index (`adata.var_names`) if its values are unique:

    .. code-block:: python

        fragpipe_peptide_path = "path/to/combined_peptide.tsv"
        adata_peptides = at.io.read_pg_table(
            fragpipe_peptide_path,
            search_engine="fragpipe",
            measurement_regex="lfq",
            column_mapping={
                "peptide": "Peptide Sequence",
                "proteins": "Entry Name",
                "uniprot_ids": "Protein ID",
            },
        )

    Get available regular expressions

    .. code-block:: python

        from alphabase.pg_reader import pg_reader_provider

        alphapept_reader = pg_reader_provider.get_reader("alphapept")
        alphapept_reader.get_preconfigured_regex()
        > {'raw': '^.*(?<!_LFQ)$', 'lfq': '_LFQ$'}

    See Also
    --------
    :mod:`alphabase.pg_reader.pg_reader`
    """
    reader = pg_reader_provider.get_reader(search_engine, **reader_provider_kwargs)

    if additional_column_mapping is not None:
        reader.add_column_mapping(additional_column_mapping)

    # Features x Observations
    df = reader.import_file(path)

    # TODO: set "preferred feature column" in alphabase for each reader and use here, for now just check for first level uniqueness
    if df.index.get_level_values(0).is_unique:
        if df.index.nlevels > 1:
            # Unique index with more index columns to use as var columns
            var_df = df.index.to_frame(index=False).iloc[:, 1:]
            var_df.index = df.index.get_level_values(0)
        else:
            # Single unique index to use as var index
            var_df = pd.DataFrame(index=df.index)
    else:
        # No unique index, convert all index levels to columns and use integer index
        var_df = df.index.to_frame(index=False)

    # Observations x Features
    return ad.AnnData(X=df.to_numpy().T, var=var_df, obs=pd.DataFrame(index=df.columns))
