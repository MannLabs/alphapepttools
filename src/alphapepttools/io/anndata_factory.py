"""Factory class to convert PSM DataFrames to AnnData format."""

from typing import Any, Literal

import anndata as ad
import pandas as pd
from alphabase.psm_reader import PSMReaderBase
from alphabase.psm_reader.psm_reader import psm_reader_provider

from alphapepttools.io.reader_columns import FEATURE_LEVEL_CONFIG
from alphapepttools.pp.data import add_metadata


class AnnDataFactory:
    """Factory class to convert AlphaBase PSM DataFrames to AnnData format."""

    def __init__(
        self,
        psm_df: pd.DataFrame,
    ):
        """Initialize AnnDataFactory.

        This is a way to process any dataframe with the AnnDataFactory class,
        however the default use-case is to call it in the context of the psm_reader
        function, operating on alphabase-standardized column names (handled by from_files).

        Parameters
        ----------
        psm_df
            Dataframe containing precursor intensity, sample_id and feature_id columns in a longtable

        Examples
        --------
        >>> from alphapepttools.io.anndata_factory import AnnDataFactory
        >>> df = pd.DataFrame(
        ...     {
        ...         "raw_name": ["sample1", "sample1", "sample2", "sample2"],
        ...         "protein_group": ["PROT1", "PROT2", "PROT1", "PROT2"],
        ...         "intensity": [100.5, 200.3, 150.2, 180.7],
        ...     }
        ... )
        >>> factory = AnnDataFactory(psm_df=df)

        Create the AnnData object. The columns of this table do not have the default names, so they are passed explicitly:

        >>> adata = factory.create_anndata(
        ...     intensity_column="intensity", sample_id_column="raw_name", feature_id_column="protein_group"
        ... )
        >>> adata.to_df()
        protein_group  PROT1  PROT2
        raw_name
        sample1        100.5  200.3
        sample2        150.2  180.7

        """
        self._psm_df = psm_df

    def _add_metadata_from_columns(
        self,
        adata: ad.AnnData,
        columns: str | list[str] | None,
        index_column: str,
        axis: int,
    ) -> ad.AnnData:
        """Add metadata to AnnData object from specified columns.

        Parameters
        ----------
        adata
            AnnData object to add metadata to
        columns
            Columns to extract as metadata
        index_column
            Column to use as index
        axis
            0 for obs (samples), 1 for var (features)

        Returns
        -------
        AnnData object with added metadata
        """
        if columns is None:
            return adata

        # Normalize to list and create a copy to avoid mutating caller's input
        columns = [columns] if isinstance(columns, str) else list(columns)

        if index_column not in columns:
            columns.append(index_column)

        # Set index first, then drop duplicates based on index only
        metadata = self._psm_df[columns].set_index(index_column, drop=True)
        metadata.index.name = None
        metadata = metadata[~metadata.index.duplicated(keep="first")]

        add_metadata(
            adata=adata,
            incoming_metadata=metadata,
            axis=axis,
            keep_data_shape=True,
            verbose=False,
        )
        return adata

    def create_anndata(
        self,
        level: Literal["proteins", "genes", "peptides", "precursors"] = "proteins",
        *,
        intensity_column: str | None = None,
        sample_id_column: str | None = None,
        feature_id_column: str | None = None,
        var_columns: str | list[str] | None = None,
        obs_columns: str | list[str] | None = None,
    ) -> ad.AnnData:
        """Create AnnData object from PSM DataFrame.

        Parameters
        ----------
        level
            Level of quantification to read.
        intensity_column
            Name of the standardized column storing intensity data. Default is taken from `alphapepttools.io.reader_columns.FEATURE_LEVEL_CONFIG` from the respective level.
        sample_id_column
            Name of the standardized column storing sample ids. Default is taken from `alphapepttools.io.reader_columns.FEATURE_LEVEL_CONFIG`.
        feature_id_column
            Name of the standardized column storing feature ids. Default is taken from `alphapepttools.io.reader_columns.FEATURE_LEVEL_CONFIG` from the respective level.
        var_columns
            Additional standardized columns to include in `var` of the AnnData object, by default None.
        obs_columns
            Additional standardized columns to include in `obs` of the AnnData object, by default None.

        Returns
        -------
        AnnData object where:
        - obs (rows) are samples
        - var (columns) are features (e.g., proteins, peptides, or genes)
        - X contains intensity values

        Examples
        --------
        Create sample data with metadata:

        >>> from alphapepttools.io.anndata_factory import AnnDataFactory
        >>> df = pd.DataFrame(
        ...     {
        ...         "raw_name": ["sample1"] * 3 + ["sample2"] * 3,
        ...         "protein_group": ["PROT1", "PROT2", "PROT3"] * 2,
        ...         "intensity": [100, 200, 150, 120, 210, 160],
        ...         "gene_names": ["GENE1", "GENE2", "GENE3"] * 2,
        ...         "condition": ["control"] * 3 + ["treated"] * 3,
        ...     }
        ... )
        >>> factory = AnnDataFactory(psm_df=df)

        Create AnnData with metadata: gene names are added to `var`, the condition to `obs`:

        >>> adata = factory.create_anndata(
        ...     intensity_column="intensity",
        ...     sample_id_column="raw_name",
        ...     feature_id_column="protein_group",
        ...     var_columns=["gene_names"],
        ...     obs_columns=["condition"],
        ... )
        >>> adata.var
                      gene_names
        protein_group
        PROT1              GENE1
        PROT2              GENE2
        PROT3              GENE3
        >>> adata.obs
                 condition
        raw_name
        sample1    control
        sample2    treated

        """
        # Get defaults for this reader/level, user input overrides
        defaults = FEATURE_LEVEL_CONFIG.get(level, {})
        intensity_column = intensity_column or defaults.get("intensity_column")
        feature_id_column = feature_id_column or defaults.get("feature_id_column")
        sample_id_column = sample_id_column or defaults.get("sample_id_column")

        # Validate that all required columns are present
        if intensity_column is None:
            msg = f"intensity_column is required but not provided and no default found for level='{level}'. Please explicitly set `intensity_column`"
            raise ValueError(msg)
        if feature_id_column is None:
            msg = f"feature_id_column is required but not provided and no default found for level='{level}'. Please explicitly set `feature_id_column`"
            raise ValueError(msg)
        if sample_id_column is None:
            msg = f"sample_id_column is required but not provided and no default found for level='{level}'. Please explicitly set `sample_id_column`"
            raise ValueError(msg)

        # Create pivot table: raw names x proteins with intensity values
        pivot_df = pd.pivot_table(
            self._psm_df,
            index=sample_id_column,
            columns=feature_id_column,
            values=intensity_column,
            aggfunc="first",  # DataFrameGroupBy.first -> will skip NA
            dropna=False,
        )

        # Create Nxp AnnData object where N=raw names and p=features (e.g. proteins)
        adata = ad.AnnData(
            X=pivot_df.values,
            obs=pd.DataFrame(index=pivot_df.index),
            var=pd.DataFrame(index=pivot_df.columns),
        )

        # Extract additional metadata if needed
        adata = self._add_metadata_from_columns(adata, var_columns, feature_id_column, axis=1)
        return self._add_metadata_from_columns(adata, obs_columns, sample_id_column, axis=0)

    @classmethod
    def _get_reader_configuration(cls, reader_type: str) -> dict[str, Any]:
        """Get reader-specific configuration for mapping PSMs to anndata."""
        reader_configs = {
            "diann": {
                # Stringent filtering.
                # Defaults to filters by Q value, Library Q value, Global Q value if MBR is active
                "filter_first_search_fdr": True,
                "filter_second_search_fdr": True,
            }
        }
        return reader_configs.get(reader_type, {})

    @classmethod
    def from_files(
        cls,
        file_paths: str | list[str],
        reader_type: str,
        *,
        additional_columns: list[str] | None = None,
        **reader_kwargs,
    ) -> "AnnDataFactory":
        """Create AnnDataFactory from PSM files.

        Parameters
        ----------
        file_paths
            Path(s) to PSM file(s)
        reader_type
            Type of PSM reader to use.
        additional_columns
            Names of additional columns from the PSM report to retain for experiment-specific metadata.
            These columns might be added to the created AnnData object as additional annotations.
        **reader_kwargs
            Additional arguments passed to PSM reader

        Returns
        -------
        Initialized AnnDataFactory instance

        Examples
        --------
        The examples are not executed by doctest, as they require a DIA-NN report on disk.

        Load DIA-NN data at protein level, assuming a report called "report.tsv" exists in the current directory:

        >>> factory = apt.io.AnnDataFactory.from_files("report.tsv", reader_type="diann")  # doctest: +SKIP
        >>> adata = factory.create_anndata(level="proteins")  # doctest: +SKIP

        Load additional columns. Columns that are not standardized by alphabase can be specified via
        `additional_columns`. Here, the non-default intensity column "Precursor.Quantity" is used, and charge and
        stripped sequence are added to `var` via their alphabase-standardized column names:

        >>> factory = apt.io.AnnDataFactory.from_files(  # doctest: +SKIP
        ...     "report.tsv",
        ...     reader_type="diann",
        ...     additional_columns=["Precursor.Quantity"],
        ... )
        >>> adata = factory.create_anndata(  # doctest: +SKIP
        ...     level="precursors",
        ...     intensity_column="Precursor.Quantity",
        ...     var_columns=["charge", "sequence"],
        ... )

        """
        # Set default configurations if they are not passed to the function
        reader_config = cls._get_reader_configuration(reader_type)
        for key, value in reader_config.items():
            if key not in reader_kwargs:
                reader_kwargs[key] = value

        reader: PSMReaderBase = psm_reader_provider.get_reader(reader_type, **reader_kwargs)

        # Allow users to add custom columns
        if additional_columns is not None:
            reader.add_column_mapping({col: col for col in additional_columns})
        psm_df = reader.load(file_paths)

        return cls(psm_df)
