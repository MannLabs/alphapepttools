<p align="center">
  <img src="https://raw.githubusercontent.com/MannLabs/alphapepttools/main/docs/_static/logo/alphapepttools.svg" alt="alphapepttools logo" width="25%">
</p>

# alphapepttools

![PyPI - Version](https://img.shields.io/pypi/v/alphapepttools)
[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]
[![Preprint][badge-preprint]][preprint]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/MannLabs/alphapepttools/test.yaml?branch=main
[badge-docs]: https://github.com/MannLabs/alphapepttools/actions/workflows/docs.yaml/badge.svg
[badge-preprint]: https://img.shields.io/badge/preprint-bioRxiv-b31b1b

Search- and quantification-engine agnostic downstream processing of proteomics data

> [!TIP]
> Our [preprint is out now][preprint]!

## `alphapepttools` was made to make your life in proteomics easier!

Functionalities are intended to be as close to pure python as possible, avoiding closed end-to-end implementations, which is reflected in several design choices:

1. AnnData is used in favor of a custom data class to enable interoperability with any other tool from the Scverse.
2. matplotlib _Axes_ and _Figure_ instances are used for visualization, giving the user full autonomy to layer on custom visualizations with searborn, matplotlib, or any other compatible visualization package.
3. Statistical and preprocessing functions are standalone and set with strong defaults, meaning that any function can be used outside of the `alphapepttools` context.

### Design choices of `alphapepttools`:

- **Data handling**: `AnnData` was chosen as a data container for two main reasons:
    1. For presenting a lightweight, powerful solution to a fundamental challenge with dataframes, which is keeping numerical data and metadata aligned together at all times. Using dataframes, the options are to either include non-numeric metadata columns in the dataframe (complicating data operations) or to add cumbersome multi-level indices and
    2. For their compatibility with the Scverse, Scanpy and all associated tools, essentially removing the barrier between proteomics and transcriptomics data analysis and enabling multi-omics analyses.
- **Plotting**: Inspired by the [`stylia`] package, `alphapepttools` aims to provide a consistent and aesthetically pleasing visual experience for all plots. A core component of this implementation is the fact that `create_figure` returns subplots as an iterable data structure, meaning that once the basic layout of a plot is decided, users simply jump from one plot window to the next and populate each one with figure elements.
- **Standardization**: A key consideration of this package is the loading of proteomics data, the biggest painpoint of which is the nonstandard output of various proteomic search engines. By building on `alphabase`, we handle this complexity early and provide the user with AnnData objects containing either proteins or precursors, where the familiar Pandas DataFrame is always just a '`df = adata.to_df().join(adata.obs)`' away.

[`stylia`]: https://github.com/ersilia-os/stylia.git

## Getting started

Please refer to the [documentation][],
in particular, the [API documentation][].

## Installation

You need to have Python 3.12 or newer installed on your system (Linux/MacOS/Windows).
If you don't have Python installed, we recommend installing [Mambaforge][].

There are several alternative options to install alphapepttools:

1. Install the latest release of `alphapepttools` from [PyPI](https://pypi.org/project/alphapepttools/):

```bash
pip install alphapepttools
```

<!-- TODO: Remove once h5py publishes Python 3.15 wheels on PyPI (https://github.com/h5py/h5py/issues/2993) -->
> [!WARNING]
> **Python 3.15:** install with
>
> ```bash
> pip install --extra-index-url https://scverse.org/h5py-abi3-index/simple/ alphapepttools
> ```
>
> This works on Linux x86_64, macOS arm64 and Windows. On other platforms, install `h5py` from conda-forge first.

As the package is still under development, consider installing the latest development version with the latest changes, features, and bug fixes:

2. Development version

```bash
pip install git+https://github.com/MannLabs/alphapepttools.git@main
```

For a full list of dependencies, see the dependencies section in the [pyproject.toml](https://github.com/MannLabs/alphapepttools/blob/main/pyproject.toml).
Installation should take less than 5 minutes.

### Installation extras

Depending on your use case, you might want to install specific versions of packages or additional dependencies.

If you want to use `alphapepttools` in an isolated environment and enforce stringent dependencies, you can install the stable version:

```bash
pip install "alphapepttools[stable]"
```

Note that this installs only a subset of alphapepttools functionality, as it misses
the `alphaquant` and `inmoose` packages (required for advanced differential expression analysis).
If you encounter a respective warning, you need to install the `full` extra option

```bash
pip install "alphapepttools[full]"  # or [full-stable]
```

or install the respective packages manually.

For development purposes like running tests, pre-commit hooks, and building the documentation locally, install the optional development dependencies:

```bash
git clone https://github.com/MannLabs/alphapepttools.git && cd alphapepttools
pip install -e ".[test, dev]"
```

## Release notes

See the [GitHub Release page](https://github.com/MannLabs/alphapepttools/releases).

## Developer Guide

This document gathers information on how to develop and contribute to the alphapepttools project.

### Release process

#### Tagging of changes

In order to have release notes automatically generated, changes need to be tagged with labels.
The following labels are used (should be safe-explanatory):
`breaking-change`, `bug`, `enhancement`.

#### Release a new version

The version number is derived from git tags. Publishing a GitHub release with a `vX.Y.Z` tag builds the package and uploads it to PyPI.
See [Publishing a release](https://alphapepttools.readthedocs.io/en/latest/contributing.html#publishing-a-release) in the contributing guide for step-by-step instructions.

## Contact

For questions and help requests, you can reach out in the [scverse discourse][].
If you found a bug, please use the [issue tracker][].

## Citation

> Brennsteiner, V., Diedrich, L. et al.
> [_AlphaPeptTools: scverse-native analysis of mass spectrometry-based proteomics_][preprint] (preprint), bioRxiv (2026).

[mambaforge]: https://github.com/conda-forge/miniforge#mambaforge
[scverse discourse]: https://discourse.scverse.org/
[issue tracker]: https://github.com/MannLabs/alphapepttools/issues
[tests]: https://github.com/MannLabs/alphapepttools/actions/workflows/test.yml
[preprint]: https://www.biorxiv.org/content/10.64898/2026.09.11.750886v1

<!-- TODO: Change documentation pages back to readthedocs upon public release -->
<!-- [documentation]: https://alphapepttools.readthedocs.io -->
<!-- [changelog]: https://alphapepttools.readthedocs.io/en/latest/changelog.html -->
<!-- [api documentation]: https://alphapepttools.readthedocs.io/en/latest/api.html -->

[documentation]: https://mannlabs.github.io/alphapepttools/index.html
[changelog]: https://github.com/MannLabs/alphapepttools/releases
[api documentation]: https://mannlabs.github.io/alphapepttools/api.html
[pypi]: https://pypi.org/project/alphapepttools
