# Contributing guide

Scanpy provides extensive [developer documentation][scanpy developer guide], most of which applies to this project, too.
This document will not reproduce the entire content from there.
Instead, it aims at summarizing the most important information to get you started on contributing.

We assume that you are already familiar with git and with making pull requests on GitHub.
If not, please refer to the [scanpy developer guide][].

[scanpy developer guide]: https://scanpy.scverse.org/page/dev/

## Installing dev dependencies

In addition to the packages needed to _use_ this package,
you need additional python packages to [run tests](#writing-tests) and [build the documentation](#docs-building).

:::::{tab-set}
::::{tab-item} Hatch
:sync: hatch

The easiest way is to get familiar with [hatch environments][], with which these tasks are simply:

```bash
hatch test  # defined in the table [tool.hatch.envs.hatch-test] in pyproject.toml
hatch run docs:build  # defined in the table [tool.hatch.envs.docs]
```

::::

::::{tab-item} uv
:sync: uv

A popular choice for managing virtual environments is [uv][].
The main disadvantage compared to hatch is that it supports only a single environment per project at a time,
which requires you to mix the dependencies for running tests and building docs.
This can have undesired side-effects,
such as requiring to install a lower version of a library your project depends on,
only because an outdated sphinx plugin pins an older version.

To initialize a virtual environment in the `.venv` directory of your project, simply run

```bash
uv sync --extra dev --extra test --extra doc
```

::::

::::{tab-item} Pip
:sync: pip

If you prefer managing environments manually, you can use `pip`:

```bash
cd alphapepttools
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,test,doc]"
```

::::
:::::

[hatch environments]: https://hatch.pypa.io/latest/tutorials/environment/basic-usage/
[uv]: https://docs.astral.sh/uv/

## Handling anndata objects

The central data structure of `alphapepttools` is the `anndata.AnnData` object. All public functions should be compatible with `anndata.AnnData`. We default to in-place modification, i.e., functions return `None` and act directly on the passed `anndata.AnnData` object.

Functions that let users choose between modifying the object and returning a result control this behaviour with the single keyword `inplace`, which defaults to `True`. What a function returns with `inplace=False` depends on the kind of function: functions [acting on omics measurements](#acting-on-omics-measurements) return a modified copy of the `anndata.AnnData` object, while functions [generating summary statistics](#generating-summary-statistics-from-anndata-object) return a `pandas.DataFrame`.

### Acting on omics measurements

Functions that act on the measurement data (`.X`, `.layers[...]`) in the anndata object (typically in the `.pp` and `.tl` modules) or change the object's shape (e.g., filtering operations) _MUST_ use the following call signature:

```python
alphapepttools.pp.func(adata: ad.AnnData, ..., *, layer: str | None = None, inplace: bool = True) -> ad.AnnData | None:
...

alphapepttools.tl.func(adata: ad.AnnData, ..., *, layer: str | None = None, inplace: bool = True) -> ad.AnnData | None:
  ...

```

**Layer modification** This means that they take an `anndata.AnnData` object and modify/update a specific measurement layer in the object. Per default (`None`), this will be the `anndata.AnnData.X` attribute, otherwise the specified layer.

**Modification inplace** Per default, the `anndata.AnnData` object is modified inplace (`inplace=True`), this means that the current object is updated and the function returns `None`. If `inplace=False`, an updated copy of the object is returned and the original object remains unchanged.

#### Examples

Default behaviour:

```python
adata.layers["original"] = adata.X.copy()

return_value = alphapepttools.pp.func(adata)
assert return_value is None
assert not np.array_equal(adata.X, adata.layers["original"])
```

Act on a specific layer

```python
adata.layers["original"] = adata.X.copy()
adata.layers["new_layer"] = adata.X.copy()

return_value = alphapepttools.pp.func(adata, layer="new_layer")
assert return_value is None

# adata.X is unchanged
assert np.array_equal(adata.X, adata.layers["original"])

# New layer is changed
assert not np.array_equal(adata.layers["new_layer"], adata.layers["original"])
```

Return an updated copy

```python
adata_original = adata.copy()
adata_new = alphapepttools.pp.func(adata, inplace=False)
# Returns an updated anndata object
assert not np.array_equal(adata.X, adata_new.X)

# The original anndata remains unchanged
assert np.array_equal(adata.X, adata_original.X)
```

### Generating summary statistics from anndata object

Functions that generate new summary statistics and do not act on the measurement layers `.X`/`.layers` (e.g., differential expression analysis results or summary metrics; typically in the `.tl` and `.metrics` modules) _SHOULD_ store the results in place in the anndata object. They _MAY_ additionally allow users to return the results as a `pandas.DataFrame` by exposing an `inplace` argument. Functions that expose `inplace` _MUST_ default it to `True` and use the following call signature:

```python
alphapepttools.tl.func(adata: ad.AnnData, ..., *, layer: str | None = None, inplace: bool = True) -> pd.DataFrame | None:
  ...

alphapepttools.metrics.func(adata: ad.AnnData, ..., *, layer: str | None = None, inplace: bool = True) -> pd.DataFrame | None:
  ...
```

With `inplace=True` (default), the result is written to a non-measurement slot of the anndata object (`.obs`, `.var`, `.obsm`, `.varm`, `.uns`) and the function returns `None`; with `inplace=False`, the result is returned as a `pandas.DataFrame` and the anndata object is left unchanged.

The two outcomes are exclusive: a function _MUST NOT_ both store the result in the anndata object and return it.

#### Examples

```python
# The result is returned and the anndata object is left untouched
result = alphapepttools.tl.func(adata, ..., key_added="result", inplace=False)
assert isinstance(result, pd.DataFrame)

# The result is stored in the anndata object and nothing is returned
result = alphapepttools.tl.func(adata, ..., key_added="result", inplace=True)
assert result is None
```

## Code-style

This package uses [pre-commit][] to enforce consistent code-styles.
On every commit, pre-commit checks will either automatically fix issues with the code, or raise an error message.

To enable pre-commit locally, simply run

```bash
pre-commit install
```

in the root of the repository.
Pre-commit will automatically download all dependencies when it is run for the first time.

<!--
DECISION: we don't want to use pre-commit.ci for the moment.

Alternatively, you can rely on the [pre-commit.ci][] service enabled on GitHub.
If you didn't run `pre-commit` before pushing changes to GitHub it will automatically commit fixes to your pull request, or show an error message.

If pre-commit.ci added a commit on a branch you still have been working on locally, simply use

```bash
git pull --rebase
```

to integrate the changes into yours.
While the [pre-commit.ci][] is useful, we strongly encourage installing and running pre-commit locally first to understand its usage.

[pre-commit.ci]: https://pre-commit.ci/
-->

Finally, most editors have an _autoformat on save_ feature.
Consider enabling this option for [ruff][ruff-editors] and [biome][biome-editors].

[pre-commit]: https://pre-commit.com/
[ruff-editors]: https://docs.astral.sh/ruff/integrations/
[biome-editors]: https://biomejs.dev/guides/editors/first-party-extensions/

## Writing modules

Top-level modules consist of `data`, `io`, `metrics`, `pl`, `pp` and `tl`. Modules are usually python scripts containing semantically related code (e.g. code to impute values lives in the `impute.py` module inside `pp`). If necessary, sub-module directories may be introduced to enhance clarity, but in general a flat structure is preferred. `.py` modules are lowercase and don't start with underscores, and generally have a `test_....py` module in the corresponding tests-top-level module. An example for this structure is the top-level module `io/anndata_factory.py`, which is covered by unit tests in `tests/io/test_anndata_factory.py`.

## Writing tests

This package uses [pytest][] for automated testing.
Please write {doc}`scanpy:dev/testing` for every function added to the package.

Most IDEs integrate with pytest and provide a GUI to run tests.
Just point yours to one of the environments returned by

```bash
hatch env create hatch-test  # create test environments for all supported versions
hatch env find hatch-test  # list all possible test environment paths
```

Alternatively, you can run all tests from the command line by executing

:::::{tab-set}
::::{tab-item} Hatch
:sync: hatch

```bash
hatch test  # test with the highest supported Python version
# or
hatch test --all  # test with all supported Python versions
```

::::

::::{tab-item} uv
:sync: uv

```bash
uv run pytest
```

::::

::::{tab-item} Pip
:sync: pip

```bash
source .venv/bin/activate
pytest
```

::::
:::::

in the root of the repository.

[pytest]: https://docs.pytest.org/

### Continuous integration

Continuous integration will automatically run the tests on all pull requests and test
against the minimum and maximum supported Python version.

Additionally, there's a CI job that tests against pre-releases of all dependencies (if there are any).
The purpose of this check is to detect incompatibilities of new package versions early on and
gives you time to fix the issue or reach out to the developers of the dependency before the package is released to a wider audience.

## Publishing a release

### Updating the version number

We use [`hatch-vcs`][] to derive the version number dynamically from git tags.
There is no version number to edit in the code; creating a release corresponds to tagging a commit on the `main` branch.

Please adhere to [Semantic Versioning][semver], in brief

> Given a version number MAJOR.MINOR.PATCH, increment the:
>
> 1. MAJOR version when you make incompatible API changes,
> 2. MINOR version when you add functionality in a backwards compatible manner, and
> 3. PATCH version when you make backwards compatible bug fixes.
>
> Additional labels for pre-release and build metadata are available as extensions to the MAJOR.MINOR.PATCH format.

### Creating the release

Create the tag `vMAJOR.MINOR.PATCH` in one of the two following ways, but not both:

1. Navigate to the "Releases" page of this project on GitHub, enter `vMAJOR.MINOR.PATCH` as a new tag name targeting `main`, and publish the release.
   GitHub creates the tag for you.

2. Tag the commit locally and push only this tag:

    ```shell
    git checkout main
    git pull
    TAG="vMAJOR.MINOR.PATCH"
    git tag -a "$TAG" -m "$TAG"
    git push origin "$TAG"
    ```

    Then navigate to the "Releases" page of this project on GitHub, select the existing tag `vMAJOR.MINOR.PATCH`, and publish the release.

In both cases, publishing the release triggers the `Release` GitHub workflow (`.github/workflows/release.yaml`), which builds the package from the tagged commit and uploads it to [PyPI][].
Pushing a tag alone does not trigger an upload.
For more information, see [managing GitHub releases][].

```{note}
In an editable install (`pip install -e .`), `alphapepttools.__version__` is read from the metadata written at install time.
After creating new commits or tags, reinstall the package to update the reported version.
```

[semver]: https://semver.org/
[managing GitHub releases]: https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository
[pypi]: https://pypi.org/
[`hatch-vcs`]: https://github.com/ofek/hatch-vcs

## Writing documentation

Please write documentation for new or changed features and use-cases.
This project uses [sphinx][] with the following features:

- The [myst][] extension allows to write documentation in markdown/Markedly Structured Text
- [Numpy-style docstrings][numpydoc] (through the [napoloen][numpydoc-napoleon] extension).
- The last sentence in a docstring should not have a trailing punctuation mark
- Type hints should not be added to parameters or returns (automatically added by the sphinx docstring compiler)
- Docstrings should contain examples in [doctest](https://docs.python.org/3/library/doctest.html) format (`>>>`) in an `Examples` section. They are executed by `pytest`, so they must run and their shown output must match.
    - `np`, `pd`, `ad`, `plt` and `apt` (`alphapepttools`) are available in every example without import (see `conftest.py`)
    - Examples that need a download or a local file are marked with `# doctest: +SKIP`
- Jupyter notebooks as tutorials through [myst-nb][] (See [Tutorials with myst-nb](#tutorials-with-myst-nb-and-jupyter-notebooks))
- [sphinx-autodoc-typehints][], to automatically reference annotated input and output types
- Citations (like {cite:p}`Virshup.2023`) can be included with [sphinxcontrib-bibtex](https://sphinxcontrib-bibtex.readthedocs.io/)

See scanpy’s {doc}`scanpy:dev/documentation` for more information on how to write your own.

[sphinx]: https://www.sphinx-doc.org/
[myst]: https://myst-parser.readthedocs.io/page/intro.html
[myst-nb]: https://myst-nb.readthedocs.io/
[numpydoc-napoleon]: https://www.sphinx-doc.org/page/usage/extensions/napoleon.html
[numpydoc]: https://numpydoc.readthedocs.io/page/format.html
[sphinx-autodoc-typehints]: https://github.com/tox-dev/sphinx-autodoc-typehints

### Tutorials with myst-nb and jupyter notebooks

The documentation is set-up to render jupyter notebooks stored in the `docs/notebooks` directory using [myst-nb][].
Currently, only notebooks in `.ipynb` format are supported that will be included with both their input and output cells.
It is your responsibility to update and re-run the notebook whenever necessary.

If you are interested in automatically running notebooks as part of the continuous integration,
please check out [this feature request][issue-render-notebooks] in the `cookiecutter-scverse` repository.

[issue-render-notebooks]: https://github.com/scverse/cookiecutter-scverse/issues/40

#### Hints

- If you refer to objects from other packages, please add an entry to `intersphinx_mapping` in `docs/conf.py`.
  Only if you do so can sphinx automatically create a link to the external documentation.
- If building the documentation fails because of a missing link that is outside your control,
  you can add an entry to the `nitpick_ignore` list in `docs/conf.py`

(docs-building)=

#### Building the docs locally

:::::{tab-set}
::::{tab-item} Hatch
:sync: hatch

```bash
hatch run docs:build
hatch run docs:open
```

::::

::::{tab-item} uv
:sync: uv

```bash
cd docs
uv run sphinx-build -M html . _build
(xdg-)open _build/html/index.html
```

::::

::::{tab-item} Pip
:sync: pip

```bash
source .venv/bin/activate
cd docs
make html
(xdg-)open _build/html/index.html
```

::::
:::::
