"""Shared setup for the docstring examples executed via `pytest --doctest-modules`."""

from collections.abc import Generator
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import alphapepttools as apt
from alphapepttools.tl.diff_exp.ebayes import _HAS_INMOOSE

EXAMPLES_REQUIRING_INMOOSE = ["alphapepttools.tl.diff_exp.ebayes.diff_exp_ebayes"]


def _example_adata() -> ad.AnnData:
    """Create the small dataset with missing values that docstring examples use as `adata`."""
    x = np.array(
        [
            [10.0, 20.0, 30.0, 40.0],
            [11.0, np.nan, 31.0, 41.0],
            [12.0, 22.0, np.nan, 42.0],
            [20.0, 30.0, 40.0, 50.0],
            [21.0, 31.0, 41.0, np.nan],
            [22.0, 32.0, 42.0, 52.0],
        ]
    )
    return ad.AnnData(
        X=x,
        obs=pd.DataFrame(
            {"condition": ["control"] * 3 + ["treated"] * 3, "batch": ["A", "B"] * 3},
            index=[f"sample{i}" for i in range(1, 7)],
        ),
        var=pd.DataFrame(index=[f"protein{i}" for i in range(1, 5)]),
        layers={"raw": x.copy()},
    )


def _example_adata_large() -> ad.AnnData:
    """Create the complete dataset that docstring examples use as `adata_large`, e.g. for PCA."""
    rng = np.random.default_rng(0)
    return ad.AnnData(
        X=rng.lognormal(mean=10, size=(12, 30)),
        obs=pd.DataFrame(
            {
                "condition": ["control"] * 6 + ["treated"] * 6,
                "batch": ["A", "B"] * 6,
                "replicate": ["1", "2", "3"] * 4,
            },
            index=[f"sample{i}" for i in range(1, 13)],
        ),
        var=pd.DataFrame(
            {"protein_type": ["protein_type_A", "protein_type_B", "protein_type_C"] * 10},
            index=[f"protein{i}" for i in range(1, 31)],
        ),
    )


@pytest.fixture(autouse=True)
def _docstring_example_setup(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    """Provide common imports to docstring examples and isolate their side effects."""
    if not isinstance(request.node, pytest.DoctestItem):
        yield
        return

    # A `+SKIP` directive would also skip the example where inmoose is installed
    if request.node.name in EXAMPLES_REQUIRING_INMOOSE and not _HAS_INMOOSE:
        pytest.skip("inmoose not installed")

    doctest_namespace = request.getfixturevalue("doctest_namespace")
    _, ax = plt.subplots()
    doctest_namespace.update(
        {
            "np": np,
            "pd": pd,
            "ad": ad,
            "plt": plt,
            "apt": apt,
            "adata": _example_adata(),
            "adata_large": _example_adata_large(),
            "ax": ax,
        }
    )
    # Examples may write files, keep them out of the repository
    monkeypatch.chdir(tmp_path)
    # With an interactive backend, `plt.show()` opens a window and blocks the test run
    monkeypatch.setattr(plt, "show", lambda: None)
    yield
    plt.close("all")
