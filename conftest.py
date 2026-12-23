"""Shared setup for the docstring examples executed via `pytest --doctest-modules`."""

from collections.abc import Generator
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import alphapepttools as apt


@pytest.fixture(autouse=True)
def _docstring_example_setup(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    """Provide common imports to docstring examples and isolate their side effects."""
    if not isinstance(request.node, pytest.DoctestItem):
        yield
        return

    doctest_namespace = request.getfixturevalue("doctest_namespace")
    doctest_namespace.update({"np": np, "pd": pd, "ad": ad, "plt": plt, "apt": apt})
    # Examples may write files, keep them out of the repository
    monkeypatch.chdir(tmp_path)
    yield
    plt.close("all")
