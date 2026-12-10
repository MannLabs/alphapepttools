import sys
from importlib.metadata import version

import pytest
from packaging.version import Version

# Last h5py release served by https://scverse.org/h5py-abi3-index/
H5PY_ABI3_INDEX_VERSION = Version("3.16.0")


@pytest.mark.skipif(sys.version_info < (3, 15), reason="h5py workaround only applies to Python 3.15")
def test_h5py_abi3_index_workaround_still_needed():
    """Reminder to drop the h5py abi3 index from CI once PyPI ships cp315 wheels.

    pip resolves the highest h5py version across PyPI and the scverse index, so a newer
    version than the scverse build can only be installed if PyPI ships a usable wheel.
    See https://github.com/h5py/h5py/issues/2993.
    """
    installed = Version(version("h5py"))

    assert installed <= H5PY_ABI3_INDEX_VERSION, (
        f"h5py {installed} is installable on Python 3.15 from PyPI. Remove `PIP_EXTRA_INDEX_URL` "
        "from .github/workflows/test.yaml and test_notebooks.yaml, and delete this test."
    )
