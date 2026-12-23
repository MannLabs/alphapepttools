"""Test to ensure docstring examples are written in a format that is executed by the doctests"""

from pathlib import Path

import pytest

import alphapepttools

PACKAGE_DIR = Path(alphapepttools.__file__).parent

# Examples in such blocks are not picked up by `pytest --doctest-modules`, so nothing verifies that they run
NOT_EXECUTED_EXAMPLE_FORMAT = ".. code-block:: python"


@pytest.mark.parametrize(
    "module_path", sorted(PACKAGE_DIR.rglob("*.py")), ids=lambda path: str(path.relative_to(PACKAGE_DIR))
)
def test_examples_are_written_as_doctest(module_path: Path) -> None:
    """Python code blocks in the source need to use the doctest format (`>>>`)."""
    lines = module_path.read_text().splitlines()

    offending_lines = [number for number, line in enumerate(lines, start=1) if NOT_EXECUTED_EXAMPLE_FORMAT in line]

    assert not offending_lines, (
        f"{module_path.relative_to(PACKAGE_DIR)} contains `{NOT_EXECUTED_EXAMPLE_FORMAT}` in lines {offending_lines}. "
        "Write examples in doctest format (`>>>`) instead, see docs/contributing.md"
    )
