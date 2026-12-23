"""Test to ensure docstring examples are written in a format that is executed by the doctests"""

import re
from pathlib import Path

import pytest

import alphapepttools

PACKAGE_DIR = Path(alphapepttools.__file__).parent

# Examples without `>>>` are not picked up by `pytest --doctest-modules`, so nothing verifies that they run
NOT_EXECUTED_EXAMPLE_FORMAT = re.compile(r"^\s*(\.\.\s+(code-block|code|sourcecode)::|```)")

SKIP_MARKER = re.compile(r"#\s*doctest:.*\+SKIP")

# Skipped examples are not verified. Only examples that need a download, a local file or an optional dependency
# may be skipped, extend this list deliberately.
ALLOWED_SKIPS_PER_MODULE = {
    "data/datasets.py": 6,  # downloads data
    "io/anndata_factory.py": 4,  # needs a DIA-NN report
    "io/pg_reader.py": 3,  # needs search engine output
    "io/psm_reader.py": 3,  # needs search engine output
    "tl/diff_exp/alphaquant_wrapper.py": 4,  # needs alphaquant and a precursor report
}


@pytest.mark.parametrize(
    "module_path", sorted(PACKAGE_DIR.rglob("*.py")), ids=lambda path: str(path.relative_to(PACKAGE_DIR))
)
def test_examples_are_written_as_doctest(module_path: Path) -> None:
    """Code blocks in the source need to use the doctest format (`>>>`)."""
    lines = module_path.read_text().splitlines()

    offending_lines = [number for number, line in enumerate(lines, start=1) if NOT_EXECUTED_EXAMPLE_FORMAT.match(line)]

    assert not offending_lines, (
        f"{module_path.relative_to(PACKAGE_DIR)} contains a code block directive or fence in lines {offending_lines}. "
        "Write examples in doctest format (`>>>`) instead, see docs/contributing.md"
    )


def test_skipped_examples_are_allowed() -> None:
    """Skipping an example needs an entry in the list of allowed skips."""
    skips_per_module = {}
    for module_path in PACKAGE_DIR.rglob("*.py"):
        skip_count = len(SKIP_MARKER.findall(module_path.read_text()))
        if skip_count:
            skips_per_module[module_path.relative_to(PACKAGE_DIR).as_posix()] = skip_count

    assert skips_per_module == ALLOWED_SKIPS_PER_MODULE, (
        "The number of skipped examples (`+SKIP`) per module differs from `ALLOWED_SKIPS_PER_MODULE`. "
        "Remove the skip, or update the list if it is no longer needed or required for a download, "
        "a local file or an optional dependency."
    )
