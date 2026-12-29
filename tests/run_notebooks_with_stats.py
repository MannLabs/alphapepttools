"""Run each notebook in its own pytest process and print its runtime and peak memory."""

import os
import subprocess
import sys
import time

# ru_maxrss is reported in bytes on macOS and in kilobytes on Linux
MAXRSS_UNITS_PER_MB = 1024**2 if sys.platform == "darwin" else 1024


def run_notebook(notebook: str) -> tuple[int, float, float]:
    """Run one notebook via nbmake, return exit code, runtime [s] and peak memory [MB]."""
    start = time.perf_counter()
    process = subprocess.Popen([sys.executable, "-m", "pytest", "--nbmake", notebook])  # noqa: S603
    # wait4 yields the resource usage of this child only, including the notebook kernel it spawned
    _, status, usage = os.wait4(process.pid, 0)
    runtime = time.perf_counter() - start
    return os.waitstatus_to_exitcode(status), runtime, usage.ru_maxrss / MAXRSS_UNITS_PER_MB


def main(notebooks: list[str]) -> int:
    """Run all notebooks, print a summary table, return 1 if any notebook failed."""
    results = [(notebook, *run_notebook(notebook)) for notebook in notebooks]

    width = max(len(notebook) for notebook in notebooks)
    print(f"\n{'notebook':<{width}}  {'status':<6}  {'runtime [s]':>11}  {'peak memory [MB]':>16}")
    for notebook, exit_code, runtime, peak_memory in results:
        status = "ok" if exit_code == 0 else "FAILED"
        print(f"{notebook:<{width}}  {status:<6}  {runtime:>11.1f}  {peak_memory:>16.0f}")

    return int(any(exit_code != 0 for _, exit_code, _, _ in results))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
