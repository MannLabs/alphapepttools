# Plan: run docstring examples automatically (pytest doctest)

## Context

Docstring examples are not executed anywhere. An audit at `f7b6c43` showed: 177 `.. code-block:: python` blocks in 102 docstrings, of which 76 run copy-pasted; ~25 are plainly wrong (stale `Plots.` wrapper, changed `label_plot` signature, `impute_*` assigning `None`, typos), 12 embed output as `> ...` lines, the rest lack imports/inputs. Only 3 docstrings use `>>>`, 1 of those fails.

Goal: every docstring example is executed in the existing CI test job, so examples cannot rot.

Decisions taken:

- D1. `pytest --doctest-modules`; examples rewritten to `>>>`.
- D2. Shared fixture namespace (imports + small synthetic `adata`/`ax`) instead of self-contained examples.
- D3. Download / placeholder-path examples are skipped (`# doctest: +SKIP`), not executed.
- D4. Private helpers are included.

Key property that makes slicing possible: doctest ignores `code-block` directives. Enabling it repo-wide in slice 1 is safe; each later slice converts one module group and is green on its own.

## Conventions (apply in every slice)

- C1. Format: numpydoc `Examples` section, prose line, then `>>>` block. No `.. code-block:: python` left in a converted file.
- C2. Alias `apt` (24 uses vs 13 `at` today); converted docstrings switch to `apt`.
- C3. Injected names are not imported in examples: `np`, `pd`, `ad`, `plt`, `apt`, `adata`, `ax`. Anything else (`from alphapepttools.pl.colors import _lighten_color`) is imported explicitly in the example.
- C4. Output is asserted where it is stable and informative (small arrays, dicts, shapes). Statements returning objects whose repr is noise (matplotlib artists, AnnData) are assigned (`_ = ...`) or the example ends in a checked property (`adata.shape`).
- C5. No bare numpy-scalar reprs (`np.float64(3.3)` differs across numpy versions in the CI matrix): use `float(...)`, `.tolist()`, or `print`.
- C6. `# doctest: +SKIP` only for D3 cases, each with the reason visible in the surrounding prose.
- C7. Wrong examples are fixed in the slice that converts them (list per slice below). Library code is not changed, except where noted.
- C8. Pure move/reformat vs. content fix: keep as separate commits inside a slice so the reviewer can diff "reformat only" apart from "example changed".

## Slices

### Slice 1 — Walking skeleton: doctest on in CI + `pp/norm.py`

Value: doctests run on every PR; one fully converted module proves format, fixtures, rendering.

- `pyproject.toml` `[tool.pytest]`: `testpaths = ["tests", "src"]`, add `--doctest-modules` to `addopts`, `doctest_optionflags = ["ELLIPSIS", "NORMALIZE_WHITESPACE", "NUMBER"]`.
- New `conftest.py` at repo root (must sit above `src/` to apply to doctests; not shipped with the package). One autouse fixture filling `doctest_namespace` per C3, `monkeypatch.chdir(tmp_path)` (examples like `save_figure` must not write into the repo), `plt.close("all")` on teardown. Synthetic `adata`: small, seeded, with NaNs, obs columns (`condition`, `batch`, `sample_id`, …) and var column; grown only as later slices need it.
- `docs/conf.py`: `copybutton_prompt_text = r">>> |\.\.\. "`, `copybutton_prompt_is_regexp = True` so copy strips prompts and output.
- `docs/contributing.md:289`: replace "examples written as Python code blocks" by the `>>>` rule + list of injected names (C3).
- Fix existing failure `pl/plots.py:545` `_get_plot_lims` (C5).
- Convert `pp/norm.py` (8 blocks; 7 embed `> output` → become real assertions).
- Check: does `coverage run` now count doctest-executed lines? State result in PR; no config change unless numbers move noticeably.

Review focus: fixture contents, config, rendered look of one page.

### Slice 2 — `pp` (rest)

`pp/data.py` (12), `pp/impute.py` (10), `pp/transform.py` (2), `pp/batch_correction.py` (3).
Fixes: `impute_*` examples assign `None` (9 blocks, default `inplace=True`); `pp/data.py:1183` uses `condition` where data has `group`.

### Slice 3 — `pl/colors.py` (34) + `pl/defaults.py` (5)

Mostly missing imports of the function under test; private helpers imported explicitly (C3).

### Slice 4 — `pl/figure.py` (15)

`create_figure`, `AxisManager`, `label_axes`, `save_figure` (relies on tmp cwd from slice 1).

### Slice 5 — `pl/plots.py` helpers (≈17 blocks, up to `label_plot`)

`_extract_groupwise_plotting_data`, `add_lines`, legend helpers, `drop_nan_coordinate_points`, `_assign_nearest_anchor_position_to_values`, `label_plot`.
Fixes: `label_plot` call signature.
❗ `add_legend_to_axes` 20-level example hits the code bug in `BOYSCOUT_20261222.md` (`plots.py:455`, `BasePalettes.get("sequential")`). Fix the bug in this slice (separate commit + unit test) or drop that example case — decide in review; do not `+SKIP` a broken feature silently.

### Slice 6 — `pl/plots.py` plot functions (≈21 blocks)

`layered_plot`, `histogram`, `scatter`, `barplot`, `boxplot`, `violinplot`, `rank_median_plot`, `plot_pca*`, `scree_plot`, `volcano`.
Fixes: 7 blocks using removed `Plots.` wrapper; `plt.supplots` typo; `BaseColors` import.

### Slice 7 — `tl` + `metrics` + `_decorator.py`

`tl/diff_exp/{ttest,ebayes,_output}.py`, `tl/{embeddings,plot_data_handling,stats,tools,utils}.py`, `metrics/{feature_level,principal_component_regression}.py`, `_decorator.py` (≈33 blocks).
Fixes: `extract_pca_anndata` `P1` KeyError; stale `alphatools.tools.get_id2gene_map`; `_set_nested_dict_keys` name.
Skips (D3): `bpca` (157 MB download), `diff_exp_alphaquant` (optional dependency + report file).

### Slice 8 — `io` + `data`

`io/{anndata_factory,pg_reader,psm_reader,mulink_reader,_registry}.py`, `data/datasets.py` (17 blocks).
Fixes: `AnnDataFactory.__init__`/`create_anndata` column names; `mulink` `TF`/`SERPINA3` labels.
Mostly D3 skips (file paths, downloads); in-memory examples (`AnnDataFactory(psm_df=...)`, `list_available_reader`) run.

### Slice 9 — Guard against regression

- Test in `tests/docs/` (next to `test_docs.py`): fail if any docstring under `src/` contains `.. code-block:: python`, so new examples cannot bypass doctest. AST-based, reusing the extraction approach from the audit.
- Optional, propose only: cap on `+SKIP` count / explicit allow-list.

## Critical files

- `pyproject.toml`, `conftest.py` (new, repo root), `docs/conf.py`, `docs/contributing.md`
- `src/alphapepttools/**/*.py` docstrings (27 files)
- `tests/docs/` (guard test)
- `.github/workflows/test.yaml`: no change expected (`MPLBACKEND=agg` already set)

## Risks / open points

- R1. Shared `adata` fixture can grow into a catch-all. Rule: an example needing special structure builds its own data.
- R2. CI matrix includes pre-release and pinned dependency sets; repr drift is the likely flake source (C5, `NUMBER`). Slice 1 must be green on all matrix rows before continuing.
- R3. Examples are no longer copy-paste runnable without the injected names (consequence of D2); the convention is documented once in `contributing.md` — consider also a short note in the API docs landing page.
- R4. ~12 `+SKIP` examples stay unverified (D3).

## Verification (per slice)

1. `NUMBA_CACHE_DIR=$TMPDIR/numba MPLBACKEND=agg python -m pytest src/alphapepttools/<converted paths>` — all doctests pass.
2. `python -m pytest` — full suite still green.
3. `grep -rn "code-block:: python" <converted files>` — empty.
4. Slices 1, 3, 6: build docs (`hatch run docs:build`) and inspect one rendered page per module for layout and copy-button behaviour.
5. CI green on all matrix rows.
