# Development and benchmarking

## Development

Run these commands from the repository root. They install the editable package
and tools from `uv.lock`, enable the commit hooks and run a first set of
density tests.

```bash
uv sync --locked
uv run --locked prek install
uv run --locked pytest test/test_density_workflow.py
```

While you work, [pick a test for the calculation you changed](../test/README.md).
Save `--cov` for the full NumPy suite, which requires 100% line and branch
coverage.

<details>
<summary>Run all local checks before opening a pull request</summary>

```bash
uv run --locked prek run --all-files --show-diff-on-failure
uv run --locked mypy
uv run --locked pytest --cov
uv run --locked --extra numba pytest
```

The hooks check formatting, lint, lockfile consistency, workflows and file
hygiene. They leave the original QDR fixtures and ozone WFX untouched.

CI runs the NumPy and Numba suites on Linux, macOS and Windows with Python
3.14 and 3.15. Linux also tests NumPy on free-threaded Python 3.14 and with
the lowest allowed direct dependencies. The **All checks passed** job requires
lint, type checks, both test suites and distribution checks to succeed.

[CI matrix](../.github/workflows/ci.yml) ·
[Wheel and source distribution checks](../RELEASE.md#prepare-and-verify)

</details>

<details>
<summary>Find the code behind a calculation</summary>

| Task | Start here |
| --- | --- |
| Check the public Python API | [Package exports](../src/py_chargemol/__init__.py) |
| Read or partition a density grid | [Density package](../src/py_chargemol/density/) |
| Compute QDR point charges | [QDR package](../src/py_chargemol/qdr/) |
| Find the Chargemol inputs for QDR | [File discovery](../src/py_chargemol/qdr/run.py) |

</details>

<details>
<summary>Set up conda for development or for running calculations</summary>

### Develop with conda

```bash
bash build_tools/conda_install.sh
conda activate py-chargemol-dev
```

The installer creates an editable environment or updates an existing one in
place, keeping extra packages. Set `ENV_NAME` before running the script to
choose a different name, then activate that environment.

Run `prek install`, `prek run --all-files`, `mypy` and `pytest --cov` directly
in the active environment. Source edits take effect immediately. After a
metadata change, run `python -m pip install --no-deps -e .`.

### Using the package with conda

For a runtime environment with just the package and its dependencies, run
these commands from the repository root.

```bash
conda env create -f build_tools/environment.yml
conda activate py-chargemol
python -m pip install .
```

Conda resolves dependencies independently of `uv.lock`. When requirements
change, update the [development](environment-dev.yml) and
[runtime](environment.yml) environments to match [pyproject.toml](../pyproject.toml).
Rerun the development installer and refresh `uv.lock` with `uv lock`.
Dependabot checks the lockfile, hooks and GitHub Actions monthly.

</details>

## Benchmarking optional Numba acceleration

Start with quartz. The [benchmark script](benchmark_numba.py) measures input
loading, the first analysis and three repeat analyses separately.

```bash
uv run --locked --extra numba python build_tools/benchmark_numba.py --case quartz
```

- **For a single calculation**, add `input_seconds` and `first_analysis_seconds`.
  Loading includes WFX grid construction, and the first analysis can include
  compilation.
- **For repeated calculations**, compare `median_repeated_analysis_seconds`.

Analysis times exclude QDR and file output.

<details>
<summary>Compare Numba and NumPy with the same inputs and thread counts</summary>

The default cases are quartz DDEC6, NaCl DDEC3 and triplet ozone DDEC6.
Each includes bonds and any available spin. These Bash commands run both
implementations in the same environment with one thread.

```bash
uv sync --locked --extra numba
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python build_tools/benchmark_numba.py --output numba.json
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PY_CHARGEMOL_DISABLE_JIT=1 \
  .venv/bin/python build_tools/benchmark_numba.py --output numpy.json
```

Compare medians on an idle machine. Check the dependency versions, package
path, `accelerated_path_selected` and thread settings in both JSON reports.

| To measure | What to change |
| --- | --- |
| One fixture | Choose `--case quartz`, `--case nacl3` or `--case ozone`. |
| Your own density | Pass `--source PATH` for a density file or VASP directory. Use `--method ddec3` to change the default DDEC6 method. |
| Five warmed runs | Add `--repeat 5` to both commands. |
| Cold compilation | Run one case per process with `NUMBA_CACHE_DIR` set to a fresh empty directory. Earlier cases can share compiled kernels. |
| Peak memory on Linux or macOS | Run one case per process and compare `process_peak_rss_bytes`. |

</details>

<details>
<summary>Profile a calculation and find the most expensive steps</summary>

Add `--phases` for a separate warmed run that measures sample construction,
core and DDEC partitioning, radial weights, core corrections, local averages
and multipoles. The core partition time already includes its subphases.

To save the profile as well, use `--profile-dir`. Inspect the result with
`pstats` and enter `sort cumulative` followed by `stats 10` to see the ten
functions with the highest cumulative time.

```bash
uv run --locked --extra numba python build_tools/benchmark_numba.py \
  --case quartz --profile-dir profiles
uv run --locked --extra numba python -m pstats profiles/quartz.prof
```

</details>

### Benchmarking grid threads

Set `NUMBA_NUM_THREADS` before starting Python. With Numba enabled, large
grid passes use this value, then fall back to `OMP_NUM_THREADS`, then to one
thread. Passes with fewer than 1,048,576 atom-grid samples run serially.

<details>
<summary>Compare one and four threads on a 72-atom quartz supercell</summary>

Radial weights, core corrections and local averages share workers. The number
of workers cannot exceed either the atom count or the available logical CPU
count. To see the count, enable INFO logging for
`py_chargemol.density._parallel`.

This Bash loop uses a 64³ grid. The `--charges-only` flag skips bonds and spin
but still computes multipoles.

```bash
uv sync --locked --extra numba
for threads in 1 4; do
  OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS="$threads" \
    .venv/bin/python build_tools/benchmark_numba.py --case quartz-supercell \
    --charges-only --repeat 5 --phases --output "quartz-$threads.json"
done
```

On an Intel Core i7-14700KF, four threads reduced the median analysis time
from 1.71 s to 1.34 s. The measurements used Linux, Python 3.14.10, NumPy
2.5.4 and Numba 0.68.1. The median covers five warmed runs. Phase timings
come from a separate profile.

| Measurement | 1 thread | 4 threads |
| --- | ---: | ---: |
| Full analysis | 1.71 s | 1.34 s |
| Core partition | 0.633 s | 0.254 s |
| Radial weights | 0.114 s | 0.090 s |
| Core correction | 0.378 s | 0.120 s |
| Core local averages | 0.173 s | 0.081 s |
| Process peak RSS | 365 MiB | 392 MiB |

</details>

### Previous Numba benchmarks

<details>
<summary>Compare the November 2026 kernels with the earlier implementation</summary>

On November 6, 2026, the expanded kernels were compared against `cf956b2`
with Numba enabled in both versions. The table shows median analysis times
over three warmed runs. These measurements used an Intel Core i7-14700KF on
Linux with Python 3.14.10, NumPy 2.5.4, Numba 0.68.1, llvmlite 0.50.0,
`OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`.

| Input | Grid | Earlier kernels | Expanded kernels | Speedup |
| --- | --- | ---: | ---: | ---: |
| Quartz, DDEC6 | 32³ | 0.562 s | 0.473 s | 1.19× |
| NaCl, DDEC3 | 56³ | 10.612 s | 3.536 s | 3.00× |
| Triplet ozone, DDEC6 with spin | 168 × 192 × 168 | 2.525 s | 1.957 s | 1.29× |

Charges, multipoles, radial moments, atomic densities, overlaps, bond orders,
spin arrays, and charge and spin iteration counts matched exactly. With a
fresh Numba cache, the first quartz analysis took 1.19 s with the earlier
kernels and 1.60 s with the expanded kernels.

</details>
