# Development and benchmarking

## Development

From a checkout, install the package in editable mode with
[uv](https://docs.astral.sh/uv/) and the committed lockfile. Run the following
commands from the repository root.

```bash
uv sync --locked
uv run --locked prek install
```

The hooks run Ruff, check the lockfile and workflows, and check file hygiene.
They exclude the original worked examples and WFX input to preserve the
distributed data. To run the checks used in CI locally, use these commands.

```bash
uv run --locked prek run --all-files --show-diff-on-failure
uv run --locked mypy
uv run --locked pytest --cov
uv run --locked --extra numba pytest
uv build --no-sources
```

The NumPy test run enforces 100% line and branch coverage. The separate
Numba run exercises compiled kernels. For a quicker edit-and-test cycle,
run a subset such as `uv run --locked pytest test/test_density_workflow.py`.
For tests grouped by scientific reference calculation, see the
[validation notes](../test/README.md).

The [CI matrix](../.github/workflows/ci.yml) runs NumPy and Numba on Linux,
macOS, and Windows with Python 3.14 and 3.15. Linux also exercises NumPy
with free-threaded Python 3.14 and with the lowest allowed direct dependency
versions on standard Python 3.14. The build job checks metadata and runs
[smoke_install.py](smoke_install.py) against isolated installs of the wheel
and source distribution. **All checks passed** combines the required jobs
for branch protection. See the [release guide](../RELEASE.md) for the exact
distribution checks.

The public Python entry points are exported from
[py_chargemol](../src/py_chargemol/__init__.py). The
[density package](../src/py_chargemol/density/) contains the readers, grid,
partitioning, spin, and bond calculations. The [QDR package](../src/py_chargemol/qdr/)
contains the array interface, solver, and output writer. File discovery for
existing Chargemol tables is in [qdr/run.py](../src/py_chargemol/qdr/run.py).

### Develop with conda

With conda installed, [conda_install.sh](conda_install.sh) creates or updates the
`py-chargemol-dev` environment from [environment-dev.yml](environment-dev.yml).
The environment includes uv, prek, Ruff, mypy, and pytest, and installs
py-chargemol from this checkout in editable mode. Run these commands from the
repository root:

```bash
bash build_tools/conda_install.sh
conda activate py-chargemol-dev
```

To run the script from another directory, use its absolute path. Rerunning it
updates the environment in place; it does not recreate it or prune packages
that are absent from the environment file. Set `ENV_NAME` to use a different
name:

```bash
ENV_NAME=py-chargemol-test bash build_tools/conda_install.sh
```

With the environment active, run the development tools from the repository root:

```bash
prek install                # once: run the hooks before each commit
prek run --all-files
mypy
pytest --cov                # --cov enforces 100% coverage; omit it for a subset
uv lock                     # after changing dependencies in pyproject.toml
```

Source edits take effect immediately in an editable install. After changing
package metadata such as the version in `pyproject.toml`, refresh the installed
metadata from the repository root:

```bash
python -m pip install --no-deps -e .
```

For dependency changes, rerun `conda_install.sh` after updating the environment
file so conda also resolves the new requirements.

## Using the package with conda

Conda is optional: `python -m pip install .` installs the package and NumPy into
an existing Python 3.14+ environment. [environment.yml](environment.yml) creates
a conda environment with Python, pip, and NumPy. Create it, then install the
package with pip from the repository root:

```bash
conda env create -f build_tools/environment.yml
conda activate py-chargemol
python -m pip install .
```

These environments do not install Chargemol. py-chargemol computes DDEC
analyses and QDR charges itself using bundled reference atomic densities.
You supply an electron density or wavefunction from an electronic-structure
calculation. See the [installation requirements](../README.md#installation).

Conda resolves dependencies from the environment files. Keep their lower
bounds aligned with [pyproject.toml](../pyproject.toml) and run `uv lock`
when the project dependencies change. The [uv workflow](#development) uses
the exact versions in `uv.lock`. Dependabot checks the lockfile, hooks, and
Actions monthly.

## Benchmarking optional Numba acceleration

[benchmark_numba.py](benchmark_numba.py) measures the shipped quartz DDEC6,
NaCl DDEC3, and triplet-ozone DDEC6 calculations, including bonds and available
spin. It reports input loading separately from the first analysis and repeated
analyses in the same process; ozone loading includes WFX density construction.
QDR and output-file writing are excluded. Install the Numba extra, then compare
both implementations from the repository root:

```bash
uv sync --locked --extra numba
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python build_tools/benchmark_numba.py --output numba.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PY_CHARGEMOL_DISABLE_JIT=1 \
  .venv/bin/python build_tools/benchmark_numba.py --output numpy.json
```

Use `--case quartz`, `--case nacl3`, or `--case ozone` to select one input,
and `--repeat 5` to change the number of warmed runs. Compare the median repeated
analysis times as well as the first-use time. First use can load existing disk
caches; to measure compilation, run one case in a fresh process with
`NUMBA_CACHE_DIR` set to a new empty directory. When running all cases together,
later cases may reuse kernels already compiled by earlier ones. Keep thread
settings, dependencies, and inputs identical between comparisons, and run the
benchmarks sequentially without other CPU-intensive work.

`--profile-dir profiles` also saves a separate warmed `cProfile` run per case,
outside the reported timings. Inspect one with
`python -m pstats profiles/quartz.prof`. JSON output includes dependency versions,
the imported package path, JIT status, and relevant environment variables so
comparisons between checkouts can be reproduced.

### Benchmarking grid threads

With the Numba extra installed, set `NUMBA_NUM_THREADS` or `OMP_NUM_THREADS`
before starting Python. `NUMBA_NUM_THREADS` takes precedence. Large radial
weight, core correction, and local average passes share a pool capped by the
available logical CPUs and the number of atoms. The default is one thread.
Jobs with fewer than 1,048,576 atom-grid samples stay serial. The logger
`py_chargemol.density._parallel` reports the selected count at INFO level.

For a larger periodic workload, select `--case quartz-supercell`. It tiles the
shipped quartz grid to 72 atoms on a 64³ grid. Use `--source /path/to/vasp/case`
to benchmark an actual VASP calculation directory, or pass any supported density
file. `--method ddec3` selects DDEC3 for a custom input. `--charges-only` skips
bonds and spin while retaining charges and multipoles.

```bash
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  .venv/bin/python build_tools/benchmark_numba.py --case quartz-supercell \
  --charges-only --phases --output baseline.json
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4 \
  .venv/bin/python build_tools/benchmark_numba.py --case quartz-supercell \
  --charges-only --phases --output four-threads.json
```

`--phases` reports cumulative times from a separate warmed profile for sample
construction, core partition, radial weights, core correction, local averages,
DDEC partition, and multipoles. `--profile-dir` also enables those timings.
Input loading is measured separately. Core partition includes the radial-weight,
correction, and local-average calls, so those timings overlap. The Linux and
macOS reports include process peak RSS. Run one case per process when comparing
memory use.

The charge-only quartz supercell gave these results on an Intel Core i7-14700KF
running Linux with Python 3.14.10, NumPy 2.5.4, and Numba 0.68.1. Each analysis
time is the median of five warmed runs. Phase timings come from a separate
profile with the same settings.

| Measurement | 1 thread | 4 threads |
| --- | ---: | ---: |
| Full analysis | 1.71 s | 1.34 s |
| Core partition | 0.633 s | 0.254 s |
| Radial weights | 0.114 s | 0.090 s |
| Core correction | 0.378 s | 0.120 s |
| Core local averages | 0.173 s | 0.081 s |
| Process peak RSS | 365 MiB | 392 MiB |

### Previous Numba benchmarks

The expansion of the initial four Numba kernels was measured on 6 November 2026
against commit `cf956b2`, with Numba enabled in both versions. These are complete
analysis times after warm-up, excluding the separately measured input reading,
QDR, and output writing; each is the median of three runs in one process.

| Shipped input | Grid | Previous kernels | Expanded kernels | Speedup |
| --- | --- | ---: | ---: | ---: |
| Quartz, DDEC6 | 32 × 32 × 32 | 0.562 s | 0.473 s | 1.19× |
| NaCl, DDEC3 | 56 × 56 × 56 | 10.612 s | 3.536 s | 3.00× |
| Triplet ozone, DDEC6 with spin | 168 × 192 × 168 | 2.525 s | 1.957 s | 1.29× |

The machine used an Intel Core i7-14700KF on Linux, Python 3.14.10, NumPy 2.5.4,
Numba 0.68.1, and llvmlite 0.50.0, with `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1`. Charges, dipoles, quadrupoles, radial moments, atomic
densities, overlaps, bond orders, and available spin arrays matched exactly;
charge and spin iteration counts were unchanged. These measurements describe
the shipped fixtures, not a guarantee for other systems.

In a separate first-use check with a fresh Numba cache for each version, quartz
took 1.19 s with the previous kernels and 1.60 s with the expanded kernels.
Additional compilation can outweigh the warmed savings for a single small
calculation. Numba remains optional, and the NumPy implementation is retained.
