# Development and benchmarking

## Development

From the repository root, install the editable package and tools from `uv.lock`,
then enable the commit hooks.

```bash
uv sync --locked
uv run --locked prek install
```

Run the local checks with the same dependency lock.

```bash
uv run --locked prek run --all-files --show-diff-on-failure
uv run --locked mypy
uv run --locked pytest --cov
uv run --locked --extra numba pytest
```

The hooks check formatting, lint, lockfile consistency, workflows, and file
hygiene. They exclude the original QDR fixtures and ozone WFX. The NumPy
coverage run requires 100% line and branch coverage. For a subset, omit
`--cov`, e.g. `uv run --locked pytest test/test_density_workflow.py`.
[Tests by scientific reference](../test/README.md)

CI tests NumPy and Numba on Linux, macOS, and Windows with Python 3.14 and 3.15.
Linux also tests NumPy on free-threaded Python 3.14 and with the lowest allowed
direct dependencies. The **All checks passed** job includes lint, typing, tests,
and distribution checks. [CI matrix](../.github/workflows/ci.yml) ·
[Wheel and source distribution checks](../RELEASE.md#prepare-and-verify)

Public imports are defined in [py_chargemol](../src/py_chargemol/__init__.py).
The [density package](../src/py_chargemol/density/) reads and partitions grids.
The [QDR package](../src/py_chargemol/qdr/) handles resorption, with Chargemol
file discovery in [qdr/run.py](../src/py_chargemol/qdr/run.py).

### Develop with conda

From the checkout, create or update the editable development environment.

```bash
bash build_tools/conda_install.sh
conda activate py-chargemol-dev
```

Set `ENV_NAME` to choose another environment name. The script updates an
existing environment in place and keeps extra packages. In the active
environment, run `prek install`, `prek run --all-files`, `mypy`, and
`pytest --cov` directly. Source edits take effect immediately. Refresh changed
package metadata with `python -m pip install --no-deps -e .`.

### Using the package with conda

For a runtime environment, install from the repository root.

```bash
conda env create -f build_tools/environment.yml
conda activate py-chargemol
python -m pip install .
```

Conda resolves its own dependencies. When changing requirements, align the
conda environment files with `pyproject.toml`, rerun the development installer,
and refresh `uv.lock` with `uv lock`. Dependabot checks the lockfile, hooks,
and Actions monthly. [Development environment](environment-dev.yml) ·
[Runtime environment](environment.yml) · [Package requirements](../pyproject.toml)

## Benchmarking optional Numba acceleration

The benchmark runs quartz DDEC6, NaCl DDEC3, and triplet-ozone DDEC6 with
bonds and available spin. It times loading (including WFX grid construction),
the first analysis, and warmed repeats separately. Analysis timings exclude
QDR and file output. [Benchmark script](benchmark_numba.py)

```bash
uv sync --locked --extra numba
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python build_tools/benchmark_numba.py --output numba.json
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 PY_CHARGEMOL_DISABLE_JIT=1 \
  .venv/bin/python build_tools/benchmark_numba.py --output numpy.json
```

- Select `--case quartz`, `nacl3`, or `ozone`, or pass `--source PATH` for a
  density file or VASP directory. `--method ddec3` overrides the partition.
- Use `--repeat 5` for five warmed runs. Compare medians for identical inputs,
  dependencies, and thread settings on an idle machine. For cold compilation,
  run one case per process with `NUMBA_CACHE_DIR` set to a fresh empty
  directory. Otherwise the first analysis can reuse disk or in-process caches.
- `--phases` profiles a separate warmed run for sample construction, core and
  DDEC partitions, radial weights, core corrections, local averages, and
  multipoles. The core total includes its subphases. `--profile-dir profiles`
  also saves profiles, e.g. `python -m pstats profiles/quartz.prof`.
- The JSON records dependency versions, package path, JIT status, and thread
  settings. For peak RSS on Linux or macOS, compare one case per process.

### Benchmarking grid threads

With Numba enabled, set `NUMBA_NUM_THREADS` before starting Python. It takes
precedence over `OMP_NUM_THREADS` and defaults to one when both are unset.
Large radial-weight, core-correction, and local-average passes share workers,
up to the number of atoms and available logical CPUs. Fewer than 1,048,576
atom-grid samples run serially. The `py_chargemol.density._parallel` logger
reports the count at INFO level.

For the 72-atom, 64³ quartz supercell, compare one and four threads with bonds
and spin disabled. Multipoles are still computed.

```bash
for threads in 1 4; do
  OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS="$threads" \
    .venv/bin/python build_tools/benchmark_numba.py --case quartz-supercell \
    --charges-only --repeat 5 --phases --output "quartz-$threads.json"
done
```

Measurements below used an Intel Core i7-14700KF on Linux with Python 3.14.10,
NumPy 2.5.4, and Numba 0.68.1. Full analysis is the median of five warmed runs.
Phase timings come from a separate profile.

| Measurement | 1 thread | 4 threads |
| --- | ---: | ---: |
| Full analysis | 1.71 s | 1.34 s |
| Core partition | 0.633 s | 0.254 s |
| Radial weights | 0.114 s | 0.090 s |
| Core correction | 0.378 s | 0.120 s |
| Core local averages | 0.173 s | 0.081 s |
| Process peak RSS | 365 MiB | 392 MiB |

### Previous Numba benchmarks

On November 6, 2026, the expanded kernels were compared against `cf956b2`
with Numba enabled in both versions. These are median analysis times over
three warmed runs on the hardware and software above, with llvmlite 0.50.0,
`OPENBLAS_NUM_THREADS=1`, and `OMP_NUM_THREADS=1`.

| Input | Grid | Earlier kernels | Expanded kernels | Speedup |
| --- | --- | ---: | ---: | ---: |
| Quartz, DDEC6 | 32³ | 0.562 s | 0.473 s | 1.19× |
| NaCl, DDEC3 | 56³ | 10.612 s | 3.536 s | 3.00× |
| Triplet ozone, DDEC6 with spin | 168 × 192 × 168 | 2.525 s | 1.957 s | 1.29× |

Charges, multipoles, radial moments, atomic densities, overlaps, bond orders,
spin arrays, and charge and spin iteration counts matched exactly. With a
fresh Numba cache, the first quartz analysis took 1.19 s with the earlier
kernels and 1.60 s with the expanded kernels.
