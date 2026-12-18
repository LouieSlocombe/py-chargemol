# py-chargemol

py-chargemol computes density-derived electrostatic and chemical (DDEC) atomic
charges from electron densities and wavefunctions. Both DDEC6 and DDEC3
analyses also give atomic multipoles, spin moments for magnetic inputs, bond
orders, and Hirshfeld and CM5 charges.

Use DDEC6 charges to interpret electron transfer. For atom-centred force
fields, quadrupole-dipole resorption (QDR) redistributes charge between bonded
neighbours to capture part of the electrostatic potential from atomic multipoles.

The Python and NumPy implementation follows Chargemol 3.5 (September 26, 2017)
and T. A. Manz's QDR program (April 9, 2025).

## Installation

Use Python 3.14 or newer. Pip installs NumPy ≥2.3.3. Bundled reference
densities cover elements 1–109. Calculations run offline without a separate
Chargemol executable or Fortran compiler.

```bash
python -m pip install py-chargemol
py-chargemol --version
```

From a checkout, install with `python -m pip install .`. For optional Numba
acceleration, run `python -m pip install 'py-chargemol[numba]'` (use
`'.[numba]'` for a checkout).
Numba caches kernels after first use. Set `NUMBA_NUM_THREADS` before starting
Python to parallelize large grid passes, or `PY_CHARGEMOL_DISABLE_JIT=1` to
use NumPy. [Thread settings and benchmarks](https://github.com/LouieSlocombe/py-chargemol/blob/main/build_tools/README.md#benchmarking-grid-threads)

## Quick start

Run the examples from a checkout or unpacked source distribution, both of
which include the inputs under `test/`. [Repository](https://github.com/LouieSlocombe/py-chargemol)

This command writes DDEC6 charges, spin moments, bond orders, and QDR point
charges for triplet ozone to `results/ozone/`.

```bash
py-chargemol analyze test/density_examples/ozone_triplet_PW91.wfx --output-dir results/ozone
```

In Python, the result is available in memory.

```python
from py_chargemol import compute_ddec6, read_density

grid = read_density("test/density_examples/ozone_triplet_PW91.wfx")
print(compute_ddec6(grid).charges.round(6))  # [ 0.21533  -0.107665 -0.107665] e
```

| Starting point | Entry point | Guide |
| --- | --- | --- |
| VASP, Gaussian cube, XSF, WFX, or a `DensityGrid` | `compute_ddec6(grid)` or `compute_ddec3(grid)` | [Density inputs, units, and outputs](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/density.md) |
| Existing Chargemol output | `calculate_qdr(directory)` returns arrays. `py-chargemol qdr DIR` writes charges and a log. | [QDR file example](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/qdr.md#start-with-chargemol-output) |
| DDEC6 multipoles and directed overlaps in memory | `compute_qdr_from_arrays(...)` | [Array shapes, units, and example](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/qdr.md#compute-from-arrays) |

## Development and validation

Run `uv sync --locked` from a checkout to install the development tools.
The test suite compares six QDR examples against the original Fortran output
and checks density calculations for ozone, NaCl, and quartz.
[Development guide](https://github.com/LouieSlocombe/py-chargemol/blob/main/build_tools/README.md) ·
[Validation notes](https://github.com/LouieSlocombe/py-chargemol/blob/main/test/README.md) ·
[Changelog](https://github.com/LouieSlocombe/py-chargemol/blob/main/CHANGELOG.md) ·
[Release guide](https://github.com/LouieSlocombe/py-chargemol/blob/main/RELEASE.md)

## Citation

Publications must cite the original methods used. For density analysis,
reference data, bond orders, and spin, cite Chargemol 3.5 and the applicable
papers listed in [LICENSE-CHARGEMOL](https://github.com/LouieSlocombe/py-chargemol/blob/main/LICENSE-CHARGEMOL).

For QDR, cite both works below. The XYZ output retains the program's
prepublication citation. [QDR license](https://github.com/LouieSlocombe/py-chargemol/blob/main/LICENSE)

- A. C. Escobosa and T. A. Manz, “How well do various QM-derived net atomic
  charges reproduce the electrostatic potential surrounding a material across
  multiple geometric conformations?”, *RSC Advances* **15** (2025), 23223–23265.
  [doi:10.1039/D4RA07900K](https://doi.org/10.1039/D4RA07900K)
- T. A. Manz, *InteractionModels* program, 2025 version.
  [Program site](https://ddec.sourceforge.net/)

## DDEC6 structure exchange

Pass `--hdf5` to `py-chargemol analyze` to write `DDEC6.h5` alongside the
native DDEC6 files. Install `py-chargemol[hdf5]` and either install the
structure converter or add its `src` directory to `PYTHONPATH`. To select a
particular converter, set `PY_CHARGEMOL_HDF5_BACKEND` to the Python package
name that provides `data.ddec6` and `data.hdf5`.

The file contains the geometry, periodic axes, total charge and nine
`atomic_multipoles` columns. The converter checks the geometry and charge
and sets the multipole order and units. DDEC6 supplies no energy, force,
band-edge or Fermi-level labels. When attaching multipoles to an existing
frame, preserve its selected and raw Fermi values, units, reference and
selection policy. Leave unlabelled frames unlabelled.
