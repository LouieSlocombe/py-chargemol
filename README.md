# py-chargemol

Compute atomic charges, bond orders and spin moments from an electron density
or wavefunction. Run an analysis from the command line or work with NumPy
arrays in Python.

- **Studying electron transfer?** Use density-derived electrostatic and
  chemical (DDEC) charges. DDEC6 is the default. DDEC3 is also available.
- **Building an atom-centred force field?** Quadrupole-dipole resorption
  (QDR) redistributes charge between bonded neighbours to capture some of the
  electrostatic effects of atomic dipoles and quadrupoles.

[Density guide](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/density.md) ·
[QDR guide](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/qdr.md) ·
[Validation](https://github.com/LouieSlocombe/py-chargemol/blob/main/test/README.md) ·
[Changelog](https://github.com/LouieSlocombe/py-chargemol/blob/main/CHANGELOG.md)

## Installation

Use **Python 3.14 or newer**. Pip installs NumPy ≥2.3.3. The package includes
reference densities for elements 1–109, so calculations run offline without a
separate Chargemol executable or Fortran compiler.

```bash
python -m pip install py-chargemol
py-chargemol --version
```

<details>
<summary>Install from source or speed up repeated runs with Numba</summary>

From the [repository root](https://github.com/LouieSlocombe/py-chargemol),
run `python -m pip install .` for a standard installation.

For optional acceleration, run `python -m pip install 'py-chargemol[numba]'`
or `python -m pip install '.[numba]'` from a checkout. Numba compiles kernels
on first use and caches them for later runs.

Set `NUMBA_NUM_THREADS` before starting Python to parallelize large grid
calculations. Set `PY_CHARGEMOL_DISABLE_JIT=1` to use NumPy alone.
[Thread settings and benchmarks](https://github.com/LouieSlocombe/py-chargemol/blob/main/build_tools/README.md#benchmarking-grid-threads)

</details>

## Quick start

**How is charge distributed across the three oxygen atoms in triplet ozone?**
Save [ozone_triplet_PW91.wfx](https://raw.githubusercontent.com/LouieSlocombe/py-chargemol/main/test/density_examples/ozone_triplet_PW91.wfx)
in your working directory. In a checkout or unpacked source distribution,
you can use `test/density_examples/ozone_triplet_PW91.wfx` as the input path.

```bash
py-chargemol analyze ozone_triplet_PW91.wfx --output-dir results/ozone
```

In each file below, look at the last column of the first three atom rows.
The first row gives the charge on the central oxygen. The next two give
the charges on the equivalent terminal atoms.

| Charges | Central O | Each terminal O | File in `results/ozone/` |
| --- | ---: | ---: | --- |
| DDEC6 | +0.215330 e | −0.107665 e | `DDEC6_net_atomic_charges.xyz` |
| QDR | +0.156130 e | −0.078065 e | `QDR-DDEC6_point_charges.xyz` |

In this example, QDR reduces the magnitude of each charge by about 27.5%.
Both sets of charges sum to zero.

<details>
<summary>Calculate both sets of charges in Python without writing files</summary>

```python
from py_chargemol import compute_ddec6, read_density

grid = read_density("ozone_triplet_PW91.wfx")
result = compute_ddec6(grid)
print(result.charges.round(6))  # [ 0.21533  -0.107665 -0.107665]
print(result.compute_qdr().charges.round(6))  # [ 0.15613  -0.078065 -0.078065]
```

The same result also gives you `result.spin.populations` and
`result.bonds.bond_orders`. The [worked example](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/density.md#run-the-triplet-ozone-example)
shows how to inspect the spin and write files from Python.

</details>

## Use your own data

| What you have | Where to start |
| --- | --- |
| VASP files, a Gaussian cube, XSF or WFX | [Choose the input files and units](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/density.md#choose-the-input) for `py-chargemol analyze` or `read_density` |
| Density arrays in memory | [Build a `DensityGrid`](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/density.md#supply-density-arrays-in-python) and call `compute_ddec6` or `compute_ddec3` |
| DDEC6 charges and overlap files | [Run `py-chargemol qdr` or `calculate_qdr`](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/qdr.md#start-with-chargemol-output) |
| Multipoles and directed overlaps in memory | [Pass arrays to `compute_qdr_from_arrays`](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/qdr.md#compute-from-arrays) |

<details>
<summary>Choose output files or export a DDEC6 structure to HDF5</summary>

By default, `analyze` writes DDEC6 charges, multipoles, Hirshfeld and CM5
charges, bond orders, QDR charges and any available spin moments.
Use `--no-qdr` to keep the bonds and skip QDR. Use `--no-bonds` to skip both.

### DDEC6 structure exchange

To write `DDEC6.h5`, install `py-chargemol[hdf5]` and a compatible structure
converter, then add `--hdf5` to the command.
[Output files and converter setup](https://github.com/LouieSlocombe/py-chargemol/blob/main/docs/density.md#ddec6-structure-exchange)

</details>

## Development and validation

The test suite compares six QDR examples with the original Fortran output
and checks density calculations for ozone, NaCl and quartz. To work on the
package, run `uv sync --locked` from a checkout.

[Development guide](https://github.com/LouieSlocombe/py-chargemol/blob/main/build_tools/README.md) ·
[Reference calculations](https://github.com/LouieSlocombe/py-chargemol/blob/main/test/README.md) ·
[Release guide](https://github.com/LouieSlocombe/py-chargemol/blob/main/RELEASE.md)

## Citation

Publications must cite the original methods used. For density analysis,
reference data, bond orders and spin, cite Chargemol 3.5 and the applicable
papers in [LICENSE-CHARGEMOL](https://github.com/LouieSlocombe/py-chargemol/blob/main/LICENSE-CHARGEMOL).
For QDR, cite both works below. [QDR license](https://github.com/LouieSlocombe/py-chargemol/blob/main/LICENSE)

<details>
<summary>Software versions and references for publication</summary>

The Python implementation follows T. A. Manz and N. Gabaldon Limas's
Chargemol 3.5 (September 26, 2017) and T. A. Manz's QDR program
(April 9, 2025). The QDR XYZ file retains the program's prepublication
citation. Use the published reference and the program citation below.

- A. C. Escobosa and T. A. Manz, “How well do various QM-derived net atomic
  charges reproduce the electrostatic potential surrounding a material across
  multiple geometric conformations?”, *RSC Advances* **15** (2025), 23223–23265.
  [doi:10.1039/D4RA07900K](https://doi.org/10.1039/D4RA07900K)
- T. A. Manz, *InteractionModels* program, 2025 version.
  [Program site](https://ddec.sourceforge.net/)

</details>
