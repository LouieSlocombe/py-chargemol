# Analyse an electron density

Start with a density file, a wavefunction or a NumPy array. The command line
writes results to disk. In Python you can inspect each result before choosing
what to save.

[Input files](#choose-the-input) · [NumPy arrays](#supply-density-arrays-in-python) ·
[Outputs](#choose-results-and-output-files) · [HDF5](#ddec6-structure-exchange) ·
[Electron counts](#diagnose-an-electron-count-mismatch) · [Convergence](#set-convergence-controls)

## Run the triplet ozone example

From the root of the repository or unpacked source distribution, run the
[ozone wavefunction](../test/density_examples/ozone_triplet_PW91.wfx) through
DDEC6. The input lists the central oxygen first.

```python
from py_chargemol import compute_ddec6, read_density, write_density_results

grid = read_density("test/density_examples/ozone_triplet_PW91.wfx")
result = compute_ddec6(grid)
print(result.charges.round(6))  # [ 0.21533  -0.107665 -0.107665]
print(result.spin.populations.round(6))  # [0.37565  0.812175 0.812175]
print(result.compute_qdr().charges.round(6))  # [ 0.15613  -0.078065 -0.078065]
```

The three charges sum to zero for neutral O₃. The spin populations sum to
about two, with most of the spin on the terminal atoms.

To save the analysis, pass the result to the writer. It creates the output
directory and returns a dictionary of paths.

```python
paths = write_density_results(result, "results/ozone", qdr=True)
print(paths["qdr"])  # results/ozone/QDR-DDEC6_point_charges.xyz
```

The equivalent command includes QDR by default.

```bash
py-chargemol analyze test/density_examples/ozone_triplet_PW91.wfx --output-dir results/ozone
```

## Choose the input

Give `read_density(source)` or `py-chargemol analyze SOURCE` a file, a
calculation directory or a `job_control.txt` file. For a charged system,
set `net_charge` in Python or `--charge` on the command line. A positive
charge means electrons were removed.

| Format | What to supply | Default periodicity |
| --- | --- | --- |
| VASP 4/5 | `AECCAR2` plus either `CHGCAR` or `CHG`. Include `POTCAR` for species and core counts. | All axes |
| Gaussian cube | A total density, or a valence density with core counts | None |
| XSF | A valence grid or spin grids, plus core counts | From the XSF header |
| Gaussian WFX | A wavefunction with primitive coefficients and occupations | From the wavefunction |

<details>
<summary>How the reader chooses a file from a directory</summary>

With automatic format detection, the reader tries the following in order.

1. The `input filename` in `job_control.txt`.
2. `AECCAR2` for VASP.
3. `valence_density.cube`, then `total_density.cube`.
4. A single cube, XSF or WFX file, excluding spin companions.

If several candidates remain, pass the file directly. For an unfamiliar
extension, specify the format with `format="cube"` or `--format cube`, for
example. Other accepted formats are `vasp`, `xsf` and `wfx`.

</details>

<details>
<summary>VASP · Reconstructed density, core counts and spin</summary>

Pass the calculation directory. The reader combines files from the same run.

- `AECCAR2` supplies the reconstructed valence density.
- `CHGCAR` or `CHG` supplies the pseudo-valence density for occupancy
  corrections and any spin blocks. The reader infers charge from the
  pseudo-valence integral and uses `SAXIS` in `INCAR` for noncollinear spin
  when available.
- `POTCAR` supplies the species and each element's valence electron count
  (`ZVAL`). The core count is the atomic number minus `ZVAL`. A VASP 5
  symbol header and explicit per-atom core counts can replace `POTCAR`.
- Optional `AECCAR0` supplies the core density.

</details>

<details>
<summary>Gaussian cube · Total or valence density, units and spin files</summary>

Cubes default to neutral, nonperiodic systems. Each file supplies one scalar
grid. With `read_density`, filenames starting with `valence` select a valence
density. For other filenames, set `density_kind="valence"` or
`--density-kind valence` if the file excludes core electrons.

- **Total density** includes every electron. Core counts must be zero.
- **Valence density** needs one core count per atom from the pseudopotentials.
  A neighbouring `total_density.cube` supplies the core by subtraction.
- **Spin density** can be a single `spin_density.cube` or three files named
  `spin_density_x.cube`, `spin_density_y.cube` and `spin_density_z.cube`.
  Companion files must match the atoms, origin, voxel vectors and grid shape.

Positive voxel counts mean coordinates in bohr and negative counts mean
ångströms. **Density units are independent** and default to electrons/bohr³.

Use `read_cube` to set `length_unit`, `density_unit` or `total_density_file`
explicitly. This example assumes a periodic water cell in O, H, H order with
two core electrons on oxygen.

```python
from py_chargemol import read_cube

grid = read_cube(
    "valence_density.cube",
    density_kind="valence",
    core_electrons=[2, 0, 0],
    periodic=(True, True, True),
    density_unit="bohr^-3",
)
```

</details>

<details>
<summary>XSF · Periodic axes, density units and spin components</summary>

XSF defaults to a neutral system. Coordinates are in ångströms and densities
default to electrons/bohr³. Use `read_xsf` with `density_unit="angstrom^-3"`
for electrons/Å³. Supply the core counts in atom order or via job controls
when using `read_density`.

| Input | Grids |
| --- | --- |
| Scalar | One valence density |
| Collinear spin | `rho:spin_1` and `rho:spin_2` |
| Noncollinear spin | All four grids from `rho:spin_1` to `rho:spin_4` |

`CRYSTAL`, `SLAB` and `POLYMER` imply three, two and one periodic axes,
respectively. The reader drops the duplicate terminal planes.

</details>

<details>
<summary>WFX · Grid spacing and diffuse Gaussian products</summary>

The wavefunction supplies core counts, periodicity and the default charge.
The reader supports effective-core-density functions and integrates tight
Gaussian products analytically. The default grid spacing is 0.14 bohr.

Use `read_wfx(path, interpolate_diffuse=False)` to evaluate diffuse products
directly on the final grid. This takes longer and changes the ozone charges
by about 2 × 10⁻⁴ e relative to the default interpolation.

</details>

### Use Chargemol job controls

Place `job_control.txt` beside the input. Explicit arguments take precedence.
The core table uses one row **per element**. In Python and on the command
line, supply one count **per atom**, in input order.

<details>
<summary>Specify core counts for a periodic water cube</summary>

For a cell containing O, H, H, the rows `8 2` and `1 0` assign two core
electrons to oxygen and zero to each hydrogen. Each row gives the atomic
number followed by the core count.

```text
<input filename>valence_density.cube</input filename>
<periodicity along A, B, and C vectors>true true true</periodicity along A, B, and C vectors>
<number of core electrons>
8 2
1 0
</number of core electrons>
<net charge>0</net charge>
```

The same counts are `core_electrons=[2, 0, 0]` in Python or
`--core-electrons 2 0 0` on the command line. Use counts from the
pseudopotentials that produced your density.

- When a core table is present, omitted elements use Chargemol defaults.
  Total-density cubes ignore the table. WFX uses its own core counts and
  periodicity. Explicit values must agree with the wavefunction.
- For cubes, both `density format` values `onetep` and `e_per_angs3` specify
  electrons/Å³. The former uses coordinates in bohr and the latter in Å.
- The CLI also reads `charge type`, `compute bos` and `print atomic densities`.
  In Python, choose the method and bonds in `compute_ddec` and the exports in
  `write_density_results`.

</details>

## Supply density arrays in Python

Use `DensityGrid` with lengths in **bohr** and densities in **electrons/bohr³**.
For an all-electron grid, pass the full array as `density` and leave core
counts at zero. For a valence grid, supply `core_electrons`. If you omit
`core_density`, the calculation uses the bundled atomic references.

<details>
<summary>Check voxel coordinates, periodic boundaries and spin array shapes</summary>

Each row of `steps` is a voxel vector. Sample `density[i, j, k]` lies at
`origin + [i, j, k] @ steps`. Include each point on a periodic axis once.

| Array | Shape |
| --- | --- |
| Nuclear positions | `(n_atoms, 3)` |
| Voxel vectors | `(3, 3)` |
| Density, optional core density and PAW pseudo-valence density | `(nx, ny, nz)` |
| Optional collinear spin | `(nx, ny, nz)` |
| Optional Cartesian spin components | `(nx, ny, nz, 3)` |

</details>

<details>
<summary>Load the bundled quartz arrays and calculate the first silicon charge</summary>

Run this from the repository root. The [quartz example](../test/density_examples/README.md#alpha-quartz)
includes reconstructed valence, core and PAW pseudo-valence densities.

```python
import json
from pathlib import Path

import numpy as np
from py_chargemol import DensityGrid, compute_ddec6

fixtures = Path("test/density_examples")
meta = json.loads((fixtures / "quartz.json").read_text())
arrays = {}
for field in ("density", "core_density", "pseudodensity"):
    with np.load(fixtures / f"quartz_{field}.npz") as archive:
        arrays[field] = archive["values"]

grid = DensityGrid(
    atomic_numbers=np.array(meta["atomic_numbers"]),
    positions=np.array(meta["positions"]),
    origin=np.array(meta["origin"]),
    steps=np.array(meta["steps"]),
    core_electrons=np.array(meta["core_electrons"]),
    periodic=tuple(meta["periodic"]),
    net_charge=meta["net_charge"],
    **arrays,
)
result = compute_ddec6(grid, compute_bos=False, compute_spin=False)
print(round(result.charges[0], 6))  # 1.894978 e
```

</details>

## Choose results and output files

The CLI writes to the current directory unless you specify `--output-dir`.
**Use a separate directory for each run.** If you change options and reuse a
directory, files from the earlier calculation can remain.

| Goal | Command-line option for `analyze` | Python |
| --- | --- | --- |
| DDEC6 charges, bonds and QDR | Default | `result = compute_ddec6(grid)`, then `result.compute_qdr()` |
| Keep bonds and skip QDR | `--no-qdr` | `write_density_results(result, directory)` |
| Skip bonds, radial moments and QDR | `--no-bonds` | `compute_ddec6(grid, compute_bos=False)` |
| Save spherical atomic densities | `--atomic-densities` | Pass `atomic_densities=True` to the writer |
| Use DDEC3 | `--method ddec3` | `compute_ddec3(grid)` |

QDR requires DDEC6 with bonds. If you only need the point charges, use
`compute_qdr_from_density(grid).charges`.
[Compare QDR results and solvers](qdr.md#read-the-result-and-check-the-solver)

<details>
<summary>Match Python attributes to output filenames and units</summary>

The table lists attributes of `result`. In filenames, `METHOD` stands for
`DDEC6` or `DDEC3`. The charge file gives positions in ångströms, charges
in e, dipoles in e·bohr and quadrupoles in e·bohr².

| Quantity | File | When written |
| --- | --- | --- |
| `charges`, `analysis.atomic_dipoles`, `analysis.atomic_quadrupoles` | `METHOD_net_atomic_charges.xyz` | Always |
| `cm5_charges` | `CM5_net_atomic_charges.xyz` | Always |
| `hirshfeld_charges` | `Hirshfeld_net_atomic_charges.xyz` | Always |
| `spin.populations` | `METHOD_atomic_spin_moments.xyz` | With spin input and spin partitioning |
| `bonds.summed_bond_orders`, `bonds.bond_orders` | `METHOD_bond_orders.xyz` | With bonds. Individual orders above 0.001 are listed. |
| `overlaps`, `bonds.contact_exchanges`, `bonds.bond_orders` | `overlap_populations_and_contact_exchanges.txt` | With bonds. Each directed pair includes the partner's lattice translation. |
| `radial_moments` | `DDEC_atomic_Rsquared_moments.xyz`, `DDEC_atomic_Rcubed_moments.xyz`, `DDEC_atomic_Rfourth_moments.xyz` | With bonds. The columns give orders 2, 3 and 4. |
| `atomic_densities`, `radial_shell_weights` | `spherically_averaged_atomic_densities.txt` | On request with bonds. Includes 100 shells per atom and analytic shell integrals. |
| `compute_qdr().charges` | `QDR-DDEC6_point_charges.xyz` | DDEC6 with bonds. Pass `qdr=True` to the Python writer. |

Check `result.has_bond_orders` before accessing quantities that need bonds.
To skip spin partitioning and gradients as well, pass
`compute_bos=False, compute_spin=False` to the calculation.

</details>

<details>
<summary>Inspect molecular moments, spin gradients and wavefunction diagnostics</summary>

- For molecules, `result.moments` gives total multipoles about the centre of
  mass. It is `None` when any axis is periodic.
- Spin populations have one or three components per atom. Noncollinear input
  also gives `result.spin_gradients` when spin partitioning is enabled.
- For supported single-centre WFX inputs, `result.wavefunction_radial_moments`
  gives analytic moments of the explicit electrons for powers −1 through 4.

</details>

<details>
<summary>Detect an interrupted write in a batch calculation</summary>

The writer prepares all requested files in a temporary directory. If
preparation fails, existing results stay intact. The writer then locks the
directory using `.py-chargemol.lock`, removes the old DDEC charge file and
replaces each output atomically. It publishes the DDEC charge file last.

If the process stops during replacement, a missing DDEC charge file signals
an incomplete run. Check the exit status as well, since an earlier run's
files may still be present after a failure during preparation.

</details>

### DDEC6 structure exchange

Add `--hdf5` to `py-chargemol analyze` to write `DDEC6.h5` alongside the
native files. This optional export requires DDEC6 and a structure converter.

<details>
<summary>Install the dependencies, select a converter and export from Python</summary>

1. Run `python -m pip install 'py-chargemol[hdf5]'` to install py-chargemol
   with ASE and h5py. From a checkout, use `python -m pip install '.[hdf5]'`.
2. Install the structure converter or add its `src` directory to `PYTHONPATH`.
   If several converters are available, set `PY_CHARGEMOL_HDF5_BACKEND` to
   the Python package name that provides `data.ddec6` and `data.hdf5`.
3. Use the `grid` and DDEC6 `result` from the ozone example.

```python
from py_chargemol import write_density_results

paths = write_density_results(
    result, "results/ozone-hdf5", hdf5=True, total_charge=grid.net_charge
)
print(paths["hdf5"])  # results/ozone-hdf5/DDEC6.h5
```

The converter checks the geometry and charge. Passing `grid.net_charge`
gives an independent charge check, as on the command line. If you omit it,
the writer uses the sum of the atomic charges.

The file contains the geometry, periodic axes, total charge and nine
`atomic_multipoles` columns in the converter's order and units. DDEC6
supplies no energy, force, band-edge or Fermi-level labels. When attaching
multipoles to an existing frame, preserve its selected and raw Fermi values,
units, reference and selection policy. Leave absent labels unset.

</details>

## Diagnose an electron-count mismatch

If the integrated and expected electron counts disagree, check the charge
sign, core counts, density kind and density units first. For periodic grids,
check the voxel volume and look for repeated boundary planes. For molecules,
make sure the box includes the density tails.

<details>
<summary>Compare the expected and sampled electron counts</summary>

The expected valence count is
`sum(atomic_numbers - core_electrons) - net_charge`. The sampled count is
`grid.density.sum() * grid.pixel_volume` plus occupancy corrections,
including PAW and analytic WFX contributions.

The calculation raises `ValueError` if the discrepancy exceeds the larger of
0.1 electrons and 0.1% of the expected count. After the counts agree, refine
the grid to check that the quantities you need have converged.

</details>

## Set convergence controls

If core correction reaches its iteration limit, you can give it more steps
at the same tolerance. Use `--core-max-iterations 200` on the command line
or pass `ConvergenceOptions` in Python.

<details>
<summary>Change iteration limits and interpret convergence errors</summary>

```python
from py_chargemol import ConvergenceOptions, compute_ddec6

options = ConvergenceOptions(core_max_iterations=200)
result = compute_ddec6(grid, convergence=options)
```

`compute_ddec`, `compute_ddec3` and `compute_qdr_from_density` also accept
`convergence`. Both iteration limits must be positive integers. The tolerance
must be finite and positive.

| Python option | CLI flag | Default | What it controls |
| --- | --- | ---: | --- |
| `weights_max_iterations` | `--weights-max-iterations` | 200 | Initial core-weight fit |
| `core_max_iterations` | `--core-max-iterations` | 40 | Subsequent core-population correction |
| `charge_tolerance` | `--charge-tolerance` | `1e-5` | Core fitting and residuals, DDEC6 charges, DDEC3 charges and spherical densities, and the sum of absolute bond-density population residuals |

If the initial fit reaches its limit, a `RuntimeWarning` reports the last
population change and the calculation continues. Core correction can
extrapolate slowly converging cores and checks each trial against the
per-atom tolerance.

If correction fails, `CoreConvergenceError.residuals` gives the requested
minus assigned electrons per atom. `worst_atoms` lists zero-based indices
at or above tolerance in decreasing order of absolute residual. Both
`CoreConvergenceError` and `DDEC3ConvergenceError` inherit from `ValueError`
and report `iterations` and `tolerance`.

</details>
