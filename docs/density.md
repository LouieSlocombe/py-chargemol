# Analyse an electron density

## Run the triplet ozone example

From the repository root, partition the bundled wavefunction, inspect the
charges and spins, and write the results.

```python
from py_chargemol import compute_ddec6, read_density, write_density_results

grid = read_density("test/density_examples/ozone_triplet_PW91.wfx")
result = compute_ddec6(grid)
print(result.charges.round(6))  # [ 0.21533  -0.107665 -0.107665] e
print(result.spin.populations.sum())  # approximately 2 unpaired electrons
paths = write_density_results(result, "results/ozone", qdr=True)
print(paths["qdr"])  # results/ozone/QDR-DDEC6_point_charges.xyz
```

Use `result.compute_qdr().charges` for QDR charges in memory, or
`compute_qdr_from_density(grid)` for the full density-to-QDR calculation.
For DDEC3, use `compute_ddec3(grid)` or `py-chargemol analyze FILE --method ddec3`.
QDR requires DDEC6 with bond analysis. [QDR results and solvers](qdr.md#read-the-result-and-check-the-solver)

## Choose the input

`read_density(source)` and `py-chargemol analyze SOURCE` accept a file,
calculation directory, or `job_control.txt`. In a directory, discovery tries
the job-control `input filename`, `AECCAR2`, `valence_density.cube`, and
`total_density.cube`, in order. Otherwise it looks for a single cube, XSF, or
WFX file, excluding spin companions. If several match, pass the file directly.
For an unknown extension, specify the format, e.g. `format="cube"` or `--format cube`.

| Format | Required input | Defaults and options |
| --- | --- | --- |
| VASP 4/5 | `AECCAR2` (reconstructed valence) and `CHGCAR` or `CHG` (pseudo-valence and any spin blocks). `POTCAR` supplies species and `ZVAL` (valence electrons). Core count is atomic number minus `ZVAL`. A VASP 5 symbol header plus per-atom core counts can replace `POTCAR`. | Periodic on all axes. Charge is inferred from the pseudo-valence integral. Optional `AECCAR0` supplies core density. |
| Gaussian cube | One scalar total or valence density. Valence input needs pseudopotential core counts. Total density includes every electron and uses zero core counts. | Neutral and nonperiodic. Positive voxel counts mean bohr, negative counts mean ångströms. Density defaults to electrons/bohr³ in either case. |
| XSF | One scalar valence grid, `rho:spin_1` and `rho:spin_2` for collinear spin, or all four `rho:spin_1` through `rho:spin_4` for noncollinear spin. Supply core counts. | Neutral, coordinates in ångströms, density in electrons/bohr³. `CRYSTAL`, `SLAB`, and `POLYMER` imply three, two, and one periodic axes. The reader drops duplicate terminal planes. |
| Gaussian WFX | A wavefunction with primitive coefficients and occupations. Tight Gaussian products are integrated analytically. Effective-core-density functions are supported. | The wavefunction supplies core counts, periodicity, and default charge. `read_wfx` uses a 0.14 bohr grid spacing. |

`read_density` treats cube filenames starting with `valence` as valence input.
For another name, set `density_kind="valence"`. A neighbouring `total_density.cube`
supplies the core by subtraction. For spin, supply `spin_density.cube` or all
three `spin_density_x.cube`, `spin_density_y.cube`, and `spin_density_z.cube`.
Companions must match the atoms, origin, voxel vectors, and shape.

Use `read_cube` for explicit `length_unit`, `density_unit`, or `total_density_file`.
For example, this periodic water cell has atoms in O, H, H order and two oxygen
core electrons.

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

`read_xsf` also accepts `density_unit="angstrom^-3"`. With WFX,
`read_wfx(..., interpolate_diffuse=False)` evaluates diffuse products directly
on the final grid. This takes longer and changes the ozone charges by about
2 × 10⁻⁴ e relative to the default interpolation.

### Use Chargemol job controls

For the water cube above, place this `job_control.txt` beside the input.

```text
<input filename>valence_density.cube</input filename>
<periodicity along A, B, and C vectors>true true true</periodicity along A, B, and C vectors>
<number of core electrons>
8 2
1 0
</number of core electrons>
<net charge>0</net charge>
```

Each core-table row gives **atomic number and core count per element**. With a
table present, omitted elements use Chargemol's defaults. Python `core_electrons`
and CLI `--core-electrons` take **one count per atom in input order**. Use counts
from the pseudopotentials that produced the density.

Explicit arguments override job controls. Total cubes ignore the job-control
core table. WFX uses its own core counts and periodicity, and explicit values
must agree. Override the system charge with `net_charge` or `--charge`.
For cubes, the `density format` tags `onetep` and `e_per_angs3` both specify
electrons/Å³, with coordinates in bohr and ångströms respectively.

The CLI also reads `charge type`, `compute bos`, and `print atomic densities`.
In Python, choose the method and bonds in `compute_ddec`, and the exports in
`write_density_results`.

## Supply density arrays in Python

`DensityGrid` uses bohr and electrons/bohr³. Sample `[i, j, k]` lies at
`origin + [i, j, k] @ steps`, where each row of `steps` is a voxel vector.
Include each point on a periodic axis once. Optional `spin_density` has the
density shape `(nx, ny, nz)` for collinear spin or `(nx, ny, nz, 3)` for
Cartesian spin components.

The quartz fixture contains reconstructed valence, core, and PAW pseudo-valence
densities. From the repository root, compute its charges without bonds or spin.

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
print(round(result.charges[0], 6))  # 1.894978 e on the first Si atom
```

For all-electron input, pass the full array as `density` with the default zero
core counts. For valence input, supply `core_electrons`. If `core_density` is
absent, the calculation uses bundled references for each element and core count.

## Set convergence controls

| `ConvergenceOptions` field | CLI flag | Default | Controls |
| --- | --- | ---: | --- |
| `weights_max_iterations` | `--weights-max-iterations` | 200 | Initial core-weight fit |
| `core_max_iterations` | `--core-max-iterations` | 40 | Subsequent core-population correction |
| `charge_tolerance` | `--charge-tolerance` | `1e-5` | Core fit and residuals, DDEC6 charge thresholds, DDEC3 charge and spherical-density convergence, and the sum of absolute bond-density population residuals |

Both iteration limits take positive integers. The tolerance must be finite and
positive. To allow more core corrections at the same tolerance, run
`py-chargemol analyze SOURCE --core-max-iterations 200`, or pass options in Python.

```python
from py_chargemol import ConvergenceOptions, compute_ddec6

result = compute_ddec6(grid, convergence=ConvergenceOptions(core_max_iterations=200))
```

`compute_ddec`, `compute_ddec3`, and `compute_qdr_from_density` also accept
`convergence`. At its limit the initial fit emits a `RuntimeWarning` with the
last population change and proceeds. The correction can extrapolate slowly
converging cores and checks each trial against the per-atom tolerance.

If correction fails, `CoreConvergenceError.residuals` gives requested minus
assigned electrons per atom. `worst_atoms` lists zero-based indices at or above
tolerance by decreasing absolute residual. Both this exception and
`DDEC3ConvergenceError` expose `iterations` and `tolerance` and inherit from
`ValueError`.

## Choose results and output files

`py-chargemol analyze` writes to the current directory unless you pass
`--output-dir`. In Python, `write_density_results(result, directory)` creates
the directory and returns a dictionary of paths. In the filenames below,
`METHOD` means `DDEC6` or `DDEC3`.

| Quantity on `result` | File | When written |
| --- | --- | --- |
| `charges`, `analysis.atomic_dipoles`, `analysis.atomic_quadrupoles` | `METHOD_net_atomic_charges.xyz` | Always. Positions in Å, charges and multipoles in atomic units. |
| `cm5_charges`, `hirshfeld_charges` | `CM5_net_atomic_charges.xyz`, `Hirshfeld_net_atomic_charges.xyz` | Always |
| `spin.populations` | `METHOD_atomic_spin_moments.xyz` | With spin input and spin partitioning. One or three components per atom. |
| `bonds.summed_bond_orders`, `bonds.bond_orders` | `METHOD_bond_orders.xyz` | With bonds. Lists individual orders above 0.001. |
| `overlaps`, `bonds.contact_exchanges`, `bonds.bond_orders` | `overlap_populations_and_contact_exchanges.txt` | With bonds. Each directed pair includes the partner's lattice translation. |
| `radial_moments` | `DDEC_atomic_Rsquared_moments.xyz`, `DDEC_atomic_Rcubed_moments.xyz`, `DDEC_atomic_Rfourth_moments.xyz` | With bonds. Array columns give moments of order 2, 3, and 4. |
| `atomic_densities`, `radial_shell_weights` | `spherically_averaged_atomic_densities.txt` | With bonds and `--atomic-densities` or `atomic_densities=True`. Includes 100 shells per atom and analytic shell integrals. |
| `compute_qdr().charges` | `QDR-DDEC6_point_charges.xyz` | DDEC6 with bonds. Enabled by default in the CLI. Pass `qdr=True` to the Python writer. |

`--no-qdr` skips resorption and keeps bonds. `--no-bonds` skips pair
calculations, radial moments, spherical-density exports, and QDR. In Python,
check `result.has_bond_orders` before reading bond-dependent arrays.
`compute_bos=False, compute_spin=False` also skips spin and its gradients.

For molecules, `result.moments` gives total multipoles about the centre of mass.
It is `None` when any axis is periodic. Noncollinear input also provides
`spin_gradients` when spin partitioning is enabled. For supported single-centre
WFX inputs, `wavefunction_radial_moments` gives analytic explicit-electron
moments for powers −1 through 4.

Use a directory per calculation. The writer stages all requested files, locks
publication with `.py-chargemol.lock`, and replaces each file atomically. The
method's charges file appears last. A staging failure leaves earlier outputs
intact. If publication is interrupted after the old charges file is removed,
its absence signals an incomplete run. Files from earlier runs with different
options can persist.

## Diagnose an electron-count mismatch

The expected valence count is `sum(atomic_numbers - core_electrons) - net_charge`.
The sampled count is `grid.density.sum() * grid.pixel_volume`, plus any occupancy
corrections (including PAW and analytic WFX contributions). A discrepancy above
the larger of 0.1 electrons and 0.1% of the expected count raises `ValueError`.

Check the charge sign (positive means electrons were removed), core counts,
density kind, and density units. For arrays, check the voxel volume and repeated
boundary planes. For molecules, include the density tails in the box. Refine
the grid to check convergence of the physical quantities you need.
