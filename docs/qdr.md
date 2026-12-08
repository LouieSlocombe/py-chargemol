# QDR point charges

Quadrupole-dipole resorption (QDR) redistributes charge between bonded atoms
using DDEC6 dipoles, quadrupoles, and directed overlap populations. Use the
resulting point charges for atom-centred force fields and the original DDEC6
charges to interpret electron transfer. To start from an electron density or
wavefunction, see the [density workflow](density.md#run-the-triplet-ozone-example).

## Start with Chargemol output

From the repository root, calculate QDR charges for carbon monoxide. DDEC6
assigns +0.132034 e to C and −0.132034 e to O. Resorption changes their signs.

```python
from py_chargemol import calculate_qdr

result = calculate_qdr("test/worked_examples/CO_molecule")
print(result.charges.round(6))  # [-0.003964  0.003964] e
print(result.atomic_dipoles)  # residual atomic dipoles in e·bohr
```

To write the XYZ and log while preserving the reference fixture, give the CLI
separate output paths.

```bash
mkdir -p results/co
py-chargemol qdr test/worked_examples/CO_molecule \
  --output results/co/QDR-DDEC6_point_charges.xyz \
  --log results/co/QDR_charges_computation_logfile.txt
```

`py-chargemol qdr DIR`, `calculate_qdr(DIR)`, and `run_qdr(DIR)` default to
the current directory. Each selects the first existing filename in each row.

| Input | Filenames in discovery order |
| --- | --- |
| Charges, multipoles, and geometry | `DDEC6_net_atomic_charges.xyz`, `DDEC6_even_tempered_net_atomic_charges.xyz` |
| Directed overlaps | `overlap_populations_and_contact_exchanges.txt`, `overlap_populations.txt`, `overlap_populations.xyz` |

The CLI writes both files in `DIR` by default. Override inputs with `--charges`
and `--overlaps`. Explicit paths, including Python's `charges_file`,
`overlaps_file`, and `output_file`, resolve from the working directory. Create
output parents first. Existing outputs are overwritten. The XYZ and log must be
distinct from each other and from the inputs.

`run_qdr` writes the XYZ and logs progress through `py_chargemol.qdr.run`.
For any one-atom cell it skips the XYZ and returns `None`. The CLI writes only
the log. To compute a one-atom result, use `calculate_qdr`. An isolated atom
keeps its input charge and multipoles and needs no overlap file. A periodic
cell needs the overlap file to account for bonds to images of the same atom.

## Compute from arrays

Pass Python sequences or NumPy arrays as keyword arguments. This synthetic
two-atom example supplies one overlap row for each direction of the bond.

```python
from py_chargemol import compute_qdr_from_arrays

result = compute_qdr_from_arrays(
    atomic_numbers=[1, 1],
    positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]],
    net_charges=[0.1, -0.1],
    atomic_dipoles=[[0.02, 0.0, 0.0], [0.02, 0.0, 0.0]],
    atomic_quadrupoles=[[0.0] * 6, [0.0] * 6],
    atom1=[0, 1],
    atom2=[1, 0],
    populations=[0.5, 0.5],
)
```

| Argument | Shape | Meaning for `n` atoms and `m` directed pairs |
| --- | --- | --- |
| `atomic_numbers` | `(n,)` | Atomic numbers 1–109 |
| `positions` | `(n, 3)` | Cartesian positions in bohr |
| `net_charges` | `(n,)` | DDEC6 charges in e |
| `atomic_dipoles` | `(n, 3)` | DDEC6 dipoles in e·bohr |
| `atomic_quadrupoles` | `(n, 6)` | Traceless DDEC6 quadrupoles in e·bohr², ordered `xx, xy, xz, yy, yz, zz` |
| `atom1`, `atom2` | `(m,)` | Zero-based owner and partner indices (on disk, indices start at 1) |
| `populations` | `(m,)` | Overlap populations in e, equal in both directions |
| `translations` | `(m, 3)` | Integer lattice translations of the partner. Default zeros. |
| `lattice_vectors` | `(3, 3)` | Cell vectors as rows in bohr. A zero row marks a nonperiodic direction. Default zeros. |

For owner `i`, partner `j`, and translation `t`, the displacement is
`positions[j] + t @ lattice_vectors - positions[i]`. The reverse row uses
`j`, `i`, and `-t`. If you have parsed Chargemol files with
`read_ddec6_net_atomic_charges` and `read_overlap_populations`, pass their
results to `compute_qdr_charges(analysis, pairs)`. The readers already convert
coordinates, quadrupole components, and indices.

## Read the result and check the solver

`QDRResult.charges` holds the point charges. `atomic_dipoles` and
`atomic_quadrupoles` hold the residual moments, with the input shapes and units.
The XYZ starts with positions in ångströms and charges in e, followed by
residual multipoles and electron-cloud parameters.

For molecules, `result.moments` gives totals about the centre of mass. Compare
`moments.charges.dipole_magnitude` with `moments.with_dipoles.dipole_magnitude`
to see the effect of residual dipoles. `moments.with_quadrupoles.quadrupole_tensor`
includes all atomic multipoles. Each level gives the dipole vector and magnitude,
five quadrupole components, the traceless tensor, and its eigenvalues. Periodic
systems return `None` for `moments`.

The default `solver="cg"` uses conjugate gradients as in the original program.
`calculate_qdr`, `compute_qdr_charges`, and `compute_qdr_from_arrays` accept
`max_cg_iterations` (default 10) and `tolerance` (default `1e-12`) per atom
and step. `result.cg_iterations` is the largest iteration count across atoms
and steps. `result.residual_norm` is the largest per-step L2 norm with all
atoms' final residuals combined.

`solver="direct"` solves a 5×5 quadrupole or 3×3 dipole system per atom and
reports zero CG iterations. It agrees with converged CG to rounding in the
regression tests. Use `--solver direct` with `qdr`, `--qdr-solver direct` with
`analyze`, or `qdr_solver="direct"` with `write_density_results`.
