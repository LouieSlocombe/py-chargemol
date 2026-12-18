# QDR point charges

Which end of carbon monoxide gets a negative charge? It depends on what
you want the charges to describe.

- Use **DDEC6 charges** to interpret electron transfer.
- Use **QDR point charges** for an atom-centred force field. Quadrupole-dipole
  resorption (QDR) shifts charge between bonded neighbours to represent part
  of the electrostatic potential from atomic dipoles and quadrupoles.

Starting with a density or wavefunction? Follow the
[triplet ozone example](density.md#run-the-triplet-ozone-example) to compute
DDEC6 and QDR together.

## Start with Chargemol output

Run this from the root of the repository or unpacked source distribution.
`calculate_qdr` reads the DDEC6 charges, multipoles and directed overlap
populations. It returns the results in memory and leaves the files untouched.

```python
from py_chargemol import calculate_qdr

result = calculate_qdr("test/worked_examples/CO_molecule")
print(result.charges.round(6))  # [-0.003964  0.003964]
```

| Atom | DDEC6 charge (e) | QDR point charge (e) |
| --- | ---: | ---: |
| Carbon | +0.132034 | −0.003964 |
| Oxygen | −0.132034 | +0.003964 |

The negative charge switches from oxygen to carbon. **CO stays neutral**,
and the underlying DDEC6 electron populations stay the same.

To save the XYZ and computation log, choose a separate output directory so
the bundled example stays intact.

```bash
mkdir -p results/co
py-chargemol qdr test/worked_examples/CO_molecule \
  --output results/co/QDR-DDEC6_point_charges.xyz \
  --log results/co/QDR_charges_computation_logfile.txt
```

For your own files, `py-chargemol qdr DIR` reads from and writes to `DIR`.
**Existing outputs are overwritten.**

<details>
<summary>Input filenames and custom paths</summary>

Omit the directory to search the current working directory. The CLI,
`calculate_qdr` and `run_qdr` use the first file they find in each row.

| Input | Filenames in search order |
| --- | --- |
| Charges, multipoles and geometry | `DDEC6_net_atomic_charges.xyz`, `DDEC6_even_tempered_net_atomic_charges.xyz` |
| Directed overlaps | `overlap_populations_and_contact_exchanges.txt`, `overlap_populations.txt`, `overlap_populations.xyz` |

Use `--charges` and `--overlaps` on the command line or `charges_file` and
`overlaps_file` in Python. To write an XYZ from Python, use
`run_qdr(directory, output_file=...)`. It logs progress through
`py_chargemol.qdr.run`.

All explicit relative paths resolve from the **working directory**, including
the output and log paths. Create the parent directories first. The XYZ and
log must be distinct from each other and from both inputs.

</details>

<details>
<summary>Why a one-atom calculation produces only a log</summary>

For any one-atom input, the CLI writes only the log and `run_qdr` returns
`None`. Use `calculate_qdr` to get the result in memory.

- An isolated atom retains its input charge and multipoles. You can omit
  the overlap file.
- A periodic cell needs the overlap file because the atom can bond to
  its own periodic images.

</details>

## Compute from arrays

Use `compute_qdr_from_arrays` with Python sequences or NumPy arrays in
**atomic units**. List each bond twice, once in each direction, with the
same overlap population. Atom indices start at zero.

<details>
<summary>Reproduce the CO charges in Python without any input files</summary>

The two overlap rows describe C → O and O → C. The rounded quadrupoles
use `zz = −(xx + yy)` to keep each tensor traceless.

```python
from py_chargemol import compute_qdr_from_arrays

result = compute_qdr_from_arrays(
    atomic_numbers=[6, 8],
    positions=[[0, 0, 0.00940139], [0, 0, 2.13524864]],
    net_charges=[0.132034, -0.132034],
    atomic_dipoles=[[0, 0, 0.312981], [0, 0, 0.007543]],
    atomic_quadrupoles=[
        [0.23456483, 0, 0, 0.23456483, 0, -0.46912966],
        [0.04871833, 0, 0, 0.04871833, 0, -0.09743666],
    ],
    atom1=[0, 1],
    atom2=[1, 0],
    populations=[1.438144, 1.438144],
)
print(result.charges.round(6))  # [-0.003964  0.003964]
```

</details>

<details>
<summary>Array shapes, units and periodic images</summary>

Here `n` is the number of atoms and `m` is the number of directed pairs.
Pass each argument by name.

| Argument | Shape | Values |
| --- | --- | --- |
| `atomic_numbers` | `(n,)` | Atomic numbers 1–109 |
| `positions` | `(n, 3)` | Cartesian positions in bohr |
| `net_charges` | `(n,)` | DDEC6 charges in e |
| `atomic_dipoles` | `(n, 3)` | DDEC6 dipoles in e·bohr |
| `atomic_quadrupoles` | `(n, 6)` | Traceless DDEC6 quadrupoles in e·bohr², ordered `xx, xy, xz, yy, yz, zz` |
| `atom1`, `atom2` | `(m,)` | Zero-based owner and partner indices. Chargemol files start at 1. |
| `populations` | `(m,)` | Overlap populations in e, equal in both directions |
| `translations` | `(m, 3)` | Integer lattice translations of the partner. Defaults to zeros. |
| `lattice_vectors` | `(3, 3)` | Cell vectors as rows in bohr. A zero row marks a nonperiodic direction. Defaults to zeros. |

For owner `i`, partner `j` and translation `t`, the displacement is
`positions[j] + t @ lattice_vectors - positions[i]`. The reverse row uses
`j`, `i` and `-t`.

If you already used `read_ddec6_net_atomic_charges` and
`read_overlap_populations`, pass their results to
`compute_qdr_charges(analysis, pairs)`. The readers handle coordinate,
quadrupole and index conversions.

</details>

## Read the result and check the solver

`result.charges` gives one QDR point charge per atom in input order.
`result.atomic_dipoles` and `result.atomic_quadrupoles` are the residual
moments, with the same shapes and units as the inputs. The XYZ lists positions
in ångströms and charges in e, followed by residual multipoles and
electron-cloud parameters.

<details>
<summary>How much of the CO dipole do the point charges capture?</summary>

Compare the molecular dipole from the point charges alone with the dipole
after adding the residual atomic dipoles. Use either CO result above.

```python
moments = result.moments
print(f"{moments.charges.dipole_magnitude:.6f} e·bohr")  # 0.008427 e·bohr
print(f"{moments.with_dipoles.dipole_magnitude:.6f} e·bohr")  # 0.039840 e·bohr
```

In this example, the point charges alone capture about 21% of the full dipole
magnitude. `moments.with_quadrupoles.quadrupole_tensor` includes all atomic
multipoles. Each level provides the dipole vector and magnitude, five
quadrupole components, the traceless tensor and its eigenvalues.

These molecular totals use the centre of mass as the origin. For periodic
systems, `result.moments` is `None`.

</details>

<details>
<summary>Check convergence or switch to the direct solver</summary>

The default `solver="cg"` uses conjugate gradients, as in the original QDR
program. In `calculate_qdr`, `compute_qdr_charges` and `compute_qdr_from_arrays`,
`max_cg_iterations=10` and `tolerance=1e-12` apply to each atom at each step.

- `result.cg_iterations` gives the largest iteration count across atoms and steps.
- `result.residual_norm` gives the largest per-step L2 norm of all atoms'
  final residuals combined. This can exceed the per-atom tolerance.

To check the result independently, try `solver="direct"`. It solves a 5×5
quadrupole system or a 3×3 dipole system per atom and reports zero CG
iterations. In the regression tests, it agrees with converged CG to rounding.

| Where you run QDR | Direct solver option |
| --- | --- |
| `py-chargemol qdr` | `--solver direct` |
| `py-chargemol analyze` | `--qdr-solver direct` |
| `write_density_results` | `qdr=True, qdr_solver="direct"` |

</details>
