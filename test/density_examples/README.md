# Density regression inputs

[Run the validation checks](../README.md) to compare your results with the
references below. The [Chargemol licence and attribution](../../LICENSE-CHARGEMOL)
apply to the original Chargemol inputs and results.

<details>
<summary>How to read the NaCl and quartz density grids</summary>

Each system has three lossless LZMA-compressed NPZ archives. Each archive
contains a single array named `values`. Geometry is in bohr and densities
are in electrons/bohr³.

| Filename suffix | Contents |
| --- | --- |
| `_density.npz` | Reconstructed valence density |
| `_core_density.npz` | Core density |
| `_pseudodensity.npz` | PAW pseudo-valence density |

The [quartz example](../../docs/density.md#supply-density-arrays-in-python)
shows how to load the arrays into a `DensityGrid`.

</details>

## NaCl

The NaCl test checks that DDEC6 and DDEC3 integrate over the full sphere
around each atom. In this oblique cell, the integration bounds affect the
sodium charge even at six decimal places.

| Method | [Chargemol as printed](nacl.json) (e) | [Full sphere](nacl_full_sphere.json) (e) |
| --- | ---: | ---: |
| DDEC6 | 0.843200 | 0.843175373862 |
| DDEC3 | 0.966511 | 0.966518259602 |

<details>
<summary>Why the regression uses the full-sphere values</summary>

The grids come from the bulk NaCl VASP 5 example in Chargemol 3.5
(September 26, 2017). The [original reference](nacl.json) records geometry,
core counts, source-file SHA-256 hashes and Fortran DDEC3 and DDEC6 results.

Chargemol's bounds of 82 grid points per axis miss part of the integration
sphere. Reciprocal-lattice bounds extend to 87 points. A separate
py-chargemol run used 110-point bounds for both atomic and bond integrals.
All recorded charges, multipoles, tail fits and directed overlaps matched
the 87-point calculation. The tests use the full-sphere reference with
relative and absolute tolerances of `1e-9`.

</details>

## Triplet ozone

The [original wavefunction](ozone_triplet_PW91.wfx) gives DDEC6 charges of
+0.215330 e on the central oxygen and −0.107665 e on each terminal oxygen.
The [reference file](ozone_triplet_PW91.json) records the input SHA-256
hash and the charges, spins, multipoles and bonding results distributed
with Chargemol 3.5.

<details>
<summary>Wavefunction source and absolute tolerances</summary>

The file comes from
`examples_to_run/GAUSSIAN_WFX_ozone_triplet_PW91_example`. The test rebuilds
the density from the WFX, including tight Gaussian spin contributions and
their analytic corrections.

| Quantity | Absolute tolerance |
| --- | ---: |
| Overlap populations | `6e-11` |
| Charges, multipoles, spins and summed bond orders | `5e-7` |
| Individual bond orders and bond spin polarisations | `5e-5` |

</details>

## Alpha-quartz

This low-symmetry covalent cell tests individual bond orders, Hirshfeld and
CM5 charges, and radial moments. The test compares against
[py-chargemol's own DDEC6 results](quartz.json) with relative and absolute
tolerances of `1e-9`.

<details>
<summary>How the VASP calculation became a 32³ grid</summary>

The displaced primitive cell comes from a VASP 6.6.0 calculation (PBE,
PAW, 680 eV). Averaging 3×3×3 voxel blocks reduces the 96³ grid to 32³
while preserving each density integral. The fixture omits the negligible
spin grid.

The [metadata](quartz.json) records calculation settings, residual
magnetisation and SHA-256 hashes of `CHGCAR`, `AECCAR0`, `AECCAR2` and
`POTCAR`. The original VASP files are excluded because POTCARs are licensed.

</details>

<details>
<summary>Regenerate the quartz reference after an intentional method change</summary>

From the repository root, run the [fixture generator](make_quartz.py)
to overwrite the `DDEC6` section of `quartz.json` using the stored grids.
Review the differences and explain why the results changed.

```bash
uv run --locked python test/density_examples/make_quartz.py
git diff -- test/density_examples/quartz.json
```

Passing the original VASP directory as a positional argument also rebuilds
the grid archives and source metadata.

</details>
