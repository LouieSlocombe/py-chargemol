# Density regression inputs

NaCl and quartz each have three lossless LZMA-compressed NPZ archives. Each
holds one array named `values`. `*_density.npz` stores reconstructed valence
density, `*_core_density.npz` stores core density, and `*_pseudodensity.npz`
stores PAW pseudo-valence density. Geometry is in bohr and densities are in
electrons/bohr³. The original license and attribution apply to the Chargemol
fixtures. [Chargemol license](../../LICENSE-CHARGEMOL)

## NaCl

The bulk NaCl grids come from the Chargemol 3.5 VASP 5 example (September 26,
2017). The original reference records geometry, core counts, source-file SHA-256
hashes, and Fortran DDEC3 and DDEC6 results. [Original reference](nacl.json)

In this oblique primitive cell, Chargemol's bounds of 82 grid points per axis
miss part of the integration sphere. Reciprocal-lattice bounds extend to 87
points. All recorded charges, multipoles, tail fits, and directed overlaps
matched a separate py-chargemol run with oversized 110-point bounds for atomic
and bond integrals. This checks sphere coverage. Regression tests use the
corrected values with relative and absolute tolerances of `1e-9`.
[Full-sphere reference](nacl_full_sphere.json)

| Sodium charge (e) | Chargemol, as printed | Full sphere |
| --- | ---: | ---: |
| DDEC6 | 0.843200 | 0.843175373862 |
| DDEC3 | 0.966511 | 0.966518259602 |

## Triplet ozone

`ozone_triplet_PW91.wfx` is the original wavefunction from Chargemol 3.5's
`examples_to_run/GAUSSIAN_WFX_ozone_triplet_PW91_example`. Its companion
records the input SHA-256 and distributed DDEC6 results. The regression builds
the density from the WFX, including tight Gaussian spin contributions and their
analytic corrections. Absolute tolerances are `6e-11` for overlaps, `5e-5`
for individual bond orders and bond spin polarizations, and `5e-7` for charges,
multipoles, spins, and summed bond orders. [Ozone reference](ozone_triplet_PW91.json)

## Alpha-quartz

The displaced primitive cell was computed with VASP 6.6.0 (PBE, PAW, 680 eV).
Averaging 3×3×3 voxel blocks reduces the 96³ grid to 32³ while preserving
each integral. The metadata records settings, residual magnetization, and
SHA-256 hashes of `CHGCAR`, `AECCAR0`, `AECCAR2`, and `POTCAR`. The fixture
omits the negligible spin grid. The original VASP files are excluded because
POTCARs are licensed. [Quartz metadata and results](quartz.json)

Quartz tests detect changes against py-chargemol's own DDEC6 results with
relative and absolute tolerances of `1e-9`. The low-symmetry covalent cell
exercises individual bond orders, Hirshfeld and CM5 charges, and radial moments.

After an intentional method change, regenerate the `DDEC6` section of
`quartz.json` from the stored grids, then review and explain the differences.

```bash
uv run --locked python test/density_examples/make_quartz.py
```

Pass the original VASP directory to rebuild the grids and source metadata as
well. [Fixture generator](make_quartz.py)
