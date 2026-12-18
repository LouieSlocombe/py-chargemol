# Changelog

## 1.4.0 — 2026-12-18

- Export a DDEC6 structure and nine atomic multipole components per atom to
  `DDEC6.h5` alongside the standard output files. Run
  `py-chargemol analyze SOURCE --hdf5` or pass `hdf5=True` to
  `write_density_results`. The command line checks the total charge
  against the input grid. In Python, pass
  `total_charge=grid.net_charge` for the same check.
- Install `py-chargemol[hdf5]` and a compatible structure converter for this
  optional export. The writer discovers the converter at runtime. Set
  `PY_CHARGEMOL_HDF5_BACKEND` to choose among multiple converters.
  [HDF5 setup and example](https://github.com/LouieSlocombe/py-chargemol/blob/v1.4.0/docs/density.md#ddec6-structure-exchange)
- Compare DDEC6 and QDR charges in worked examples for triplet ozone and
  carbon monoxide. The guides now group file formats, array shapes, solver
  settings and benchmarks in collapsible sections.

## 1.3.1 — 2026-12-11

- The density and QDR guides and CLI help clarify accepted inputs, solver
  choices, and output files.
- For a single-atom input, `py-chargemol qdr` now reports which XYZ file it
  skipped and where it saved the computation log.

## 1.3.0 — 2026-12-01

- Large Numba radial-weight, core-correction, and local-average passes can use
  multiple threads. Set `NUMBA_NUM_THREADS` or `OMP_NUM_THREADS`. Grid updates
  preserve summation order. Benchmarks now report phase timings for large
  periodic grids and custom inputs. [#21](https://github.com/LouieSlocombe/py-chargemol/issues/21)
- QDR rejects output or log paths that would overwrite a Chargemol input. The
  CLI also rejects a shared output and log path.

## 1.2.0 — 2026-11-27

<details>
<summary>Convergence controls, diagnostic errors and atomic file replacement</summary>

- `ConvergenceOptions` sets core-correction and core-weight iteration limits
  and charge tolerance per calculation. The CLI equivalents are
  `--core-max-iterations`, `--weights-max-iterations`, and `--charge-tolerance`.
  [#18](https://github.com/LouieSlocombe/py-chargemol/issues/18)
- `CoreConvergenceError` and `DDEC3ConvergenceError` expose per-atom residuals,
  affected indices, iterations, and tolerance as `ValueError` subclasses. An
  initial core-weight fit that reaches its limit warns with the last population
  change. [#19](https://github.com/LouieSlocombe/py-chargemol/issues/19)
- The source distribution includes worked density and QDR guides and their inputs.
- Faster core correction brings three closely spaced test cases within `1e-5` e
  per atom in the default 40 iterations, down from 152, 339, and 385.
  [#17](https://github.com/LouieSlocombe/py-chargemol/issues/17)
- Density outputs are replaced atomically. The DDEC charges file is published
  last so batch jobs can detect interrupted publication.
  [#20](https://github.com/LouieSlocombe/py-chargemol/issues/20)

</details>

## 1.1.0 — 2026-11-06

<details>
<summary>Numba acceleration, the direct QDR solver, benchmarks and accuracy fixes</summary>

### Calculation options

- Optional Numba kernels accelerate core fitting and correction, DDEC shell
  statistics, radial weights, spin, and bond integrals. Install the `numba`
  extra to compile on first use and cache the kernels. Set
  `PY_CHARGEMOL_DISABLE_JIT=1` to select NumPy.
- QDR adds `solver="direct"` and records the choice in `QDRResult.solver`.
  Direct 5×5 and 3×3 solves agree with converged conjugate gradients (the
  default) to rounding. Use `qdr_solver` in `write_density_results`,
  `--solver` with `qdr`, or `--qdr-solver` with `analyze`.
- `read_wfx(..., interpolate_diffuse=False)` evaluates diffuse products on
  the final grid. This costs time and changes the ozone charges by about
  2 × 10⁻⁴ e relative to the default Chargemol interpolation.
- With `compute_bos=False`, DDEC3 and DDEC6 accept `compute_spin=False` to
  skip spin partitioning and gradients. This reduces memory use for magnetic
  grids while preserving charges and multipoles.

### Performance

These measurements compare individual optimizations against their own baselines.

- Expanded Numba kernels cut warmed full-analysis times from 10.61 to 3.54 s
  for NaCl DDEC3, 2.53 to 1.96 s for ozone, and 0.56 to 0.47 s for quartz.
  Checked arrays and iteration counts matched exactly. Cold compilation took
  longer. [Benchmark conditions](https://github.com/LouieSlocombe/py-chargemol/blob/main/build_tools/README.md#previous-numba-benchmarks)
- Primitive-group matrix products and separable Cartesian factors each sped
  WFX grid construction about threefold in their benchmarks. Oblique grids
  retain pointwise evaluation. Cube, VASP, and XSF density parsing became
  about five times faster.
- Newton steps replaced up to 130 bisections in DDEC6 tail reshaping. The
  former population tolerance of `1e-10` accounts for charge changes up to
  `2e-11` e. Core, charge, spin, multipole, bond, and CM5 analyses also avoid
  repeated array operations.
- Compact grid samples use 17 bytes per point, down from 52, with 64-bit
  indices for grids above 2³¹ points. Core and charge partitions gather one
  atom at a time. Building samples in slabs sped construction 3–4.5×. For
  96³ quartz, construction fell from 5.4 to 1.2 s and charge-only peak memory
  from 1.43 to 1.36 GB after the preceding memory reductions.
- Vectorized pair screening and fewer grid passes cut 96³ quartz bond analysis
  from 67 to 34 s with bitwise agreement. A separate shell-pair summation
  benchmark went from 38 to 27 s. The new summation order changed overlaps,
  contact exchanges, and bond orders by at most 9 × 10⁻¹⁶.

### Fixes

- DDEC3 and DDEC6 handle WFX inputs with all electrons integrated analytically,
  including spin, bonds, and DDEC6 QDR. Tight primitives that round an analytic
  core count above the atomic number retain the excess as an occupancy correction.
  Spin follows the corrected core density and spherical spin averages include
  zero-density nodes.
- Periodic WFX includes diffuse primitive images using exponent- and
  coefficient-dependent bounds. Moving atoms between equivalent images
  preserves the density, including in oblique cells.
- Explicit density formats apply to extensionless and custom filenames in
  `job_control.txt` during directory discovery.
- Periodic bond pairs, CM5 charges, and QDR results are invariant to the atom
  images supplied. Output coordinates are preserved and bond translations
  adjusted. [#16](https://github.com/LouieSlocombe/py-chargemol/issues/16)
- Triclinic integration includes the full radial sphere. CM5 and WFX include
  nearby periodic images in skew cells. [#15](https://github.com/LouieSlocombe/py-chargemol/issues/15)

</details>

## 1.0.0

First Python and NumPy release of the Chargemol 3.5 density methods
(September 26, 2017) and T. A. Manz's QDR program (April 9, 2025).

<details>
<summary>Supported calculations, file formats and reference tests at launch</summary>

- DDEC6 and DDEC3 charges, reconstructed cores, atomic multipoles, collinear
  and noncollinear spins, bonds, overlaps, Hirshfeld and CM5 charges. Inputs
  include VASP, Gaussian cube, XSF, WFX, and `DensityGrid` arrays, with
  supported `job_control.txt` settings.
- In-memory QDR from densities, Chargemol files, or DDEC6 arrays. Results
  include residual atomic moments, solver diagnostics, and molecular
  multipoles for nonperiodic systems.
- Chargemol-compatible input and output, including September 2017 tables and
  overflowed atom or pair counts. `analyze` writes density results, and `qdr`
  writes point charges and a log. Input checks cover ambiguous files, invalid
  arrays, nonfinite values, and inconsistent electron counts.
- Six original QDR examples reproduced to printed precision. The source
  distribution includes the regression tests. Reference-ion and core data
  for elements 1–109 ship with attribution and SHA-256 hashes.
- Python ≥3.14 and NumPy as the sole runtime dependency. Semantic versioning
  applies to names exported from `py_chargemol` and the CLI. The original QDR
  and Chargemol licenses and method citation requirements apply.

</details>
