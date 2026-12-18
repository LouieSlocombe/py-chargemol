# Numerical validation

Run these checks from the repository root in the
[development environment](https://github.com/LouieSlocombe/py-chargemol/blob/main/build_tools/README.md#development).
The bundled inputs and reference densities let you run the tests offline.

| What do you want to check? | Command |
| --- | --- |
| Triplet ozone charges, spins and bonds against Chargemol 3.5 | `python -m pytest test/test_density_bonds.py -k ozone_triplet` |
| Periodic NaCl and quartz calculations | `python -m pytest test/test_density_analysis.py -k 'nacl or quartz'` |
| Six original QDR worked examples | `python -m pytest test/test_worked_examples.py` |
| [Atomic reference data](../src/py_chargemol/density/data/README.md), interpolation and reshaping | `python -m pytest test/test_references.py` |

## Density calculations

Each example answers a different question. Follow the links for input files,
reference values and tolerances.

- [Triplet ozone](density_examples/README.md#triplet-ozone) checks whether the
  WFX calculation reproduces the results distributed with Chargemol.
- [NaCl](density_examples/README.md#nacl) checks whether the integration
  covers a full sphere in a skew cell.
- [Alpha-quartz](density_examples/README.md#alpha-quartz) catches changes
  against py-chargemol's own recorded DDEC6 results.

For your own inputs, refine the grid until the quantities you care about
stabilise. The grid checks allow coarse grids and use different thresholds
for negative densities than Chargemol.

<details>
<summary>Additional checks for wavefunctions and charge partitioning</summary>

The suite tests failed convergence, negative valence populations and
quadrupole eigenvalues with analytic WFX corrections. The
[wavefunction tests](test_wfx.py) use analytic cases and conservation
checks for periodic systems, effective cores and ghost centres.
Development comparisons also used the CP2K water example and four Gaussian
ozone examples.

</details>

## QDR output compatibility

The [worked-example tests](test_worked_examples.py) run the CLI on copies of
the [six original examples](worked_examples/) and compare each XYZ file
line by line with output from T. A. Manz's April 9, 2025 QDR program.

<details>
<summary>How the tests compare numbers, file layout and logs</summary>

- Text and layout must match, apart from the package version and timestamp.
- Decimal fields allow rounding in the last printed digit. The computed
  and reference solver residual norms must both be below `1e-10`.
- The XYZ writer uses LF line endings. The Python log includes timings and
  solver diagnostics. Separate tests check the molecular and periodic logs.

The reader finds the multipole table by title in the September 2017 and
later layouts. If a five-character atom or pair count overflows (`*****`),
it counts the rows. It rejects other numeric overflows. The solver uses
64-bit pair indices and lattice translations and `numpy.linalg.eigvalsh`
for quadrupole eigenvalues.

</details>
