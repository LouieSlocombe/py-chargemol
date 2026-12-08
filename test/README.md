# Numerical validation

Run these checks from the repository root in the development environment. The
suite uses bundled inputs and reference densities and runs offline.

| Comparison | Command |
| --- | --- |
| Six original QDR worked examples | `python -m pytest test/test_worked_examples.py` |
| Periodic NaCl and quartz density grids | `python -m pytest test/test_density_analysis.py -k 'nacl or quartz'` |
| Triplet ozone WFX against Chargemol 3.5 | `python -m pytest test/test_density_bonds.py -k ozone_triplet` |
| Atomic-density archive integrity, interpolation, and reshaping | `python -m pytest test/test_references.py` |

## Density calculations

Ozone uses output distributed with Chargemol, NaCl uses a full-sphere integration
cross-check, and quartz uses a recorded py-chargemol result. Fixture notes
give provenance, numerical tolerances, and regeneration instructions.
[Density fixtures](density_examples/README.md) · [Atomic reference data](../src/py_chargemol/density/data/README.md)

The density tests cover failed charge-partition convergence, negative valence
populations, and quadrupole eigenvalues including analytic WFX corrections.
Periodic, effective-core, and ghost-centre WFX tests use analytic cases and
conservation checks. Development comparisons also used the CP2K water and
four Gaussian ozone examples. The grid checks allow coarse grids and use
different negative-density thresholds from Chargemol. Test the quantities
of interest under grid refinement.

## QDR output compatibility

Each worked-example test runs the CLI on a fixture copy and compares the XYZ with
output from T. A. Manz's April 9, 2025 QDR program. Text and layout must
match, allowing for the package version and run timestamp. Numeric fields
allow rounding in the last printed digit. Both solver residual norms must
be below `1e-10`. [Original inputs and outputs](worked_examples/)

The reader locates the multipole table by title across the September 2017
and later layouts. It recovers an overflowed five-character atom or pair count
(`*****`) from the rows and rejects other numeric overflows. The solver uses
64-bit pair indices and lattice translations and `numpy.linalg.eigvalsh` for
quadrupole eigenvalues. The XYZ uses LF line endings. The Python log reports
timings and solver diagnostics.
