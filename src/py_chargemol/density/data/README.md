# Reference atomic densities

The package bundles 943 reference-ion files and 954 core-density files from
Thomas A. Manz and Nidia Gabaldon Limas's Chargemol 3.5 `atomic_densities/`
directory. They cover elements 1–109 with 100 radial shells and a 500 pm cutoff.
[Original distribution](https://sourceforge.net/projects/ddec/files/chargemol_09_26_2017.zip/download) ·
[License, attribution, and required citations](https://github.com/LouieSlocombe/py-chargemol/blob/main/LICENSE-CHARGEMOL)

The `c2_*.zip` and `core_*.zip` archives group the original files by element.
Members retain their original names (`c2_ZZZ_ZZZ_NNN_500_100.txt` or
`core_ZZZ_ZZZ_NNN_500_100.txt`), contents, and line endings. ZIP timestamps
are fixed to September 26, 2017. The integrity test checks all 1,897 members
against the SHA-256 manifest. Interpolation, normalization, and monotonicity
corrections happen at runtime. [Manifest](SHA256SUMS.json) ·
[Integrity test](https://github.com/LouieSlocombe/py-chargemol/blob/main/test/test_references.py)
