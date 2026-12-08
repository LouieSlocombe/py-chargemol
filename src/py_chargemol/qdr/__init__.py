"""Quadrupole-dipole resorbed (QDR) point charges for classical force fields.

This port of T. A. Manz's April 9, 2025 program accepts Chargemol files
(:func:`calculate_qdr`), arrays (:func:`compute_qdr_from_arrays`), or
parsed DDEC6 data (:func:`compute_qdr_charges`). Use :func:`run_qdr` to
write the output XYZ.
"""

from py_chargemol.qdr.arrays import compute_qdr_from_arrays
from py_chargemol.qdr.output import format_qdr_point_charges, write_qdr_point_charges
from py_chargemol.qdr.run import calculate_qdr, run_qdr
from py_chargemol.qdr.solver import QDRResult, QDRSolver, compute_qdr_charges

__all__ = [
    "QDRResult",
    "QDRSolver",
    "calculate_qdr",
    "compute_qdr_charges",
    "compute_qdr_from_arrays",
    "format_qdr_point_charges",
    "run_qdr",
    "write_qdr_point_charges",
]
