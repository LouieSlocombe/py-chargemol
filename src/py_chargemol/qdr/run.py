"""Calculate QDR from Chargemol output, with optional legacy file export."""

import logging
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Final

import numpy as np

from py_chargemol._version import __version__
from py_chargemol.ddec6 import (
    OverlapPairs,
    StrPath,
    read_ddec6_net_atomic_charges,
    read_overlap_populations,
)
from py_chargemol.multipoles import MultipoleMoments
from py_chargemol.qdr.output import QDR_PROGRAM_VERSION, write_qdr_point_charges
from py_chargemol.qdr.solver import QDRResult, QDRSolver, compute_qdr_charges

CHARGE_FILES: Final = (
    "DDEC6_net_atomic_charges.xyz",
    "DDEC6_even_tempered_net_atomic_charges.xyz",
)
"""Net atomic charge filenames in discovery order."""

OVERLAP_FILES: Final = (
    "overlap_populations_and_contact_exchanges.txt",
    "overlap_populations.txt",
    "overlap_populations.xyz",
)
"""Overlap population filenames in discovery order."""

OUTPUT_FILE: Final = "QDR-DDEC6_point_charges.xyz"
"""Name of the QDR point charge file."""

LOG_FILE: Final = "QDR_charges_computation_logfile.txt"
"""Name of the QDR program's log file."""

logger = logging.getLogger(__name__)


def calculate_qdr(  # noqa: PLR0913 -- Input files and solver settings.
    directory: StrPath = ".",
    *,
    charges_file: StrPath | None = None,
    overlaps_file: StrPath | None = None,
    max_cg_iterations: int = 10,
    tolerance: float = 1e-12,
    solver: QDRSolver = "cg",
) -> QDRResult:
    """Compute QDR charges from Chargemol files and return the result in memory.

    Args:
        directory: Directory searched for charge and overlap tables.
        charges_file: Charge file. Relative paths resolve from the working directory.
        overlaps_file: Explicit overlap file, with the same path convention.
        max_cg_iterations: Positive CG iteration limit per atom and step.
        tolerance: Finite, nonnegative CG residual tolerance per atom.
        solver: ``"cg"`` for conjugate gradients or ``"direct"`` for a direct solve.

    Returns:
        Charges, residual multipoles, solver statistics, and molecular moments
        for nonperiodic systems. A single isolated atom needs no overlap file
        unless one is explicitly supplied.

    Raises:
        FileNotFoundError: If a required input is missing.
        ValueError: If inputs or solver settings are invalid.
    """
    directory = Path(directory)
    analysis = read_ddec6_net_atomic_charges(
        _input_path(directory, charges_file, CHARGE_FILES)
    )
    if analysis.natoms == 1 and not analysis.is_periodic and overlaps_file is None:
        pairs = OverlapPairs(
            atom1=np.empty(0, np.int64),
            atom2=np.empty(0, np.int64),
            translations=np.empty((0, 3), np.int64),
            populations=np.empty(0, np.float64),
        )
    else:
        pairs = read_overlap_populations(
            _input_path(directory, overlaps_file, OVERLAP_FILES)
        )
    return compute_qdr_charges(
        analysis,
        pairs,
        max_cg_iterations=max_cg_iterations,
        tolerance=tolerance,
        solver=solver,
    )


def run_qdr(
    directory: StrPath = ".",
    *,
    charges_file: StrPath | None = None,
    overlaps_file: StrPath | None = None,
    output_file: StrPath | None = None,
    solver: QDRSolver = "cg",
) -> QDRResult | None:
    """Write QDR charges in the original program's XYZ layout and log progress.

    Args:
        directory: Directory searched for charge and overlap tables.
        charges_file: Charge file. Relative paths resolve from the working directory.
        overlaps_file: Explicit overlap file, with the same path convention.
        output_file: XYZ path. Defaults to :data:`OUTPUT_FILE` in ``directory``.
        solver: ``"cg"`` for conjugate gradients or ``"direct"`` for a direct solve.

    Returns:
        The QDR result, or ``None`` for any one-atom input. Use
        :func:`calculate_qdr` to compute a periodic one-atom cell with image bonds.

    Raises:
        FileNotFoundError: If a required input is missing.
        ValueError: If inputs or solver settings are invalid, or the output
            would overwrite an input.
    """
    directory = Path(directory)
    started = time.perf_counter()
    logger.info("Entering QDR program.")
    logger.info("%s (py-chargemol %s)", QDR_PROGRAM_VERSION, __version__)
    logger.info("Copyright (c) 2025 by Thomas A. Manz. Rights reserved.")
    logger.info("%s", f"{datetime.now().astimezone():%Y/%m/%d  %H:%M:%S}")

    charges_path = _input_path(directory, charges_file, CHARGE_FILES)
    logger.info("Reading %s", charges_path)
    analysis = read_ddec6_net_atomic_charges(charges_path)
    logger.info("natoms: %d", analysis.natoms)
    if analysis.is_periodic:
        for number, vector in enumerate(analysis.lattice_vectors, start=1):
            logger.info("vector%d: %s", number, _floats(vector, "13.6f"))
    else:
        logger.info("Nonperiodic system")
    if analysis.natoms == 1:
        logger.info("Skipping QDR XYZ export for a single-atom input.")
        return None

    overlaps_path = _input_path(directory, overlaps_file, OVERLAP_FILES)
    output_path = directory / OUTPUT_FILE if output_file is None else Path(output_file)
    _check_destination(
        output_path, _qdr_input_paths(directory, charges_file, overlaps_file)
    )
    logger.info("Reading %s", overlaps_path)
    pairs = read_overlap_populations(overlaps_path)
    logger.info("num_overlap_values: %d", len(pairs))
    read = time.perf_counter()
    logger.info("Input file reading took %.6f seconds", read - started)

    logger.info("Computing the QDR point charges")
    result = compute_qdr_charges(analysis, pairs, solver=solver)
    solved = time.perf_counter()
    logger.info("Solved QDR linear equation system in %.6f seconds", solved - read)
    if result.solver == "direct":
        logger.info("Solved each atom's linear systems directly, in closed form")
    else:
        logger.info("Most conjugate gradient iterations: %d", result.cg_iterations)
    logger.info("Largest final residual norm: %.7E", result.residual_norm)

    moments = result.moments
    if moments is None:
        logger.info(
            "Since the system is periodic, total multipole moments are skipped."
        )
    else:
        _log_moments(moments)

    write_qdr_point_charges(
        output_path, analysis, result, moments, datetime.now().astimezone()
    )
    logger.info("Wrote %s", output_path)
    logger.info("Finished QDR program in %.6f seconds", time.perf_counter() - started)
    return result


def _qdr_input_paths(
    directory: Path, charges_file: StrPath | None, overlaps_file: StrPath | None
) -> tuple[Path, ...]:
    charges = (
        tuple(directory / name for name in CHARGE_FILES)
        if charges_file is None
        else (Path(charges_file),)
    )
    overlaps = (
        tuple(directory / name for name in OVERLAP_FILES)
        if overlaps_file is None
        else (Path(overlaps_file),)
    )
    return charges + overlaps


def _check_destination(destination: Path, protected: Sequence[Path]) -> None:
    """Reject matching paths, including symlinks and hard links."""
    resolved = destination.resolve()
    for path in protected:
        if resolved == path.resolve() or _same_existing_file(destination, path):
            msg = f"{destination}: would overwrite {path}; choose a different path"
            raise ValueError(msg)


def _same_existing_file(first: Path, second: Path) -> bool:
    try:
        return first.samefile(second)
    except FileNotFoundError:
        return False


def _input_path(
    directory: Path, given: StrPath | None, candidates: Sequence[str]
) -> Path:
    if given is not None:
        return Path(given)
    for name in candidates:
        path = directory / name
        if path.is_file():
            return path
    names = " or ".join(candidates)
    msg = f"could not find {names} in {directory}"
    raise FileNotFoundError(msg)


def _log_moments(moments: MultipoleMoments) -> None:
    logger.info("center_of_mass: %s", _floats(moments.center_of_mass, "10.6f"))
    logger.info("Total multipole moments are computed about the center of mass.")
    orders = (
        ("the net atomic charges", moments.charges),
        ("the net atomic charges and atomic dipoles", moments.with_dipoles),
        (
            "the net atomic charges, atomic dipoles, and atomic quadrupoles",
            moments.with_quadrupoles,
        ),
    )
    for description, moment in orders:
        logger.info("Dipole and quadrupole moments using %s:", description)
        logger.info("dipole (x, y, z): %s", _floats(moment.dipole, "13.6f"))
        logger.info("dipole_magnitude: %13.6f", moment.dipole_magnitude)
        logger.info(
            "quadrupole (xy, xz, yz, x2minusy2, 3z2minusr2): %s",
            _floats(moment.quadrupole, "13.6f"),
        )


def _floats(values: np.ndarray, spec: str) -> str:
    return "".join(f"{value:{spec}}" for value in values)
