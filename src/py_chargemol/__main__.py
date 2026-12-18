"""Command-line interface for py-chargemol."""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from py_chargemol import __version__
from py_chargemol.density.analysis import compute_ddec
from py_chargemol.density.convergence import DEFAULT_CONVERGENCE, ConvergenceOptions
from py_chargemol.density.output import write_density_results
from py_chargemol.density.workflow import JobControl, read_density, read_job_control
from py_chargemol.qdr.run import (
    LOG_FILE,
    OUTPUT_FILE,
    _check_destination,
    _qdr_input_paths,
    run_qdr,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="py-chargemol",
        description="Compute DDEC atomic charges and QDR point charges.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    qdr = commands.add_parser(
        "qdr",
        help="compute quadrupole-dipole resorbed (QDR) point charges",
        description=(
            "Resorb Chargemol DDEC6 multipoles into point charges using directed "
            "bond overlaps. Write the QDR XYZ and computation log."
        ),
    )
    qdr.add_argument(
        "directory",
        nargs="?",
        default=".",
        type=Path,
        metavar="DIR",
        help="directory with the Chargemol output (default: current directory)",
    )
    qdr.add_argument(
        "--charges", type=Path, help="net atomic charge file (default: found in DIR)"
    )
    qdr.add_argument(
        "--overlaps",
        type=Path,
        help="overlap population file (default: found in DIR)",
    )
    qdr.add_argument(
        "--output",
        type=Path,
        help=f"QDR point charge file (default: DIR/{OUTPUT_FILE})",
    )
    qdr.add_argument("--log", type=Path, help=f"log file (default: DIR/{LOG_FILE})")
    qdr.add_argument(
        "--solver",
        choices=("cg", "direct"),
        default="cg",
        help=(
            "use conjugate gradients (default, as in the QDR program) "
            "or solve a reduced linear system per atom"
        ),
    )
    analyze = commands.add_parser(
        "analyze",
        help="compute DDEC charges and QDR directly from an electron density",
        description=(
            "Partition a density or wavefunction and write DDEC results. "
            "DDEC6 with bond analysis also writes QDR point charges by default."
        ),
    )
    analyze.add_argument(
        "source",
        type=Path,
        help="density file, calculation directory, or job_control.txt",
    )
    analyze.add_argument(
        "--format",
        choices=("auto", "cube", "vasp", "xsf", "wfx"),
        default="auto",
        help="input format (default: discover from the source)",
    )
    analyze.add_argument(
        "--method",
        choices=("ddec6", "ddec3"),
        help="charge partition (default: job_control.txt setting or ddec6)",
    )
    analyze.add_argument("--charge", type=float, help="total system charge in e")
    analyze.add_argument(
        "--core-max-iterations",
        type=int,
        default=DEFAULT_CONVERGENCE.core_max_iterations,
        help="maximum core-population correction iterations (default: %(default)s)",
    )
    analyze.add_argument(
        "--weights-max-iterations",
        type=int,
        default=DEFAULT_CONVERGENCE.weights_max_iterations,
        help="maximum initial core-weight fitting iterations (default: %(default)s)",
    )
    analyze.add_argument(
        "--charge-tolerance",
        type=float,
        default=DEFAULT_CONVERGENCE.charge_tolerance,
        help="DDEC charge convergence tolerance (default: %(default)g)",
    )
    analyze.add_argument(
        "--periodic",
        nargs=3,
        type=int,
        choices=(0, 1),
        metavar=("A", "B", "C"),
        help="set each axis to 1 (periodic) or 0 (nonperiodic)",
    )
    analyze.add_argument(
        "--core-electrons",
        nargs="+",
        type=float,
        metavar="N",
        help="core counts in atom order for valence cubes, XSF, or VASP",
    )
    analyze.add_argument(
        "--density-kind",
        choices=("total", "valence"),
        help="cube density kind (default: valence for names starting with 'valence', "
        "otherwise total)",
    )
    analyze.add_argument(
        "--output-dir",
        type=Path,
        default=Path(),
        help="directory for result files (default: current working directory)",
    )
    analyze.add_argument(
        "--hdf5",
        action="store_true",
        help="also write the structure and atomic multipoles to DDEC6.h5",
    )
    analyze.add_argument("--no-qdr", action="store_true", help="skip QDR point charges")
    analyze.add_argument(
        "--qdr-solver",
        choices=("cg", "direct"),
        default="cg",
        help="QDR linear solver, as for the qdr command (default: cg)",
    )
    analyze.add_argument(
        "--atomic-densities",
        action=argparse.BooleanOptionalAction,
        help="write spherical atomic densities (default: job_control.txt setting)",
    )
    analyze.add_argument(
        "--bonds",
        action=argparse.BooleanOptionalAction,
        help="compute bonds and radial moments (default: job_control.txt or enabled)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""
    arguments = build_parser().parse_args(argv)
    if arguments.command == "analyze":
        return _analyze(arguments)
    return _qdr(arguments)


def _analyze(arguments: argparse.Namespace) -> int:
    periodic = None
    if arguments.periodic is not None:
        a, b, c = arguments.periodic
        periodic = bool(a), bool(b), bool(c)
    try:
        convergence = ConvergenceOptions(
            core_max_iterations=arguments.core_max_iterations,
            weights_max_iterations=arguments.weights_max_iterations,
            charge_tolerance=arguments.charge_tolerance,
        )
        directory = (
            arguments.source if arguments.source.is_dir() else arguments.source.parent
        )
        control_path = directory / "job_control.txt"
        control = (
            read_job_control(control_path) if control_path.is_file() else JobControl()
        )
        method = arguments.method or control.charge_type or "ddec6"
        if arguments.hdf5 and method != "ddec6":
            return _error("HDF5 structure export requires DDEC6", command="analyze")
        atomic_densities = (
            control.print_atomic_densities
            if arguments.atomic_densities is None
            else arguments.atomic_densities
        )
        compute_bos = (
            control.compute_bos is not False
            if arguments.bonds is None
            else arguments.bonds
        )
        grid = read_density(
            arguments.source,
            format=arguments.format,
            periodic=periodic,
            net_charge=arguments.charge,
            core_electrons=arguments.core_electrons,
            density_kind=arguments.density_kind,
        )
        result = compute_ddec(
            grid, method=method, compute_bos=compute_bos, convergence=convergence
        )
        paths = write_density_results(
            result,
            arguments.output_dir,
            qdr=method == "ddec6" and not arguments.no_qdr and compute_bos,
            atomic_densities=bool(atomic_densities) and compute_bos,
            qdr_solver=arguments.qdr_solver,
            hdf5=arguments.hdf5,
            total_charge=grid.net_charge,
        )
    except (OSError, ValueError) as error:
        return _error(str(error), command="analyze")
    print(f"Computed {method.upper()} for {grid.natoms} atoms")
    for name, path in paths.items():
        print(f"Wrote {name} to {path}")
    return 0


def _qdr(arguments: argparse.Namespace) -> int:
    directory: Path = arguments.directory
    log_path: Path = arguments.log or directory / LOG_FILE
    output: Path = arguments.output or directory / OUTPUT_FILE
    try:
        inputs = _qdr_input_paths(directory, arguments.charges, arguments.overlaps)
        _check_destination(log_path, (*inputs, output))
    except (OSError, ValueError) as error:
        return _error(str(error))
    try:
        handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    except OSError as error:
        return _error(f"cannot write the log file: {error}")
    handler.setFormatter(logging.Formatter("%(message)s"))
    package_logger = logging.getLogger("py_chargemol")
    previous_level = package_logger.level
    package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)
    try:
        result = run_qdr(
            directory,
            charges_file=arguments.charges,
            overlaps_file=arguments.overlaps,
            output_file=arguments.output,
            solver=arguments.solver,
        )
    except (OSError, ValueError) as error:
        package_logger.error("%s. Program will terminate.", error)
        return _error(str(error))
    finally:
        package_logger.setLevel(previous_level)
        package_logger.removeHandler(handler)
        handler.close()

    if result is None:
        print(
            f"Single-atom input, nothing written to {output}. Log saved to {log_path}."
        )
    else:
        print(f"Wrote QDR point charges for {len(result.charges)} atoms to {output}")
    return 0


def _error(message: str, *, command: str = "qdr") -> int:
    print(f"py-chargemol {command}: error: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
