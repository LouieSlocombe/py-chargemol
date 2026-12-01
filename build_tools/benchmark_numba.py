"""Measure first-use and warmed density analyses on the shipped fixtures.

Run from a checkout with py-chargemol installed. Select the NumPy implementation
with PY_CHARGEMOL_DISABLE_JIT=1 before starting Python. Input reading is measured
separately, including wavefunction-to-grid construction for the ozone case.
"""

# ruff: noqa: INP001 -- Standalone development script.

import argparse
import cProfile
import json
import os
import platform
import pstats
import sys
from importlib.metadata import PackageNotFoundError, version
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import py_chargemol
from py_chargemol import DensityGrid, _jit, compute_ddec, read_density
from py_chargemol.density.analysis import _multipoles, atomic_samples
from py_chargemol.density.core import (
    _corrected_density,
    _local_averages,
    partition_core,
    sum_radial_weights,
)
from py_chargemol.density.ddec3 import partition_ddec3
from py_chargemol.density.partition import partition_ddec6

_CASES = ("quartz", "nacl3", "ozone")
_LARGE_CASE = "quartz-supercell"
_FIXTURES = Path(__file__).resolve().parents[1] / "test" / "density_examples"
_PHASES = {
    "grid_samples": (atomic_samples,),
    "core_partition": (partition_core,),
    "radial_weights": (sum_radial_weights,),
    "core_correction": (_corrected_density,),
    "core_local_averages": (_local_averages,),
    "ddec_partition": (partition_ddec3, partition_ddec6),
    "multipoles": (_multipoles,),
}


def _positive_count(value: str) -> int:
    count = int(value)
    if count < 1:
        msg = "repeat must be at least 1"
        raise argparse.ArgumentTypeError(msg)
    return count


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _load_grid(case: str, source: Path | None) -> DensityGrid:
    if source is not None:
        return read_density(source)
    if case == "ozone":
        return read_density(_FIXTURES / "ozone_triplet_PW91.wfx")
    name = {"nacl3": "nacl", _LARGE_CASE: "quartz"}.get(case, case)
    metadata = json.loads((_FIXTURES / f"{name}.json").read_text())
    fields = {}
    for field in ("density", "core_density", "pseudodensity"):
        with np.load(_FIXTURES / f"{name}_{field}.npz", allow_pickle=False) as archive:
            fields[field] = archive["values"]
    atomic_numbers = np.array(metadata["atomic_numbers"])
    positions = np.array(metadata["positions"])
    core_electrons = np.array(metadata["core_electrons"])
    steps = np.array(metadata["steps"])
    net_charge = metadata["net_charge"]
    if case == _LARGE_CASE:
        tiles = (2, 2, 2)
        copies = int(np.prod(tiles))
        cell = np.asarray(fields["density"].shape)[:, None] * steps
        shifts = np.array(list(product(*(range(count) for count in tiles)))) @ cell
        positions = (positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        atomic_numbers = np.tile(atomic_numbers, copies)
        core_electrons = np.tile(core_electrons, copies)
        net_charge *= copies
        fields = {field: np.tile(values, tiles) for field, values in fields.items()}
    return DensityGrid(
        atomic_numbers=atomic_numbers,
        positions=positions,
        origin=np.array(metadata["origin"]),
        steps=steps,
        core_electrons=core_electrons,
        periodic=tuple(metadata["periodic"]),
        net_charge=net_charge,
        **fields,
    )


def _phase_times(profiler: cProfile.Profile) -> dict[str, float]:
    entries = pstats.Stats(profiler).stats
    return {
        phase: sum(
            entries.get(
                (code.co_filename, code.co_firstlineno, code.co_name), (0,) * 5
            )[3]
            for code in (function.__code__ for function in functions)
        )
        for phase, functions in _PHASES.items()
    }


def _peak_rss_bytes() -> int | None:
    if sys.platform != "darwin" and not sys.platform.startswith("linux"):
        return None
    import resource  # noqa: PLC0415 -- resource is unavailable on Windows.

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _measure(case: str, args: argparse.Namespace) -> dict[str, object]:
    started = perf_counter()
    grid = _load_grid(case, args.source)
    input_seconds = perf_counter() - started
    method = args.method or ("ddec3" if case == "nacl3" else "ddec6")
    options = {
        "compute_bos": not args.charges_only,
        "compute_spin": not args.charges_only,
    }
    started = perf_counter()
    result = compute_ddec(grid, method=method, **options)
    first_seconds = perf_counter() - started
    repeated_seconds = []
    for _ in range(args.repeat):
        started = perf_counter()
        result = compute_ddec(grid, method=method, **options)
        repeated_seconds.append(perf_counter() - started)
    phases = None
    if args.phases or args.profile_dir is not None:
        with cProfile.Profile() as profiler:
            compute_ddec(grid, method=method, **options)
        phases = _phase_times(profiler)
        if args.profile_dir is not None:
            args.profile_dir.mkdir(parents=True, exist_ok=True)
            profiler.dump_stats(args.profile_dir / f"{case}.prof")
    return {
        "case": case,
        "method": method,
        "atoms": grid.natoms,
        "grid_shape": grid.density.shape,
        "input_seconds": input_seconds,
        "first_analysis_seconds": first_seconds,
        "repeated_analysis_seconds": repeated_seconds,
        "median_repeated_analysis_seconds": median(repeated_seconds),
        "charge_iterations": result.iterations,
        "spin_iterations": None if result.spin is None else result.spin.iterations,
        "profiled_phases_seconds": phases,
    }


def main() -> None:
    """Write JSON timings, optionally saving a separate warmed CPU profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--case", choices=("all", *_CASES, _LARGE_CASE), default="all"
    )
    selection.add_argument(
        "--source", type=Path, help="benchmark a density file or directory"
    )
    parser.add_argument(
        "--method", choices=("ddec6", "ddec3"), help="override the DDEC method"
    )
    parser.add_argument(
        "--charges-only", action="store_true", help="skip bond orders and spin"
    )
    parser.add_argument(
        "--phases", action="store_true", help="profile individual analysis phases"
    )
    parser.add_argument(
        "--repeat", type=_positive_count, default=3, help="warmed runs per case"
    )
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    parser.add_argument(
        "--profile-dir", type=Path, help="save an extra warmed .prof run for each case"
    )
    args = parser.parse_args()
    cases = (
        ("input",) if args.source else _CASES if args.case == "all" else (args.case,)
    )
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "numba": _package_version("numba"),
        "llvmlite": _package_version("llvmlite"),
        "py_chargemol": py_chargemol.__version__,
        "package_path": py_chargemol.__file__,
        "accelerated_path_selected": _jit.ENABLED,
        "environment": {
            name: os.environ.get(name)
            for name in (
                "PY_CHARGEMOL_DISABLE_JIT",
                "NUMBA_DISABLE_JIT",
                "NUMBA_CACHE_DIR",
                "NUMBA_NUM_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
        "source": None if args.source is None else str(args.source),
        "timing_scope": (
            "DDEC without bonds or spin"
            if args.charges_only
            else "DDEC with bonds and available spin"
        ),
        "first_use_note": (
            "First analysis includes any compilation or cache loading needed in this "
            "process. Earlier cases may already have compiled shared kernels."
        ),
        "cases": [_measure(case, args) for case in cases],
        "process_peak_rss_bytes": _peak_rss_bytes(),
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
