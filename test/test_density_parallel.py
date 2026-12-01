"""Threaded density passes retain the original point and reduction order."""

import logging
import os

import numpy as np
import pytest

from py_chargemol import DensityGrid, _jit
from py_chargemol.density import _parallel
from py_chargemol.density.core import _corrected_density, _local_averages
from py_chargemol.density.grid import (
    NSHELLS,
    atomic_samples,
    shell_counts,
    sum_radial_weights,
)


@pytest.fixture
def periodic_grid() -> DensityGrid:
    # The first two atoms both wrap around the first axis more than once.
    # The third atom is outside the nonperiodic second axis.
    return DensityGrid(
        atomic_numbers=np.array([6, 8, 7]),
        positions=np.array([[-0.7, 2.2, 0.9], [5.1, 4.0, 2.2], [0.5, 90.0, 0.0]]),
        density=np.linspace(0.02, 0.6, 24).reshape(3, 4, 2),
        origin=np.zeros(3),
        steps=np.diag([2.0, 2.0, 2.0]),
        periodic=(True, False, True),
    )


def test_periodic_grid_passes_are_bitwise_identical(
    periodic_grid: DensityGrid,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(_jit, "ENABLED", True)
    monkeypatch.setattr(_parallel, "_MIN_PARALLEL_POINTS", 0)
    monkeypatch.setattr(os, "process_cpu_count", lambda: 4)
    monkeypatch.delenv("NUMBA_DISABLE_JIT", raising=False)
    monkeypatch.setenv("NUMBA_NUM_THREADS", "2")
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    caplog.set_level(logging.INFO, logger=_parallel.__name__)

    samples = atomic_samples(periodic_grid)
    weights = np.geomspace(0.91, 1e-5, 3 * NSHELLS).reshape(3, NSHELLS)
    density = periodic_grid.density.ravel()
    counts = shell_counts(samples)
    delta = np.array([0.2, -0.02, 0.5])
    volume = periodic_grid.pixel_volume
    pseudo = sum_radial_weights(weights, samples, len(density))

    with _parallel.parallel_grid(samples, periodic_grid.density.shape[0]) as workers:
        assert workers is not None
        np.testing.assert_array_equal(
            sum_radial_weights(weights, samples, len(density), workers=workers), pseudo
        )
        np.testing.assert_array_equal(
            _corrected_density(
                density,
                weights,
                pseudo,
                samples,
                delta,
                pixel_volume=volume,
                workers=workers,
            ),
            _corrected_density(
                density, weights, pseudo, samples, delta, pixel_volume=volume
            ),
        )
        for parallel, serial in zip(
            _local_averages(density, weights, pseudo, samples, counts, workers=workers),
            _local_averages(density, weights, pseudo, samples, counts),
            strict=True,
        ):
            np.testing.assert_array_equal(parallel, serial)

    assert "Using 2 threads for density grid passes" in caplog.text


@pytest.mark.parametrize("serial_cause", ["disabled", "cpu", "size", None])
def test_openmp_thread_fallback(
    periodic_grid: DensityGrid,
    monkeypatch: pytest.MonkeyPatch,
    serial_cause: str | None,
) -> None:
    monkeypatch.setattr(_jit, "ENABLED", True)
    monkeypatch.setattr(
        _parallel, "_MIN_PARALLEL_POINTS", 10_000 if serial_cause == "size" else 0
    )
    monkeypatch.setattr(
        os, "process_cpu_count", lambda: None if serial_cause == "cpu" else 4
    )
    monkeypatch.setenv("NUMBA_DISABLE_JIT", "1" if serial_cause == "disabled" else "0")
    monkeypatch.delenv("NUMBA_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "2,1")

    with _parallel.parallel_grid(atomic_samples(periodic_grid), 3) as workers:
        assert (workers is not None) == (serial_cause is None)
