"""Threaded density passes with disjoint destinations for grid scatters."""

import logging
import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from py_chargemol import _jit

if TYPE_CHECKING:
    from py_chargemol.density.grid import AtomicSample

_MIN_PARALLEL_POINTS = 1 << 20
_logger = logging.getLogger(__name__)

type ScatterSlab = list[tuple[int, slice]]


@dataclass(frozen=True, slots=True)
class GridWorkers:
    """Workers and an ordered set of scatter slices for one calculation."""

    pool: ThreadPoolExecutor
    slabs: list[ScatterSlab]

    def scatter(self, update: Callable[[ScatterSlab], None]) -> None:
        """Update disjoint grid slabs and wait for every worker to finish."""
        for _ in self.pool.map(update, self.slabs):
            pass


@contextmanager
def parallel_grid(
    samples: Sequence[AtomicSample], planes: int
) -> Iterator[GridWorkers | None]:
    """Reuse bounded workers for the large, Numba-accelerated grid passes."""
    if not _jit.ENABLED or os.environ.get("NUMBA_DISABLE_JIT") == "1":
        yield None
        return
    setting = os.environ.get(
        "NUMBA_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1")
    )
    requested = int(setting.split(",", 1)[0])
    threads = min(requested, os.process_cpu_count() or 1, len(samples))
    if (
        threads <= 1
        or sum(len(sample.indices) for sample in samples) < _MIN_PARALLEL_POINTS
    ):
        _logger.info("Using 1 thread for density grid passes")
        yield None
        return
    slabs = _scatter_slabs(samples, planes, min(planes, 2 * threads))
    with ThreadPoolExecutor(threads, thread_name_prefix="py-chargemol") as pool:
        _logger.info("Using %d threads for density grid passes", threads)
        yield GridWorkers(pool, slabs)


def _scatter_slabs(
    samples: Sequence[AtomicSample], planes: int, count: int
) -> list[ScatterSlab]:
    """Group ordered sample slices by wrapped ranges of first-axis grid planes.

    The unwrapped first coordinate is sorted within every atom. Split it at
    each slab boundary in every periodic image, retaining atom and point order
    within a slab so repeated indices are accumulated in the serial order.
    """
    edges = np.linspace(0, planes, count + 1, dtype=np.int64)
    slabs: list[ScatterSlab] = [[] for _ in range(count)]
    for atom, sample in enumerate(samples):
        first_axis = sample.coordinates[:, 0]
        if not len(first_axis):
            continue
        first_image = int(first_axis[0]) // planes
        last_image = int(first_axis[-1]) // planes
        for image in range(first_image, last_image + 1):
            offsets = np.searchsorted(first_axis, edges + image * planes)
            for slab, start, stop in zip(slabs, offsets[:-1], offsets[1:], strict=True):
                if start != stop:
                    slab.append((atom, slice(start, stop)))
    return slabs
