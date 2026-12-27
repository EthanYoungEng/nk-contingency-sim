"""Batched parallel contingency runner using ProcessPoolExecutor."""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor

from nk_sim.backend import resolve_backend
from nk_sim.contingency import evaluate_contingencies, iter_batches
from nk_sim.topology import Network
from nk_sim.types import ContingencyResult

_WORKER_NETWORK: Network | None = None


def _limit_worker_threads() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _init_worker(network: Network) -> None:
    global _WORKER_NETWORK
    _limit_worker_threads()
    _WORKER_NETWORK = network


def _evaluate_batch(contingencies: list[tuple[int, ...]]) -> list[ContingencyResult]:
    if _WORKER_NETWORK is None:
        raise RuntimeError("worker network has not been initialized")
    return evaluate_contingencies(_WORKER_NETWORK, contingencies)


def run_contingencies(
    network: Network,
    contingencies: Iterable[tuple[int, ...]],
    workers: int = 1,
    batch_size: int = 256,
    backend: str = "python",
) -> list[ContingencyResult]:
    """Evaluate contingencies serially or in memory-bounded process-pool batches."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    resolved = resolve_backend(backend)
    if resolved == "cpp":
        return _run_cpp(network, contingencies, workers, batch_size)

    batches = list(iter_batches(contingencies, batch_size))
    if not batches:
        return []

    if workers == 1:
        results: list[ContingencyResult] = []
        for batch in batches:
            results.extend(evaluate_contingencies(network, batch))
        return _sorted_results(results)

    _limit_worker_threads()
    results = []
    # spawn avoids fork-after-threads issues when the C++/OpenMP extension is loaded.
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(network,),
        mp_context=mp.get_context("spawn"),
    ) as pool:
        for batch_result in pool.map(_evaluate_batch, batches, chunksize=1):
            results.extend(batch_result)
    return _sorted_results(results)


def _run_cpp(
    network: Network,
    contingencies: Iterable[tuple[int, ...]],
    workers: int,
    batch_size: int,
) -> list[ContingencyResult]:
    from nk_sim.cpp_backend import evaluate_contingencies as evaluate_cpp

    # One OpenMP/std::thread sweep keeps thread scaling visible. batch_size still
    # bounds the Python process-pool path; the C++ kernel stores only compact arrays.
    del batch_size
    cases = list(contingencies)
    if not cases:
        return []
    return _sorted_results(evaluate_cpp(network, cases, n_threads=workers))


def _sorted_results(results: list[ContingencyResult]) -> list[ContingencyResult]:
    return sorted(results, key=lambda item: item.failed_edges)
