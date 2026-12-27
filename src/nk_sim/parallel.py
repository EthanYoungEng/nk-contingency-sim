"""Batched parallel contingency runner using ProcessPoolExecutor."""

from __future__ import annotations

import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor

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
) -> list[ContingencyResult]:
    """Evaluate contingencies serially or in memory-bounded process-pool batches."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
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
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(network,),
    ) as pool:
        for batch_result in pool.map(_evaluate_batch, batches, chunksize=1):
            results.extend(batch_result)
    return _sorted_results(results)


def _sorted_results(results: list[ContingencyResult]) -> list[ContingencyResult]:
    return sorted(results, key=lambda item: item.failed_edges)
