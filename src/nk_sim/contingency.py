"""N-k contingency enumeration, sampling, and single-scenario evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from itertools import combinations

import numpy as np

from nk_sim.cascade import simulate_cascade
from nk_sim.topology import Network
from nk_sim.types import ContingencyResult

EXHAUSTIVE_K_MAX = 3
MAX_EXHAUSTIVE_COMBINATIONS = 50_000
DEFAULT_SAMPLE_SIZE = 512
DEFAULT_SEED = 42


def combination_count(n_edges: int, k: int) -> int:
    if k < 0 or k > n_edges:
        return 0
    return math.comb(n_edges, k)


def resolve_mode(k: int, mode: str, n_edges: int) -> str:
    if mode not in {"auto", "exhaustive", "sample"}:
        raise ValueError("mode must be 'auto', 'exhaustive', or 'sample'")
    if mode == "auto":
        return "exhaustive" if k <= EXHAUSTIVE_K_MAX else "sample"
    if mode == "exhaustive":
        total = combination_count(n_edges, k)
        if total > MAX_EXHAUSTIVE_COMBINATIONS:
            raise ValueError(
                f"exhaustive mode for k={k} would evaluate {total} combinations; "
                f"limit is {MAX_EXHAUSTIVE_COMBINATIONS}. Use sample mode instead."
            )
    return mode


def iter_contingencies(
    n_edges: int,
    k: int,
    mode: str = "auto",
    seed: int = DEFAULT_SEED,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> Iterator[tuple[int, ...]]:
    """Yield memory-bounded k-edge failure sets in deterministic order."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if k > n_edges:
        raise ValueError("k cannot exceed the number of edges")
    resolved = resolve_mode(k, mode, n_edges)
    if resolved == "exhaustive":
        yield from combinations(range(n_edges), k)
        return

    total = combination_count(n_edges, k)
    target = min(sample_size, total)
    if target == total:
        yield from combinations(range(n_edges), k)
        return

    rng = np.random.default_rng(seed)
    seen: set[tuple[int, ...]] = set()
    while len(seen) < target:
        draw = rng.choice(n_edges, size=k, replace=False)
        combo = tuple(sorted(int(x) for x in draw))
        seen.add(combo)
    yield from sorted(seen)


def iter_batches(
    contingencies: Iterable[tuple[int, ...]],
    batch_size: int,
) -> Iterator[list[tuple[int, ...]]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    batch: list[tuple[int, ...]] = []
    for item in contingencies:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def risk_score(
    unserved_demand: float,
    cascade_trips: int,
    n_islands: int,
    max_loading: float,
) -> float:
    """Composite severity used to rank contingencies."""
    overload = max(0.0, max_loading - 1.0)
    return (
        10.0 * unserved_demand
        + 5.0 * cascade_trips
        + 3.0 * max(0, n_islands - 1)
        + 2.0 * overload
        + 0.1 * max_loading
    )


def evaluate_contingency(network: Network, failed_edges: tuple[int, ...]) -> ContingencyResult:
    cascade = simulate_cascade(network, failed_edges)
    solution = cascade.solution
    score = risk_score(
        unserved_demand=solution.unserved_demand,
        cascade_trips=len(cascade.cascade_trips),
        n_islands=solution.n_islands,
        max_loading=solution.max_loading,
    )
    return ContingencyResult(
        failed_edges=tuple(sorted(failed_edges)),
        cascade_trips=cascade.cascade_trips,
        cascade_depth=cascade.cascade_depth,
        n_islands=solution.n_islands,
        unserved_demand=solution.unserved_demand,
        max_loading=solution.max_loading,
        n_overloaded=solution.n_overloaded,
        risk_score=score,
    )


def evaluate_contingencies(
    network: Network,
    contingencies: Iterable[tuple[int, ...]],
) -> list[ContingencyResult]:
    return [evaluate_contingency(network, combo) for combo in contingencies]
