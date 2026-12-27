"""Sequential cascading overload model."""

from __future__ import annotations

from nk_sim.solver import overloaded_edges, solve_linear_flow
from nk_sim.topology import Network
from nk_sim.types import CascadeResult

DEFAULT_MAX_CASCADE_STEPS = 32


def simulate_cascade(
    network: Network,
    initial_failures: tuple[int, ...] | list[int],
    max_steps: int = DEFAULT_MAX_CASCADE_STEPS,
) -> CascadeResult:
    """Trip overloaded edges in successive stages until the network is stable."""
    initial = tuple(sorted({int(e) for e in initial_failures}))
    tripped = set(initial)
    stages: list[tuple[int, ...]] = []
    solution = solve_linear_flow(network, tuple(sorted(tripped)))

    for _ in range(max_steps):
        newly = tuple(
            edge_index
            for edge_index in overloaded_edges(solution)
            if edge_index not in tripped
        )
        if not newly:
            break
        stages.append(newly)
        tripped.update(newly)
        solution = solve_linear_flow(network, tuple(sorted(tripped)))

    cascade_trips = tuple(sorted(tripped - set(initial)))
    return CascadeResult(
        initial_failures=initial,
        cascade_trips=cascade_trips,
        stages=tuple(stages),
        solution=solution,
        cascade_depth=len(stages),
    )
