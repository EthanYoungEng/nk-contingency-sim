"""Python adapters around the compiled C++20 kernel."""

from __future__ import annotations

import numpy as np

from nk_sim.cascade import DEFAULT_MAX_CASCADE_STEPS
from nk_sim.contingency import risk_score
from nk_sim.topology import Network
from nk_sim.types import CascadeResult, ContingencyResult, FlowSolution


def _require_core():
    try:
        from nk_sim import _nk_core
    except ImportError as exc:
        raise RuntimeError("C++ backend extension nk_sim._nk_core is not compiled") from exc
    return _nk_core


def _network_arrays(network: Network) -> tuple[np.ndarray, ...]:
    edges = np.asarray(network.edges, dtype=np.int32)
    return (
        edges[:, 0].copy(),
        edges[:, 1].copy(),
        np.ascontiguousarray(network.impedance, dtype=np.float64),
        np.ascontiguousarray(network.capacity, dtype=np.float64),
        np.ascontiguousarray(network.generation, dtype=np.float64),
        np.ascontiguousarray(network.demand, dtype=np.float64),
    )


def _flow_from_dict(payload: dict) -> FlowSolution:
    islands = tuple(tuple(int(node) for node in island) for island in payload["islands"])
    return FlowSolution(
        flows=tuple(float(x) for x in payload["flows"]),
        loadings=tuple(float(x) for x in payload["loadings"]),
        injections=tuple(float(x) for x in payload["injections"]),
        islands=islands,
        unserved_demand=float(payload["unserved_demand"]),
        curtailed_generation=float(payload["curtailed_generation"]),
        max_loading=float(payload["max_loading"]),
        n_overloaded=int(payload["n_overloaded"]),
        conservation_residual=float(payload["conservation_residual"]),
    )


def solve_linear_flow(
    network: Network,
    failed_edges: tuple[int, ...] | list[int] | None = None,
) -> FlowSolution:
    core = _require_core()
    edge_u, edge_v, impedance, capacity, generation, demand = _network_arrays(network)
    failed = np.asarray(list(failed_edges or ()), dtype=np.int32)
    payload = core.solve_flow(
        network.n_nodes,
        edge_u,
        edge_v,
        impedance,
        capacity,
        generation,
        demand,
        failed,
    )
    return _flow_from_dict(payload)


def simulate_cascade(
    network: Network,
    initial_failures: tuple[int, ...] | list[int],
    max_steps: int = DEFAULT_MAX_CASCADE_STEPS,
) -> CascadeResult:
    core = _require_core()
    edge_u, edge_v, impedance, capacity, generation, demand = _network_arrays(network)
    initial = np.asarray(list(initial_failures), dtype=np.int32)
    payload = core.simulate_cascade(
        network.n_nodes,
        edge_u,
        edge_v,
        impedance,
        capacity,
        generation,
        demand,
        initial,
        max_steps,
    )
    return CascadeResult(
        initial_failures=tuple(int(x) for x in payload["initial_failures"]),
        cascade_trips=tuple(int(x) for x in payload["cascade_trips"]),
        stages=(),
        solution=_flow_from_dict(payload["solution"]),
        cascade_depth=int(payload["cascade_depth"]),
    )


def evaluate_contingency(network: Network, failed_edges: tuple[int, ...]) -> ContingencyResult:
    cascade = simulate_cascade(network, failed_edges)
    solution = cascade.solution
    return ContingencyResult(
        failed_edges=tuple(sorted(failed_edges)),
        cascade_trips=cascade.cascade_trips,
        cascade_depth=cascade.cascade_depth,
        n_islands=solution.n_islands,
        unserved_demand=solution.unserved_demand,
        max_loading=solution.max_loading,
        n_overloaded=solution.n_overloaded,
        risk_score=risk_score(
            unserved_demand=solution.unserved_demand,
            cascade_trips=len(cascade.cascade_trips),
            n_islands=solution.n_islands,
            max_loading=solution.max_loading,
        ),
    )


def evaluate_contingencies(
    network: Network,
    contingencies: list[tuple[int, ...]],
    n_threads: int = 1,
    max_steps: int = DEFAULT_MAX_CASCADE_STEPS,
) -> list[ContingencyResult]:
    if not contingencies:
        return []
    core = _require_core()
    edge_u, edge_v, impedance, capacity, generation, demand = _network_arrays(network)
    table = np.asarray(contingencies, dtype=np.int32)
    rows = core.evaluate_contingencies(
        network.n_nodes,
        edge_u,
        edge_v,
        impedance,
        capacity,
        generation,
        demand,
        table,
        n_threads,
        max_steps,
    )
    results: list[ContingencyResult] = []
    for row in rows:
        results.append(
            ContingencyResult(
                failed_edges=tuple(int(x) for x in row["failed_edges"]),
                cascade_trips=tuple(int(x) for x in row["cascade_trips"]),
                cascade_depth=int(row["cascade_depth"]),
                n_islands=int(row["n_islands"]),
                unserved_demand=float(row["unserved_demand"]),
                max_loading=float(row["max_loading"]),
                n_overloaded=int(row["n_overloaded"]),
                risk_score=risk_score(
                    unserved_demand=float(row["unserved_demand"]),
                    cascade_trips=len(row["cascade_trips"]),
                    n_islands=int(row["n_islands"]),
                    max_loading=float(row["max_loading"]),
                ),
            )
        )
    return results
