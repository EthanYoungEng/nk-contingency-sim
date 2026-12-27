"""Island-aware linear / DC-style flow redistribution solver."""

from __future__ import annotations

import numpy as np

from nk_sim.topology import Network, connected_components
from nk_sim.types import FlowSolution

OVERLOAD_TOLERANCE = 1e-9


def _balance_island(
    generation: np.ndarray,
    demand: np.ndarray,
    nodes: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Curtail generation or shed demand so each island is power-balanced."""
    gen = generation.copy()
    dem = demand.copy()
    island_gen = float(generation[list(nodes)].sum())
    island_dem = float(demand[list(nodes)].sum())
    unserved = 0.0
    curtailed = 0.0
    idx = list(nodes)
    if island_dem > island_gen + 1e-12:
        unserved = island_dem - island_gen
        scale = island_gen / island_dem if island_dem > 0 else 0.0
        dem[idx] = demand[idx] * scale
    elif island_gen > island_dem + 1e-12:
        curtailed = island_gen - island_dem
        scale = island_dem / island_gen if island_gen > 0 else 0.0
        gen[idx] = generation[idx] * scale
    return gen, dem, unserved, curtailed


def _solve_island_angles(
    network: Network,
    nodes: tuple[int, ...],
    local_edges: list[int],
    injections: np.ndarray,
) -> np.ndarray:
    """Solve B theta = P on one connected island with the lowest node as slack."""
    index = {node: i for i, node in enumerate(nodes)}
    size = len(nodes)
    laplacian = np.zeros((size, size), dtype=float)
    for edge_index in local_edges:
        u, v = network.edges[edge_index]
        susceptance = 1.0 / float(network.impedance[edge_index])
        a, b = index[u], index[v]
        laplacian[a, a] += susceptance
        laplacian[b, b] += susceptance
        laplacian[a, b] -= susceptance
        laplacian[b, a] -= susceptance

    theta = np.zeros(size, dtype=float)
    if size == 1:
        return theta
    reduced = laplacian[1:, 1:]
    rhs = injections[1:]
    theta[1:] = np.linalg.solve(reduced, rhs)
    return theta


def solve_linear_flow(
    network: Network,
    failed_edges: tuple[int, ...] | list[int] | np.ndarray | None = None,
) -> FlowSolution:
    """Redistribute flow after removing failed edges, solving each island separately."""
    active = np.ones(network.n_edges, dtype=bool)
    if failed_edges is not None:
        for edge_index in failed_edges:
            if edge_index < 0 or edge_index >= network.n_edges:
                raise ValueError(f"edge index {edge_index} is out of range")
            active[int(edge_index)] = False

    islands = connected_components(network, active)
    generation = network.generation.copy()
    demand = network.demand.copy()
    flows = np.zeros(network.n_edges, dtype=float)
    unserved = 0.0
    curtailed = 0.0

    for island in islands:
        generation, demand, island_unserved, island_curtailed = _balance_island(
            generation, demand, island
        )
        unserved += island_unserved
        curtailed += island_curtailed
        node_set = set(island)
        local_edges = [
            edge_index
            for edge_index, (u, v) in enumerate(network.edges)
            if active[edge_index] and u in node_set and v in node_set
        ]
        injections = np.array(
            [generation[node] - demand[node] for node in island],
            dtype=float,
        )
        try:
            theta_local = _solve_island_angles(network, island, local_edges, injections)
        except np.linalg.LinAlgError:
            unserved += float(demand[list(island)].sum())
            continue
        index = {node: i for i, node in enumerate(island)}
        for edge_index in local_edges:
            u, v = network.edges[edge_index]
            flows[edge_index] = (theta_local[index[u]] - theta_local[index[v]]) / float(
                network.impedance[edge_index]
            )

    injections = generation - demand
    loadings = np.abs(flows) / network.capacity
    n_overloaded = int(np.sum(loadings > 1.0 + OVERLOAD_TOLERANCE))
    residual = _conservation_residual(network, active, flows, injections)
    return FlowSolution(
        flows=tuple(float(x) for x in flows),
        loadings=tuple(float(x) for x in loadings),
        injections=tuple(float(x) for x in injections),
        islands=tuple(tuple(sorted(island)) for island in islands),
        unserved_demand=float(unserved),
        curtailed_generation=float(curtailed),
        max_loading=float(loadings.max() if loadings.size else 0.0),
        n_overloaded=n_overloaded,
        conservation_residual=float(residual),
    )


def _conservation_residual(
    network: Network,
    active: np.ndarray,
    flows: np.ndarray,
    injections: np.ndarray,
) -> float:
    """Max absolute mismatch between nodal injection and net outgoing flow."""
    net_out = np.zeros(network.n_nodes, dtype=float)
    for edge_index, (u, v) in enumerate(network.edges):
        if not active[edge_index]:
            continue
        net_out[u] += flows[edge_index]
        net_out[v] -= flows[edge_index]
    return float(np.max(np.abs(net_out - injections)))


def overloaded_edges(solution: FlowSolution, tolerance: float = OVERLOAD_TOLERANCE) -> list[int]:
    return [i for i, loading in enumerate(solution.loadings) if loading > 1.0 + tolerance]
