"""Synthetic network topology and the built-in 20-node / 32-edge benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BENCHMARK_NAME = "ieee-style-20"

# Frozen IEEE-style synthetic benchmark. Values are invented for this repository
# and do not correspond to any real network, corridor, or facility.
_BENCHMARK_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (12, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (16, 17),
    (17, 18),
    (18, 19),
    (19, 0),
    (0, 6),
    (0, 10),
    (1, 8),
    (2, 12),
    (3, 15),
    (4, 11),
    (5, 13),
    (6, 16),
    (8, 18),
    (9, 17),
    (10, 19),
    (12, 18),
)

_BENCHMARK_IMPEDANCE = np.array(
    [
        0.12, 0.18, 0.15, 0.22, 0.11, 0.19, 0.14, 0.25, 0.16, 0.13,
        0.21, 0.17, 0.12, 0.20, 0.15, 0.18, 0.23, 0.14, 0.16, 0.19,
        0.10, 0.24, 0.13, 0.17, 0.21, 0.15, 0.18, 0.12, 0.20, 0.16,
        0.14, 0.22,
    ],
    dtype=float,
)

_BENCHMARK_CAPACITY = np.array(
    [
        60.051, 14.000, 20.634, 18.805, 14.000, 39.910, 41.503, 14.000,
        14.000, 46.474, 39.258, 14.000, 17.841, 14.000, 14.000, 39.725,
        28.125, 14.000, 41.304, 14.000, 15.963, 14.000, 14.000, 14.000,
        14.000, 14.000, 14.000, 14.000, 14.000, 14.000, 14.000, 14.000,
    ],
    dtype=float,
)

_BENCHMARK_GENERATION = np.array(
    [
        72.0, 0.0, 0.0, 48.0, 0.0, 0.0, 55.0, 0.0, 0.0, 0.0,
        64.0, 0.0, 0.0, 36.0, 0.0, 0.0, 50.0, 0.0, 0.0, 35.0,
    ],
    dtype=float,
)

_BENCHMARK_DEMAND = np.array(
    [
        12.0, 22.0, 18.0, 14.0, 24.0, 20.0, 10.0, 23.0, 18.0, 21.0,
        11.0, 19.0, 24.0, 13.0, 17.0, 26.0, 9.0, 22.0, 20.0, 17.0,
    ],
    dtype=float,
)


@dataclass(frozen=True)
class Network:
    """Undirected synthetic flow network with nodal injections and edge limits."""

    name: str
    n_nodes: int
    edges: tuple[tuple[int, int], ...]
    impedance: np.ndarray
    capacity: np.ndarray
    generation: np.ndarray
    demand: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "impedance", np.asarray(self.impedance, dtype=float))
        object.__setattr__(self, "capacity", np.asarray(self.capacity, dtype=float))
        object.__setattr__(self, "generation", np.asarray(self.generation, dtype=float))
        object.__setattr__(self, "demand", np.asarray(self.demand, dtype=float))
        self.validate()

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def injections(self) -> np.ndarray:
        return self.generation - self.demand

    def validate(self) -> None:
        if self.n_nodes < 2:
            raise ValueError("network must contain at least two nodes")
        if len(self.edges) == 0:
            raise ValueError("network must contain at least one edge")
        if self.impedance.shape != (self.n_edges,):
            raise ValueError("impedance length must match edge count")
        if self.capacity.shape != (self.n_edges,):
            raise ValueError("capacity length must match edge count")
        if self.generation.shape != (self.n_nodes,):
            raise ValueError("generation length must match node count")
        if self.demand.shape != (self.n_nodes,):
            raise ValueError("demand length must match node count")
        if np.any(self.impedance <= 0):
            raise ValueError("all impedances must be positive")
        if np.any(self.capacity <= 0):
            raise ValueError("all capacities must be positive")
        if np.any(self.generation < 0) or np.any(self.demand < 0):
            raise ValueError("generation and demand must be non-negative")
        seen: set[tuple[int, int]] = set()
        for u, v in self.edges:
            if not (0 <= u < self.n_nodes and 0 <= v < self.n_nodes):
                raise ValueError(f"edge ({u}, {v}) references a missing node")
            if u == v:
                raise ValueError("self-loops are not allowed")
            key = (u, v) if u < v else (v, u)
            if key in seen:
                raise ValueError(f"duplicate undirected edge {key}")
            seen.add(key)

    def adjacency(self) -> list[list[int]]:
        adj: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for u, v in self.edges:
            adj[u].append(v)
            adj[v].append(u)
        return adj

    def is_connected(self, active_edges: np.ndarray | None = None) -> bool:
        return len(connected_components(self, active_edges)) == 1

    def with_capacity(self, edge_index: int, new_capacity: float) -> Network:
        capacity = self.capacity.copy()
        capacity[edge_index] = new_capacity
        return Network(
            name=self.name,
            n_nodes=self.n_nodes,
            edges=self.edges,
            impedance=self.impedance.copy(),
            capacity=capacity,
            generation=self.generation.copy(),
            demand=self.demand.copy(),
        )

    def with_redundant_edge(
        self,
        u: int,
        v: int,
        capacity: float,
        impedance: float,
    ) -> Network:
        edges = self.edges + ((u, v),)
        return Network(
            name=self.name,
            n_nodes=self.n_nodes,
            edges=edges,
            impedance=np.append(self.impedance, impedance),
            capacity=np.append(self.capacity, capacity),
            generation=self.generation.copy(),
            demand=self.demand.copy(),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "n_nodes": self.n_nodes,
            "n_edges": self.n_edges,
            "nodes": [
                {
                    "id": i,
                    "label": f"N{i:02d}",
                    "generation": float(self.generation[i]),
                    "demand": float(self.demand[i]),
                }
                for i in range(self.n_nodes)
            ],
            "edges": [
                {
                    "id": e,
                    "label": f"E{e:02d}",
                    "u": int(u),
                    "v": int(v),
                    "impedance": float(self.impedance[e]),
                    "capacity": float(self.capacity[e]),
                }
                for e, (u, v) in enumerate(self.edges)
            ],
            "total_generation": float(self.generation.sum()),
            "total_demand": float(self.demand.sum()),
        }


def connected_components(
    network: Network,
    active_edges: np.ndarray | None = None,
) -> list[tuple[int, ...]]:
    """Return connected components using only the active edge subset."""
    parent = list(range(network.n_nodes))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    if active_edges is None:
        indices = range(network.n_edges)
    else:
        indices = np.flatnonzero(active_edges)

    for edge_index in indices:
        u, v = network.edges[int(edge_index)]
        union(u, v)

    groups: dict[int, list[int]] = {}
    for node in range(network.n_nodes):
        groups.setdefault(find(node), []).append(node)
    return [tuple(nodes) for nodes in groups.values()]


def benchmark_network() -> Network:
    """Return the built-in 20-node / 32-edge IEEE-style synthetic benchmark."""
    return Network(
        name=BENCHMARK_NAME,
        n_nodes=20,
        edges=_BENCHMARK_EDGES,
        impedance=_BENCHMARK_IMPEDANCE.copy(),
        capacity=_BENCHMARK_CAPACITY.copy(),
        generation=_BENCHMARK_GENERATION.copy(),
        demand=_BENCHMARK_DEMAND.copy(),
    )


def generate_synthetic_network(
    n_nodes: int = 20,
    n_edges: int = 32,
    seed: int = 0,
    name: str | None = None,
) -> Network:
    """Build a connected synthetic network with balanced generation and demand."""
    if n_nodes < 2:
        raise ValueError("n_nodes must be at least 2")
    max_edges = n_nodes * (n_nodes - 1) // 2
    if n_edges < n_nodes - 1:
        raise ValueError("n_edges must be at least n_nodes - 1 to stay connected")
    if n_edges > max_edges:
        raise ValueError("n_edges exceeds the simple undirected complete graph")

    rng = np.random.default_rng(seed)
    nodes = list(range(n_nodes))
    rng.shuffle(nodes)

    edges: list[tuple[int, int]] = []
    used: set[tuple[int, int]] = set()
    for i in range(1, n_nodes):
        u = nodes[i]
        v = nodes[int(rng.integers(0, i))]
        key = (u, v) if u < v else (v, u)
        edges.append(key)
        used.add(key)

    candidates = [
        (i, j) for i in range(n_nodes) for j in range(i + 1, n_nodes) if (i, j) not in used
    ]
    rng.shuffle(candidates)
    for key in candidates:
        if len(edges) >= n_edges:
            break
        edges.append(key)
        used.add(key)

    impedance = 0.08 + 0.22 * rng.random(n_edges)
    generation = np.zeros(n_nodes, dtype=float)
    demand = np.zeros(n_nodes, dtype=float)

    n_sources = max(2, n_nodes // 4)
    source_nodes = rng.choice(n_nodes, size=n_sources, replace=False)
    generation[source_nodes] = rng.uniform(30.0, 80.0, size=n_sources)
    demand[:] = rng.uniform(8.0, 26.0, size=n_nodes)
    demand *= generation.sum() / demand.sum()

    # Capacity is assigned after a provisional unit-capacity solve so the intact
    # synthetic network remains feasible under linear flow.
    provisional = Network(
        name=name or f"synthetic-{n_nodes}-{n_edges}-s{seed}",
        n_nodes=n_nodes,
        edges=tuple(edges),
        impedance=impedance,
        capacity=np.full(n_edges, 1.0e6),
        generation=generation,
        demand=demand,
    )
    from nk_sim.solver import solve_linear_flow

    intact = solve_linear_flow(provisional)
    capacity = np.maximum(np.abs(np.asarray(intact.flows)) * 1.55, 12.0)
    return Network(
        name=provisional.name,
        n_nodes=n_nodes,
        edges=tuple(edges),
        impedance=impedance,
        capacity=capacity,
        generation=generation,
        demand=demand,
    )
