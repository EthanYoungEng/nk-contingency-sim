"""Shared dataclasses for network state and simulation results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class FlowSolution:
    """Island-aware linear flow solution for one network state."""

    flows: tuple[float, ...]
    loadings: tuple[float, ...]
    injections: tuple[float, ...]
    islands: tuple[tuple[int, ...], ...]
    unserved_demand: float
    curtailed_generation: float
    max_loading: float
    n_overloaded: int
    conservation_residual: float

    @property
    def n_islands(self) -> int:
        return len(self.islands)


@dataclass(frozen=True)
class CascadeResult:
    """Sequential cascade outcome after an initial set of edge failures."""

    initial_failures: tuple[int, ...]
    cascade_trips: tuple[int, ...]
    stages: tuple[tuple[int, ...], ...]
    solution: FlowSolution
    cascade_depth: int

    @property
    def all_failed_edges(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.initial_failures) | set(self.cascade_trips)))


@dataclass(frozen=True)
class ContingencyResult:
    """Evaluated N-k contingency, including cascade and risk score."""

    failed_edges: tuple[int, ...]
    cascade_trips: tuple[int, ...]
    cascade_depth: int
    n_islands: int
    unserved_demand: float
    max_loading: float
    n_overloaded: int
    risk_score: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["failed_edges"] = list(self.failed_edges)
        payload["cascade_trips"] = list(self.cascade_trips)
        return payload


@dataclass(frozen=True)
class MitigationCandidate:
    """Candidate capacity or redundancy upgrade."""

    candidate_id: str
    kind: str
    description: str
    cost: float
    edge_index: int | None = None
    new_capacity: float | None = None
    new_edge: tuple[int, int] | None = None
    new_edge_capacity: float | None = None
    new_edge_impedance: float | None = None


@dataclass(frozen=True)
class MitigationResult:
    """Upgrade scored by risk reduction per unit cost."""

    candidate_id: str
    kind: str
    description: str
    cost: float
    baseline_risk: float
    upgraded_risk: float
    risk_reduction: float
    risk_reduction_per_cost: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SimulationReport:
    """Serializable report produced by the CLI, API, and engine."""

    network_name: str
    n_nodes: int
    n_edges: int
    k: int
    mode: str
    seed: int
    sample_size: int | None
    workers: int
    batch_size: int
    backend: str
    n_contingencies: int
    summary: dict[str, Any] = field(default_factory=dict)
    ranked: list[dict[str, Any]] = field(default_factory=list)
    mitigations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
