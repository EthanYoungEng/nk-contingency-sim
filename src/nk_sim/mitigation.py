"""Capacity and redundancy upgrades ranked by risk reduction per unit cost."""

from __future__ import annotations

from nk_sim.dispatch import evaluate_contingency
from nk_sim.ranking import rank_contingencies
from nk_sim.topology import Network
from nk_sim.types import ContingencyResult, MitigationCandidate, MitigationResult

CAPACITY_UPLIFT = 0.25
DEFAULT_SCENARIO_LIMIT = 20
DEFAULT_CANDIDATE_LIMIT = 8


def propose_candidates(
    network: Network,
    ranked: list[ContingencyResult],
    limit: int = DEFAULT_CANDIDATE_LIMIT,
) -> list[MitigationCandidate]:
    """Propose synthetic capacity and redundancy upgrades from stressed assets."""
    edge_stress = [0.0] * network.n_edges
    for result in ranked:
        weight = max(result.risk_score, 1e-9)
        for edge_index in result.failed_edges + result.cascade_trips:
            edge_stress[edge_index] += weight
        if result.max_loading > 1.0:
            for edge_index in result.failed_edges:
                edge_stress[edge_index] += result.max_loading

    stressed = sorted(range(network.n_edges), key=lambda i: (-edge_stress[i], i))
    candidates: list[MitigationCandidate] = []

    for edge_index in stressed:
        if len(candidates) >= max(1, limit - 2):
            break
        u, v = network.edges[edge_index]
        new_capacity = float(network.capacity[edge_index] * (1.0 + CAPACITY_UPLIFT))
        delta = new_capacity - float(network.capacity[edge_index])
        cost = round(delta * (1.0 + float(network.impedance[edge_index])), 4)
        candidates.append(
            MitigationCandidate(
                candidate_id=f"cap-E{edge_index:02d}",
                kind="capacity",
                description=(
                    f"Increase capacity of edge E{edge_index:02d} "
                    f"({u}-{v}) by {CAPACITY_UPLIFT:.0%}"
                ),
                cost=max(cost, 0.1),
                edge_index=edge_index,
                new_capacity=new_capacity,
            )
        )

    existing = {tuple(sorted(edge)) for edge in network.edges}
    redundancy_pairs = _redundancy_pairs(network)
    for u, v in redundancy_pairs:
        if len(candidates) >= limit:
            break
        key = (u, v) if u < v else (v, u)
        if key in existing:
            continue
        impedance = 0.16
        capacity = 18.0
        cost = round(12.0 + 8.0 * impedance, 4)
        candidates.append(
            MitigationCandidate(
                candidate_id=f"red-{key[0]:02d}-{key[1]:02d}",
                kind="redundancy",
                description=f"Add redundant edge between nodes N{key[0]:02d} and N{key[1]:02d}",
                cost=cost,
                new_edge=key,
                new_edge_capacity=capacity,
                new_edge_impedance=impedance,
            )
        )
        existing.add(key)

    return candidates[:limit]


def apply_candidate(network: Network, candidate: MitigationCandidate) -> Network:
    if candidate.kind == "capacity":
        if candidate.edge_index is None or candidate.new_capacity is None:
            raise ValueError("capacity candidate is missing edge data")
        return network.with_capacity(candidate.edge_index, candidate.new_capacity)
    if candidate.kind == "redundancy":
        if (
            candidate.new_edge is None
            or candidate.new_edge_capacity is None
            or candidate.new_edge_impedance is None
        ):
            raise ValueError("redundancy candidate is missing edge data")
        u, v = candidate.new_edge
        return network.with_redundant_edge(
            u, v, candidate.new_edge_capacity, candidate.new_edge_impedance
        )
    raise ValueError(f"unknown candidate kind: {candidate.kind}")


def evaluate_mitigations(
    network: Network,
    ranked: list[ContingencyResult],
    scenario_limit: int = DEFAULT_SCENARIO_LIMIT,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    backend: str = "python",
) -> list[MitigationResult]:
    """Score upgrades by total risk reduction on the worst baseline scenarios."""
    scenarios = rank_contingencies(ranked, limit=min(scenario_limit, len(ranked)))
    baseline_risk = sum(item.risk_score for item in scenarios)
    candidates = propose_candidates(network, ranked, limit=candidate_limit)
    scored: list[MitigationResult] = []
    for candidate in candidates:
        upgraded = apply_candidate(network, candidate)
        upgraded_risk = 0.0
        for scenario in scenarios:
            # Redundancy adds an edge, so original failed-edge indices remain valid.
            upgraded_risk += evaluate_contingency(
                upgraded, scenario.failed_edges, backend=backend
            ).risk_score
        reduction = baseline_risk - upgraded_risk
        scored.append(
            MitigationResult(
                candidate_id=candidate.candidate_id,
                kind=candidate.kind,
                description=candidate.description,
                cost=candidate.cost,
                baseline_risk=baseline_risk,
                upgraded_risk=upgraded_risk,
                risk_reduction=reduction,
                risk_reduction_per_cost=reduction / candidate.cost,
            )
        )
    return sorted(
        scored,
        key=lambda item: (-item.risk_reduction_per_cost, -item.risk_reduction, item.candidate_id),
    )


def _redundancy_pairs(network: Network) -> list[tuple[int, int]]:
    degree = [0] * network.n_nodes
    neighbors: list[set[int]] = [set() for _ in range(network.n_nodes)]
    for u, v in network.edges:
        degree[u] += 1
        degree[v] += 1
        neighbors[u].add(v)
        neighbors[v].add(u)

    pairs: list[tuple[int, int]] = []
    low_degree = [node for node in range(network.n_nodes) if degree[node] <= 2]
    for node in low_degree:
        for other in range(network.n_nodes):
            if other == node or other in neighbors[node]:
                continue
            key = (node, other) if node < other else (other, node)
            if key not in pairs:
                pairs.append(key)
            if len(pairs) >= 4:
                return pairs
    # Fallback synthetic chords across distant high-generation nodes.
    sources = sorted(range(network.n_nodes), key=lambda i: -float(network.generation[i]))
    for i, u in enumerate(sources[:4]):
        for v in sources[i + 1 : 4]:
            key = (u, v) if u < v else (v, u)
            if v not in neighbors[u] and key not in pairs:
                pairs.append(key)
    return pairs
