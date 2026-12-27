"""High-level simulation orchestration used by the CLI and REST API."""

from __future__ import annotations

from dataclasses import dataclass

from nk_sim.backend import resolve_backend
from nk_sim.contingency import (
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_SEED,
    iter_contingencies,
    resolve_mode,
)
from nk_sim.dispatch import evaluate_contingency
from nk_sim.mitigation import evaluate_mitigations
from nk_sim.parallel import run_contingencies
from nk_sim.ranking import rank_contingencies, summarize_results
from nk_sim.topology import Network, benchmark_network
from nk_sim.types import SimulationReport


@dataclass(frozen=True)
class SimulationConfig:
    k: int = 2
    workers: int = 1
    batch_size: int = 256
    mode: str = "auto"
    seed: int = DEFAULT_SEED
    sample_size: int = DEFAULT_SAMPLE_SIZE
    max_ranked: int = 25
    include_mitigations: bool = True
    mitigation_scenarios: int = 20
    backend: str = "auto"


def run_simulation(
    config: SimulationConfig | None = None,
    network: Network | None = None,
) -> SimulationReport:
    cfg = config or SimulationConfig()
    net = network or benchmark_network()
    if cfg.k < 1 or cfg.k > 15:
        raise ValueError("k must be between 1 and 15")
    if cfg.k > net.n_edges:
        raise ValueError("k cannot exceed the number of edges")

    mode = resolve_mode(cfg.k, cfg.mode, net.n_edges)
    backend = resolve_backend(cfg.backend)
    contingencies = iter_contingencies(
        n_edges=net.n_edges,
        k=cfg.k,
        mode=mode,
        seed=cfg.seed,
        sample_size=cfg.sample_size,
    )
    results = run_contingencies(
        net,
        contingencies,
        workers=cfg.workers,
        batch_size=cfg.batch_size,
        backend=backend,
    )
    ranked = rank_contingencies(results)
    intact = evaluate_contingency(net, tuple(), backend=backend)
    summary = summarize_results(results)
    summary["intact_max_loading"] = intact.max_loading
    summary["intact_unserved_demand"] = intact.unserved_demand
    summary["intact_risk"] = intact.risk_score
    summary["backend"] = backend

    mitigations = []
    if cfg.include_mitigations and ranked:
        mitigations = [
            item.to_dict()
            for item in evaluate_mitigations(
                net,
                ranked,
                scenario_limit=cfg.mitigation_scenarios,
                backend=backend,
            )
        ]

    return SimulationReport(
        network_name=net.name,
        n_nodes=net.n_nodes,
        n_edges=net.n_edges,
        k=cfg.k,
        mode=mode,
        seed=cfg.seed,
        sample_size=None if mode == "exhaustive" else cfg.sample_size,
        workers=cfg.workers,
        batch_size=cfg.batch_size,
        backend=backend,
        n_contingencies=len(results),
        summary=summary,
        ranked=[item.to_dict() for item in ranked[: cfg.max_ranked]],
        mitigations=mitigations,
    )
