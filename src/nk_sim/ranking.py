"""Worst-case contingency ranking."""

from __future__ import annotations

from nk_sim.types import ContingencyResult


def rank_contingencies(
    results: list[ContingencyResult],
    limit: int | None = None,
) -> list[ContingencyResult]:
    """Return contingencies ordered by descending risk, then failed-edge tuple."""
    ranked = sorted(
        results,
        key=lambda item: (-item.risk_score, -item.unserved_demand, item.failed_edges),
    )
    if limit is None:
        return ranked
    if limit < 1:
        raise ValueError("limit must be at least 1")
    return ranked[:limit]


def summarize_results(results: list[ContingencyResult]) -> dict[str, float | int]:
    if not results:
        return {
            "n_contingencies": 0,
            "worst_risk": 0.0,
            "mean_risk": 0.0,
            "n_with_unserved_demand": 0,
            "n_islanded": 0,
            "n_cascaded": 0,
            "max_unserved_demand": 0.0,
            "max_loading": 0.0,
        }
    risks = [item.risk_score for item in results]
    return {
        "n_contingencies": len(results),
        "worst_risk": max(risks),
        "mean_risk": sum(risks) / len(risks),
        "n_with_unserved_demand": sum(1 for item in results if item.unserved_demand > 1e-9),
        "n_islanded": sum(1 for item in results if item.n_islands > 1),
        "n_cascaded": sum(1 for item in results if item.cascade_trips),
        "max_unserved_demand": max(item.unserved_demand for item in results),
        "max_loading": max(item.max_loading for item in results),
    }
