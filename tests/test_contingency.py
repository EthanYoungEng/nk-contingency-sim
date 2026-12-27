import math

import pytest

from nk_sim.contingency import (
    combination_count,
    evaluate_contingency,
    iter_contingencies,
    resolve_mode,
)
from nk_sim.parallel import run_contingencies
from nk_sim.ranking import rank_contingencies, summarize_results


def test_combination_counts_for_benchmark(network):
    assert combination_count(network.n_edges, 1) == 32
    assert combination_count(network.n_edges, 2) == 496
    assert combination_count(network.n_edges, 3) == 4960
    assert math.comb(32, 3) == 4960


def test_exhaustive_k1_enumerates_every_edge(network):
    combos = list(iter_contingencies(network.n_edges, 1, mode="exhaustive"))
    assert len(combos) == 32
    assert combos[0] == (0,)
    assert combos[-1] == (31,)


def test_auto_mode_samples_above_k_three(network):
    assert resolve_mode(2, "auto", network.n_edges) == "exhaustive"
    assert resolve_mode(4, "auto", network.n_edges) == "sample"


def test_seeded_sampling_is_deterministic(network):
    first = list(iter_contingencies(network.n_edges, 5, mode="sample", seed=7, sample_size=40))
    second = list(iter_contingencies(network.n_edges, 5, mode="sample", seed=7, sample_size=40))
    third = list(iter_contingencies(network.n_edges, 5, mode="sample", seed=8, sample_size=40))
    assert first == second
    assert len(first) == 40
    assert first != third
    assert first == sorted(first)


def test_sampling_through_k_fifteen(network):
    combos = list(iter_contingencies(network.n_edges, 15, mode="sample", seed=42, sample_size=12))
    assert len(combos) == 12
    assert all(len(combo) == 15 for combo in combos)


def test_serial_and_parallel_results_match(network):
    combos = list(iter_contingencies(network.n_edges, 2, mode="exhaustive"))
    serial = run_contingencies(network, combos, workers=1, batch_size=64)
    parallel = run_contingencies(network, combos, workers=2, batch_size=64)
    assert [item.failed_edges for item in serial] == [item.failed_edges for item in parallel]
    for left, right in zip(serial, parallel, strict=True):
        assert left.risk_score == pytest.approx(right.risk_score)
        assert left.unserved_demand == pytest.approx(right.unserved_demand)
        assert left.cascade_trips == right.cascade_trips
        assert left.n_islands == right.n_islands


def test_batch_size_does_not_change_results(network):
    combos = list(iter_contingencies(network.n_edges, 1, mode="exhaustive"))
    small = run_contingencies(network, combos, workers=2, batch_size=3)
    large = run_contingencies(network, combos, workers=2, batch_size=32)
    assert [item.to_dict() for item in small] == [item.to_dict() for item in large]


def test_ranking_orders_by_descending_risk(network):
    combos = list(iter_contingencies(network.n_edges, 1, mode="exhaustive"))
    results = run_contingencies(network, combos, workers=1, batch_size=16)
    ranked = rank_contingencies(results)
    scores = [item.risk_score for item in ranked]
    assert scores == sorted(scores, reverse=True)
    intact = evaluate_contingency(network, ())
    assert ranked[0].risk_score > intact.risk_score
    summary = summarize_results(results)
    assert summary["n_contingencies"] == 32
    assert summary["worst_risk"] == ranked[0].risk_score
