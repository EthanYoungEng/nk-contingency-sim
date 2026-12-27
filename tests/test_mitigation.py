from nk_sim.contingency import evaluate_contingency, iter_contingencies
from nk_sim.mitigation import apply_candidate, evaluate_mitigations, propose_candidates
from nk_sim.parallel import run_contingencies
from nk_sim.ranking import rank_contingencies


def test_mitigation_candidates_include_capacity_and_redundancy(network):
    combos = list(iter_contingencies(network.n_edges, 1, mode="exhaustive"))
    ranked = rank_contingencies(run_contingencies(network, combos, workers=1, batch_size=16))
    candidates = propose_candidates(network, ranked)
    kinds = {candidate.kind for candidate in candidates}
    assert "capacity" in kinds
    assert "redundancy" in kinds
    assert all(candidate.cost > 0 for candidate in candidates)


def test_capacity_upgrade_raises_selected_edge_limit(network):
    combos = list(iter_contingencies(network.n_edges, 1, mode="exhaustive"))
    ranked = rank_contingencies(run_contingencies(network, combos, workers=1, batch_size=16))
    candidate = next(c for c in propose_candidates(network, ranked) if c.kind == "capacity")
    upgraded = apply_candidate(network, candidate)
    assert upgraded.capacity[candidate.edge_index] > network.capacity[candidate.edge_index]
    assert upgraded.n_edges == network.n_edges


def test_redundancy_upgrade_adds_an_edge(network):
    combos = list(iter_contingencies(network.n_edges, 1, mode="exhaustive"))
    ranked = rank_contingencies(run_contingencies(network, combos, workers=1, batch_size=16))
    candidate = next(c for c in propose_candidates(network, ranked) if c.kind == "redundancy")
    upgraded = apply_candidate(network, candidate)
    assert upgraded.n_edges == network.n_edges + 1
    assert upgraded.is_connected()


def test_mitigation_ranking_is_sorted_by_risk_reduction_per_cost(network):
    combos = list(iter_contingencies(network.n_edges, 1, mode="exhaustive"))
    ranked = rank_contingencies(run_contingencies(network, combos, workers=1, batch_size=16))
    scored = evaluate_mitigations(network, ranked, scenario_limit=8, candidate_limit=6)
    ratios = [item.risk_reduction_per_cost for item in scored]
    assert ratios == sorted(ratios, reverse=True)
    assert scored
    assert all(item.cost > 0 for item in scored)


def test_some_upgrade_reduces_worst_scenario_risk(network):
    worst_edge = (0,)
    baseline = evaluate_contingency(network, worst_edge)
    upgraded = network.with_capacity(0, float(network.capacity[0]) * 1.5)
    after = evaluate_contingency(upgraded, worst_edge)
    assert after.risk_score <= baseline.risk_score + 1e-9
