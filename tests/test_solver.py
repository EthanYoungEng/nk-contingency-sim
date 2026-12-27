import numpy as np
import pytest

from nk_sim.solver import solve_linear_flow


def test_intact_solution_conserves_nodal_injections(network):
    solution = solve_linear_flow(network)
    assert solution.n_islands == 1
    assert solution.conservation_residual < 1e-8
    assert solution.unserved_demand == pytest.approx(0.0)


def test_intact_benchmark_has_no_thermal_overload(network):
    solution = solve_linear_flow(network)
    assert solution.max_loading < 1.0
    assert solution.n_overloaded == 0
    assert solution.max_loading == pytest.approx(0.645, abs=0.01)


def test_single_edge_failure_redistributes_flow(network):
    intact = solve_linear_flow(network)
    failed = solve_linear_flow(network, (0,))
    assert failed.flows[0] == pytest.approx(0.0)
    assert not np.allclose(intact.flows, failed.flows)
    assert failed.conservation_residual < 1e-8
    assert failed.n_islands == 1


def test_removing_both_edges_at_degree_two_node_creates_island(network):
    # Node 7 is incident only to edges E06 (6-7) and E07 (7-8).
    solution = solve_linear_flow(network, (6, 7))
    assert solution.n_islands == 2
    island_sets = {frozenset(island) for island in solution.islands}
    assert frozenset({7}) in island_sets
    assert solution.unserved_demand == pytest.approx(float(network.demand[7]))
    assert solution.conservation_residual < 1e-8


def test_island_solve_balances_generation_and_demand(network):
    solution = solve_linear_flow(network, (13, 14))
    assert solution.n_islands == 2
    assert solution.unserved_demand == pytest.approx(float(network.demand[14]))
    served = network.demand.sum() - solution.unserved_demand
    remaining_generation = sum(
        solution.injections[i] + (network.demand[i] if i != 14 else 0.0)
        for i in range(network.n_nodes)
    )
    assert remaining_generation == pytest.approx(served, abs=1e-6)


def test_failed_edge_index_out_of_range_raises(network):
    with pytest.raises(ValueError):
        solve_linear_flow(network, (99,))
