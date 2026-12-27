from nk_sim.cascade import simulate_cascade
from nk_sim.solver import solve_linear_flow


def test_intact_cascade_trips_nothing(network):
    result = simulate_cascade(network, ())
    assert result.cascade_trips == ()
    assert result.cascade_depth == 0
    assert result.solution.n_overloaded == 0


def test_overloaded_contingency_triggers_sequential_cascade(network):
    intact = solve_linear_flow(network, (0,))
    assert intact.n_overloaded >= 1
    result = simulate_cascade(network, (0,))
    assert result.cascade_depth >= 1
    assert len(result.cascade_trips) >= 1
    assert 0 not in result.cascade_trips
    assert result.solution.n_overloaded == 0 or result.cascade_depth == 32


def test_cascade_terminates_within_step_budget(network):
    result = simulate_cascade(network, (0, 18), max_steps=32)
    assert result.cascade_depth <= 32
    remaining = set(range(network.n_edges)) - set(result.all_failed_edges)
    assert remaining or result.solution.n_islands >= 1


def test_cascade_only_adds_failures(network):
    result = simulate_cascade(network, (5, 6))
    assert set(result.initial_failures).issubset(set(result.all_failed_edges))
    for stage in result.stages:
        assert stage
        assert set(stage).isdisjoint(set(result.initial_failures))
