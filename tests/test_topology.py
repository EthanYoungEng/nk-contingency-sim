import numpy as np
import pytest

from nk_sim.topology import benchmark_network, generate_synthetic_network


def test_benchmark_has_twenty_nodes_and_thirty_two_edges(network):
    assert network.n_nodes == 20
    assert network.n_edges == 32
    assert network.name == "ieee-style-20"


def test_benchmark_is_connected(network):
    assert network.is_connected()


def test_benchmark_generation_matches_demand(network):
    assert network.generation.sum() == pytest.approx(network.demand.sum())
    assert network.generation.sum() == pytest.approx(360.0)


def test_benchmark_capacities_and_impedances_are_positive(network):
    assert np.all(network.capacity > 0)
    assert np.all(network.impedance > 0)


def test_benchmark_edges_are_unique_and_in_range(network):
    keys = [tuple(sorted(edge)) for edge in network.edges]
    assert len(keys) == len(set(keys))
    for u, v in network.edges:
        assert 0 <= u < 20 and 0 <= v < 20
        assert u != v


def test_benchmark_contains_degree_two_nodes(network):
    degree = np.zeros(network.n_nodes, dtype=int)
    for u, v in network.edges:
        degree[u] += 1
        degree[v] += 1
    assert degree[7] == 2
    assert degree[14] == 2


def test_synthetic_generator_is_deterministic_and_connected():
    first = generate_synthetic_network(n_nodes=12, n_edges=18, seed=11)
    second = generate_synthetic_network(n_nodes=12, n_edges=18, seed=11)
    assert first.edges == second.edges
    assert np.allclose(first.capacity, second.capacity)
    assert first.is_connected()
    assert first.n_nodes == 12
    assert first.n_edges == 18
    assert first.generation.sum() == pytest.approx(first.demand.sum())


def test_synthetic_generator_rejects_disconnected_edge_counts():
    with pytest.raises(ValueError):
        generate_synthetic_network(n_nodes=10, n_edges=5, seed=1)


def test_network_validation_rejects_duplicate_edges():
    net = benchmark_network()
    with pytest.raises(ValueError):
        type(net)(
            name="bad",
            n_nodes=net.n_nodes,
            edges=net.edges + (net.edges[0],),
            impedance=np.append(net.impedance, 0.2),
            capacity=np.append(net.capacity, 10.0),
            generation=net.generation,
            demand=net.demand,
        )


def test_benchmark_network_helper_matches_fixture(network):
    other = benchmark_network()
    assert other.edges == network.edges
    assert np.allclose(other.capacity, network.capacity)
