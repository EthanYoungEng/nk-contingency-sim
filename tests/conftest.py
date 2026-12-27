import pytest

from nk_sim.topology import Network, benchmark_network


@pytest.fixture
def network() -> Network:
    return benchmark_network()
