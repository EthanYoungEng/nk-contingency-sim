"""Synthetic N-k contingency simulation for IEEE-style benchmark networks."""

from nk_sim.engine import SimulationConfig, run_simulation
from nk_sim.topology import Network, benchmark_network, generate_synthetic_network

__all__ = [
    "Network",
    "SimulationConfig",
    "benchmark_network",
    "generate_synthetic_network",
    "run_simulation",
]

__version__ = "1.0.0"
