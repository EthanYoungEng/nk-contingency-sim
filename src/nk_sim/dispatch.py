"""Route solver calls to the Python reference backend or the C++20 kernel."""

from __future__ import annotations

from nk_sim.backend import resolve_backend
from nk_sim.cascade import simulate_cascade as simulate_cascade_python
from nk_sim.contingency import evaluate_contingency as evaluate_contingency_python
from nk_sim.solver import solve_linear_flow as solve_linear_flow_python
from nk_sim.topology import Network
from nk_sim.types import CascadeResult, ContingencyResult, FlowSolution


def solve_linear_flow(
    network: Network,
    failed_edges: tuple[int, ...] | list[int] | None = None,
    backend: str = "python",
) -> FlowSolution:
    if resolve_backend(backend) == "cpp":
        from nk_sim.cpp_backend import solve_linear_flow as solve_cpp

        return solve_cpp(network, failed_edges)
    return solve_linear_flow_python(network, failed_edges)


def simulate_cascade(
    network: Network,
    initial_failures: tuple[int, ...] | list[int],
    backend: str = "python",
) -> CascadeResult:
    if resolve_backend(backend) == "cpp":
        from nk_sim.cpp_backend import simulate_cascade as cascade_cpp

        return cascade_cpp(network, initial_failures)
    return simulate_cascade_python(network, initial_failures)


def evaluate_contingency(
    network: Network,
    failed_edges: tuple[int, ...],
    backend: str = "python",
) -> ContingencyResult:
    if resolve_backend(backend) == "cpp":
        from nk_sim.cpp_backend import evaluate_contingency as evaluate_cpp

        return evaluate_cpp(network, failed_edges)
    return evaluate_contingency_python(network, failed_edges)
