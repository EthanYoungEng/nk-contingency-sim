import numpy as np
import pytest

from nk_sim.backend import cpp_available
from nk_sim.cascade import simulate_cascade as simulate_cascade_python
from nk_sim.contingency import iter_contingencies
from nk_sim.cpp_backend import simulate_cascade as simulate_cascade_cpp
from nk_sim.cpp_backend import solve_linear_flow as solve_cpp
from nk_sim.parallel import run_contingencies
from nk_sim.solver import solve_linear_flow as solve_python

pytestmark = pytest.mark.skipif(not cpp_available(), reason="C++ backend is not compiled")

FLOW_ATOL = 1e-8
SCALAR_ATOL = 1e-8


def _assert_flow_parity(network, failed):
    py_sol = solve_python(network, failed)
    cpp_sol = solve_cpp(network, failed)
    assert cpp_sol.n_islands == py_sol.n_islands
    assert {frozenset(island) for island in cpp_sol.islands} == {
        frozenset(island) for island in py_sol.islands
    }
    assert cpp_sol.n_overloaded == py_sol.n_overloaded
    assert cpp_sol.unserved_demand == pytest.approx(py_sol.unserved_demand, abs=SCALAR_ATOL)
    assert cpp_sol.max_loading == pytest.approx(py_sol.max_loading, abs=SCALAR_ATOL)
    assert np.allclose(cpp_sol.flows, py_sol.flows, atol=FLOW_ATOL, rtol=0.0)
    assert cpp_sol.conservation_residual < 1e-7


def test_intact_flow_matches_python(network):
    _assert_flow_parity(network, ())


def test_single_edge_failure_flow_matches_python(network):
    _assert_flow_parity(network, (0,))
    _assert_flow_parity(network, (18,))


def test_islanding_cut_matches_python(network):
    _assert_flow_parity(network, (6, 7))
    _assert_flow_parity(network, (13, 14))


def test_cascade_matches_python(network):
    for failed in [(0,), (5, 6), (9, 18), (0, 10, 18)]:
        py_cascade = simulate_cascade_python(network, failed)
        cpp_cascade = simulate_cascade_cpp(network, failed)
        assert cpp_cascade.cascade_trips == py_cascade.cascade_trips
        assert cpp_cascade.cascade_depth == py_cascade.cascade_depth
        assert cpp_cascade.solution.n_islands == py_cascade.solution.n_islands
        assert cpp_cascade.solution.n_overloaded == py_cascade.solution.n_overloaded
        assert cpp_cascade.solution.unserved_demand == pytest.approx(
            py_cascade.solution.unserved_demand, abs=SCALAR_ATOL
        )
        assert np.allclose(
            cpp_cascade.solution.flows, py_cascade.solution.flows, atol=FLOW_ATOL, rtol=0.0
        )


def _assert_sweep_parity(network, k: int):
    combos = list(iter_contingencies(network.n_edges, k, mode="exhaustive"))
    python_rows = run_contingencies(network, combos, workers=1, batch_size=256, backend="python")
    cpp_rows = run_contingencies(network, combos, workers=2, batch_size=256, backend="cpp")
    assert len(python_rows) == len(cpp_rows) == len(combos)
    for py_row, cpp_row in zip(python_rows, cpp_rows, strict=True):
        assert cpp_row.failed_edges == py_row.failed_edges
        assert cpp_row.cascade_trips == py_row.cascade_trips
        assert cpp_row.cascade_depth == py_row.cascade_depth
        assert cpp_row.n_islands == py_row.n_islands
        assert cpp_row.n_overloaded == py_row.n_overloaded
        assert cpp_row.unserved_demand == pytest.approx(py_row.unserved_demand, abs=SCALAR_ATOL)
        assert cpp_row.max_loading == pytest.approx(py_row.max_loading, abs=SCALAR_ATOL)
        assert cpp_row.risk_score == pytest.approx(py_row.risk_score, abs=1e-7)


def test_exhaustive_k2_sweep_matches_python(network):
    _assert_sweep_parity(network, 2)


def test_exhaustive_k3_sweep_matches_python(network):
    _assert_sweep_parity(network, 3)


def test_cpp_thread_counts_are_deterministic(network):
    combos = list(iter_contingencies(network.n_edges, 2, mode="exhaustive"))
    one = run_contingencies(network, combos, workers=1, batch_size=64, backend="cpp")
    four = run_contingencies(network, combos, workers=4, batch_size=64, backend="cpp")
    assert [row.to_dict() for row in one] == [row.to_dict() for row in four]
