#include "nk_core.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

nk::NetworkView view_from_arrays(
    int n_nodes,
    const py::array_t<int, py::array::c_style | py::array::forcecast>& edge_u,
    const py::array_t<int, py::array::c_style | py::array::forcecast>& edge_v,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& impedance,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& capacity,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& generation,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& demand
) {
    if (edge_u.ndim() != 1 || edge_v.ndim() != 1 || impedance.ndim() != 1 || capacity.ndim() != 1) {
        throw std::invalid_argument("edge arrays must be one-dimensional");
    }
    if (generation.ndim() != 1 || demand.ndim() != 1) {
        throw std::invalid_argument("generation and demand must be one-dimensional");
    }
    const int n_edges = static_cast<int>(edge_u.shape(0));
    if (edge_v.shape(0) != n_edges || impedance.shape(0) != n_edges || capacity.shape(0) != n_edges) {
        throw std::invalid_argument("edge array lengths must match");
    }
    if (generation.shape(0) != n_nodes || demand.shape(0) != n_nodes) {
        throw std::invalid_argument("nodal arrays must match n_nodes");
    }
    return nk::NetworkView{
        n_nodes,
        n_edges,
        edge_u.data(),
        edge_v.data(),
        impedance.data(),
        capacity.data(),
        generation.data(),
        demand.data(),
    };
}

py::dict flow_to_dict(const nk::FlowResult& result) {
    py::dict out;
    out["flows"] = result.flows;
    out["loadings"] = result.loadings;
    out["injections"] = result.injections;
    out["islands"] = result.islands;
    out["unserved_demand"] = result.unserved_demand;
    out["curtailed_generation"] = result.curtailed_generation;
    out["max_loading"] = result.max_loading;
    out["n_overloaded"] = result.n_overloaded;
    out["conservation_residual"] = result.conservation_residual;
    out["n_islands"] = static_cast<int>(result.islands.size());
    return out;
}

}  // namespace

PYBIND11_MODULE(_nk_core, m) {
    m.doc() = "C++20 island-aware linear flow kernel for nk-contingency-sim";

    m.def("openmp_enabled", &nk::openmp_enabled);
    m.def("default_thread_count", &nk::default_thread_count);

    m.def(
        "solve_flow",
        [](int n_nodes,
           py::array_t<int, py::array::c_style | py::array::forcecast> edge_u,
           py::array_t<int, py::array::c_style | py::array::forcecast> edge_v,
           py::array_t<double, py::array::c_style | py::array::forcecast> impedance,
           py::array_t<double, py::array::c_style | py::array::forcecast> capacity,
           py::array_t<double, py::array::c_style | py::array::forcecast> generation,
           py::array_t<double, py::array::c_style | py::array::forcecast> demand,
           py::array_t<int, py::array::c_style | py::array::forcecast> failed_edges) {
            const nk::NetworkView net = view_from_arrays(
                n_nodes, edge_u, edge_v, impedance, capacity, generation, demand
            );
            nk::Workspace ws;
            ws.reset(net.n_nodes, net.n_edges);
            nk::FlowResult result;
            {
                py::gil_scoped_release release;
                result = nk::solve_linear_flow(
                    net, failed_edges.data(), static_cast<int>(failed_edges.shape(0)), ws
                );
            }
            return flow_to_dict(result);
        }
    );

    m.def(
        "simulate_cascade",
        [](int n_nodes,
           py::array_t<int, py::array::c_style | py::array::forcecast> edge_u,
           py::array_t<int, py::array::c_style | py::array::forcecast> edge_v,
           py::array_t<double, py::array::c_style | py::array::forcecast> impedance,
           py::array_t<double, py::array::c_style | py::array::forcecast> capacity,
           py::array_t<double, py::array::c_style | py::array::forcecast> generation,
           py::array_t<double, py::array::c_style | py::array::forcecast> demand,
           py::array_t<int, py::array::c_style | py::array::forcecast> initial_failures,
           int max_steps) {
            const nk::NetworkView net = view_from_arrays(
                n_nodes, edge_u, edge_v, impedance, capacity, generation, demand
            );
            nk::Workspace ws;
            ws.reset(net.n_nodes, net.n_edges);
            nk::CascadeResult result;
            {
                py::gil_scoped_release release;
                result = nk::simulate_cascade(
                    net,
                    initial_failures.data(),
                    static_cast<int>(initial_failures.shape(0)),
                    max_steps,
                    ws
                );
            }
            py::dict out;
            out["initial_failures"] = result.initial_failures;
            out["cascade_trips"] = result.cascade_trips;
            out["cascade_depth"] = result.cascade_depth;
            out["solution"] = flow_to_dict(result.solution);
            return out;
        },
        py::arg("n_nodes"),
        py::arg("edge_u"),
        py::arg("edge_v"),
        py::arg("impedance"),
        py::arg("capacity"),
        py::arg("generation"),
        py::arg("demand"),
        py::arg("initial_failures"),
        py::arg("max_steps") = nk::kDefaultMaxCascadeSteps
    );

    m.def(
        "evaluate_contingencies",
        [](int n_nodes,
           py::array_t<int, py::array::c_style | py::array::forcecast> edge_u,
           py::array_t<int, py::array::c_style | py::array::forcecast> edge_v,
           py::array_t<double, py::array::c_style | py::array::forcecast> impedance,
           py::array_t<double, py::array::c_style | py::array::forcecast> capacity,
           py::array_t<double, py::array::c_style | py::array::forcecast> generation,
           py::array_t<double, py::array::c_style | py::array::forcecast> demand,
           py::array_t<int, py::array::c_style | py::array::forcecast> contingencies,
           int n_threads,
           int max_steps) {
            const nk::NetworkView net = view_from_arrays(
                n_nodes, edge_u, edge_v, impedance, capacity, generation, demand
            );
            if (contingencies.ndim() != 2) {
                throw std::invalid_argument("contingencies must be a 2-D array of shape (n, k)");
            }
            const int n_cases = static_cast<int>(contingencies.shape(0));
            const int k = static_cast<int>(contingencies.shape(1));
            std::vector<nk::ContingencyResult> rows;
            {
                py::gil_scoped_release release;
                rows = nk::evaluate_contingencies(
                    net, contingencies.data(), n_cases, k, n_threads, max_steps
                );
            }
            py::list out;
            for (const auto& row : rows) {
                py::dict item;
                item["failed_edges"] = row.failed_edges;
                item["cascade_trips"] = row.cascade_trips;
                item["cascade_depth"] = row.cascade_depth;
                item["n_islands"] = row.n_islands;
                item["unserved_demand"] = row.unserved_demand;
                item["max_loading"] = row.max_loading;
                item["n_overloaded"] = row.n_overloaded;
                out.append(item);
            }
            return out;
        },
        py::arg("n_nodes"),
        py::arg("edge_u"),
        py::arg("edge_v"),
        py::arg("impedance"),
        py::arg("capacity"),
        py::arg("generation"),
        py::arg("demand"),
        py::arg("contingencies"),
        py::arg("n_threads") = 1,
        py::arg("max_steps") = nk::kDefaultMaxCascadeSteps
    );
}
