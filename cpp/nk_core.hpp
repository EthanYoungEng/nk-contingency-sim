#pragma once

// C++20 kernel for island-aware linear flow, sequential cascades, and batched N-k sweeps.
// Arrays are contiguous and caller-owned; the hot loop reuses a per-thread workspace.

#include <cstdint>
#include <vector>

namespace nk {

inline constexpr double kOverloadTolerance = 1e-9;
inline constexpr double kBalanceTolerance = 1e-12;
inline constexpr int kDefaultMaxCascadeSteps = 32;

struct NetworkView {
    int n_nodes = 0;
    int n_edges = 0;
    const int* edge_u = nullptr;
    const int* edge_v = nullptr;
    const double* impedance = nullptr;
    const double* capacity = nullptr;
    const double* generation = nullptr;
    const double* demand = nullptr;
};

struct FlowResult {
    std::vector<double> flows;
    std::vector<double> loadings;
    std::vector<double> injections;
    std::vector<std::vector<int>> islands;
    double unserved_demand = 0.0;
    double curtailed_generation = 0.0;
    double max_loading = 0.0;
    int n_overloaded = 0;
    double conservation_residual = 0.0;
};

struct CascadeResult {
    std::vector<int> initial_failures;
    std::vector<int> cascade_trips;
    int cascade_depth = 0;
    FlowResult solution;
};

struct ContingencyResult {
    std::vector<int> failed_edges;
    std::vector<int> cascade_trips;
    int cascade_depth = 0;
    int n_islands = 0;
    double unserved_demand = 0.0;
    double max_loading = 0.0;
    int n_overloaded = 0;
};

struct Workspace {
    std::vector<int> parent;
    std::vector<int> island_of;
    std::vector<int> island_nodes;
    std::vector<int> local_index;
    std::vector<char> active;
    std::vector<double> generation;
    std::vector<double> demand;
    std::vector<double> injections;
    std::vector<double> theta;
    std::vector<double> flows;
    std::vector<double> matrix;
    std::vector<double> rhs;
    std::vector<double> reduced_matrix;
    std::vector<double> reduced_rhs;
    std::vector<double> net_out;
    std::vector<int> root_to_island;
    std::vector<int> failed_stamp;
    int stamp = 1;

    void reset(int n_nodes, int n_edges);
};

bool openmp_enabled();
int default_thread_count();

FlowResult solve_linear_flow(
    const NetworkView& network,
    const int* failed_edges,
    int n_failed,
    Workspace& workspace
);

CascadeResult simulate_cascade(
    const NetworkView& network,
    const int* initial_failures,
    int n_initial,
    int max_steps,
    Workspace& workspace
);

std::vector<ContingencyResult> evaluate_contingencies(
    const NetworkView& network,
    const int* contingency_edges,
    int n_contingencies,
    int k,
    int n_threads,
    int max_steps
);

}  // namespace nk
