#include "nk_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

#if defined(NK_HAS_OPENMP)
#include <omp.h>
#endif

namespace nk {
namespace {

int find_root(std::vector<int>& parent, int node) {
    while (parent[node] != node) {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    return node;
}

void unite(std::vector<int>& parent, int a, int b) {
    const int ra = find_root(parent, a);
    const int rb = find_root(parent, b);
    if (ra != rb) {
        parent[rb] = ra;
    }
}

// Dense Gaussian elimination with partial pivoting. n is small (island size),
// so a contiguous row-major buffer beats a general sparse solver here.
bool solve_dense(std::vector<double>& matrix, std::vector<double>& rhs, int n) {
    for (int k = 0; k < n; ++k) {
        int pivot = k;
        double best = std::abs(matrix[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            const double value = std::abs(matrix[i * n + k]);
            if (value > best) {
                best = value;
                pivot = i;
            }
        }
        if (best < 1e-14) {
            return false;
        }
        if (pivot != k) {
            for (int j = k; j < n; ++j) {
                std::swap(matrix[k * n + j], matrix[pivot * n + j]);
            }
            std::swap(rhs[k], rhs[pivot]);
        }
        const double diag = matrix[k * n + k];
        for (int i = k + 1; i < n; ++i) {
            const double factor = matrix[i * n + k] / diag;
            rhs[i] -= factor * rhs[k];
            matrix[i * n + k] = 0.0;
            for (int j = k + 1; j < n; ++j) {
                matrix[i * n + j] -= factor * matrix[k * n + j];
            }
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double sum = rhs[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= matrix[i * n + j] * rhs[j];
        }
        rhs[i] = sum / matrix[i * n + i];
    }
    return true;
}

void mark_failed(Workspace& ws, const NetworkView& net, const int* failed, int n_failed) {
    if (ws.stamp == std::numeric_limits<int>::max()) {
        std::fill(ws.failed_stamp.begin(), ws.failed_stamp.end(), 0);
        ws.stamp = 1;
    }
    ++ws.stamp;
    std::fill(ws.active.begin(), ws.active.end(), 1);
    for (int i = 0; i < n_failed; ++i) {
        const int edge = failed[i];
        if (edge < 0 || edge >= net.n_edges) {
            throw std::out_of_range("edge index is out of range");
        }
        ws.active[edge] = 0;
        ws.failed_stamp[edge] = ws.stamp;
    }
}

int build_islands(const NetworkView& net, Workspace& ws) {
    std::iota(ws.parent.begin(), ws.parent.end(), 0);
    for (int e = 0; e < net.n_edges; ++e) {
        if (ws.active[e]) {
            unite(ws.parent, net.edge_u[e], net.edge_v[e]);
        }
    }
    // Compact island ids in first-seen node order; nodes stay sorted because
    // we scan 0..n_nodes-1, matching the Python reference implementation.
    std::fill(ws.island_of.begin(), ws.island_of.end(), -1);
    int n_islands = 0;
    std::fill(ws.root_to_island.begin(), ws.root_to_island.end(), -1);
    auto& root_to_island = ws.root_to_island;
    for (int node = 0; node < net.n_nodes; ++node) {
        const int root = find_root(ws.parent, node);
        if (root_to_island[root] < 0) {
            root_to_island[root] = n_islands++;
        }
        ws.island_of[node] = root_to_island[root];
    }
    return n_islands;
}

}  // namespace

void Workspace::reset(int n_nodes, int n_edges) {
    parent.assign(n_nodes, 0);
    island_of.assign(n_nodes, 0);
    island_nodes.clear();
    island_nodes.reserve(n_nodes);
    local_index.assign(n_nodes, -1);
    active.assign(n_edges, 1);
    generation.assign(n_nodes, 0.0);
    demand.assign(n_nodes, 0.0);
    injections.assign(n_nodes, 0.0);
    theta.assign(n_nodes, 0.0);
    flows.assign(n_edges, 0.0);
    matrix.assign(static_cast<std::size_t>(n_nodes) * static_cast<std::size_t>(n_nodes), 0.0);
    rhs.assign(n_nodes, 0.0);
    reduced_matrix.assign(static_cast<std::size_t>(n_nodes) * static_cast<std::size_t>(n_nodes), 0.0);
    reduced_rhs.assign(n_nodes, 0.0);
    net_out.assign(n_nodes, 0.0);
    root_to_island.assign(n_nodes, -1);
    failed_stamp.assign(n_edges, 0);
    stamp = 1;
}

bool openmp_enabled() {
#if defined(NK_HAS_OPENMP)
    return true;
#else
    return false;
#endif
}

int default_thread_count() {
    const unsigned hw = std::thread::hardware_concurrency();
    return hw == 0 ? 1 : static_cast<int>(hw);
}

FlowResult solve_linear_flow(
    const NetworkView& net,
    const int* failed_edges,
    int n_failed,
    Workspace& ws
) {
    mark_failed(ws, net, failed_edges, n_failed);
    const int n_islands = build_islands(net, ws);

    std::copy(net.generation, net.generation + net.n_nodes, ws.generation.begin());
    std::copy(net.demand, net.demand + net.n_nodes, ws.demand.begin());
    std::fill(ws.flows.begin(), ws.flows.end(), 0.0);

    FlowResult out;
    out.flows.assign(net.n_edges, 0.0);
    out.loadings.assign(net.n_edges, 0.0);
    out.injections.assign(net.n_nodes, 0.0);
    out.islands.assign(n_islands, {});

    for (int node = 0; node < net.n_nodes; ++node) {
        out.islands[ws.island_of[node]].push_back(node);
    }

    for (int island = 0; island < n_islands; ++island) {
        const auto& nodes = out.islands[island];
        double island_gen = 0.0;
        double island_dem = 0.0;
        for (int node : nodes) {
            island_gen += net.generation[node];
            island_dem += net.demand[node];
        }
        if (island_dem > island_gen + kBalanceTolerance) {
            out.unserved_demand += island_dem - island_gen;
            const double scale = island_dem > 0.0 ? island_gen / island_dem : 0.0;
            for (int node : nodes) {
                ws.demand[node] = net.demand[node] * scale;
            }
        } else if (island_gen > island_dem + kBalanceTolerance) {
            out.curtailed_generation += island_gen - island_dem;
            const double scale = island_gen > 0.0 ? island_dem / island_gen : 0.0;
            for (int node : nodes) {
                ws.generation[node] = net.generation[node] * scale;
            }
        }

        const int size = static_cast<int>(nodes.size());
        if (size == 1) {
            continue;
        }

        std::fill(ws.local_index.begin(), ws.local_index.end(), -1);
        for (int i = 0; i < size; ++i) {
            ws.local_index[nodes[i]] = i;
        }
        std::fill(ws.matrix.begin(), ws.matrix.begin() + size * size, 0.0);
        for (int i = 0; i < size; ++i) {
            ws.rhs[i] = ws.generation[nodes[i]] - ws.demand[nodes[i]];
        }

        for (int e = 0; e < net.n_edges; ++e) {
            if (!ws.active[e]) {
                continue;
            }
            const int a = ws.local_index[net.edge_u[e]];
            const int b = ws.local_index[net.edge_v[e]];
            if (a < 0 || b < 0) {
                continue;
            }
            const double susceptance = 1.0 / net.impedance[e];
            ws.matrix[a * size + a] += susceptance;
            ws.matrix[b * size + b] += susceptance;
            ws.matrix[a * size + b] -= susceptance;
            ws.matrix[b * size + a] -= susceptance;
        }

        // Lowest node is slack: drop row/col 0 and solve the reduced system.
        const int reduced = size - 1;
        for (int i = 0; i < reduced; ++i) {
            ws.reduced_rhs[i] = ws.rhs[i + 1];
            for (int j = 0; j < reduced; ++j) {
                ws.reduced_matrix[i * reduced + j] = ws.matrix[(i + 1) * size + (j + 1)];
            }
        }
        if (!solve_dense(ws.reduced_matrix, ws.reduced_rhs, reduced)) {
            out.unserved_demand += island_dem;
            continue;
        }
        ws.theta[0] = 0.0;
        for (int i = 0; i < reduced; ++i) {
            ws.theta[i + 1] = ws.reduced_rhs[i];
        }
        for (int e = 0; e < net.n_edges; ++e) {
            if (!ws.active[e]) {
                continue;
            }
            const int a = ws.local_index[net.edge_u[e]];
            const int b = ws.local_index[net.edge_v[e]];
            if (a < 0 || b < 0) {
                continue;
            }
            ws.flows[e] = (ws.theta[a] - ws.theta[b]) / net.impedance[e];
        }
    }

    for (int node = 0; node < net.n_nodes; ++node) {
        out.injections[node] = ws.generation[node] - ws.demand[node];
    }
    std::fill(ws.net_out.begin(), ws.net_out.end(), 0.0);
    for (int e = 0; e < net.n_edges; ++e) {
        out.flows[e] = ws.flows[e];
        out.loadings[e] = std::abs(ws.flows[e]) / net.capacity[e];
        if (out.loadings[e] > out.max_loading) {
            out.max_loading = out.loadings[e];
        }
        if (out.loadings[e] > 1.0 + kOverloadTolerance) {
            ++out.n_overloaded;
        }
        if (ws.active[e]) {
            ws.net_out[net.edge_u[e]] += ws.flows[e];
            ws.net_out[net.edge_v[e]] -= ws.flows[e];
        }
    }
    for (int node = 0; node < net.n_nodes; ++node) {
        out.conservation_residual = std::max(
            out.conservation_residual,
            std::abs(ws.net_out[node] - out.injections[node])
        );
    }
    return out;
}

CascadeResult simulate_cascade(
    const NetworkView& net,
    const int* initial_failures,
    int n_initial,
    int max_steps,
    Workspace& ws
) {
    std::vector<int> initial(initial_failures, initial_failures + n_initial);
    std::sort(initial.begin(), initial.end());
    initial.erase(std::unique(initial.begin(), initial.end()), initial.end());

    std::vector<char> tripped(net.n_edges, 0);
    std::vector<int> failed = initial;
    for (int edge : initial) {
        tripped[edge] = 1;
    }

    CascadeResult out;
    out.initial_failures = initial;
    out.solution = solve_linear_flow(net, failed.data(), static_cast<int>(failed.size()), ws);

    for (int step = 0; step < max_steps; ++step) {
        std::vector<int> newly;
        for (int e = 0; e < net.n_edges; ++e) {
            if (!tripped[e] && out.solution.loadings[e] > 1.0 + kOverloadTolerance) {
                newly.push_back(e);
            }
        }
        if (newly.empty()) {
            break;
        }
        for (int edge : newly) {
            tripped[edge] = 1;
            failed.push_back(edge);
            out.cascade_trips.push_back(edge);
        }
        std::sort(failed.begin(), failed.end());
        out.solution = solve_linear_flow(net, failed.data(), static_cast<int>(failed.size()), ws);
        ++out.cascade_depth;
    }
    std::sort(out.cascade_trips.begin(), out.cascade_trips.end());
    return out;
}

namespace {

template <typename Fn>
void parallel_for(int n, int n_threads, Fn&& fn) {
    if (n_threads <= 1 || n <= 1) {
        for (int i = 0; i < n; ++i) {
            fn(i, 0);
        }
        return;
    }
#if defined(NK_HAS_OPENMP)
    omp_set_num_threads(n_threads);
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            fn(i, tid);
        }
    }
#else
    const int threads = std::min(n_threads, n);
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (int tid = 0; tid < threads; ++tid) {
        pool.emplace_back([&, tid]() {
            for (int i = tid; i < n; i += threads) {
                fn(i, tid);
            }
        });
    }
    for (auto& worker : pool) {
        worker.join();
    }
#endif
}

}  // namespace

std::vector<ContingencyResult> evaluate_contingencies(
    const NetworkView& net,
    const int* contingency_edges,
    int n_contingencies,
    int k,
    int n_threads,
    int max_steps
) {
    std::vector<ContingencyResult> results(n_contingencies);
    const int threads = std::max(1, n_threads);
    std::vector<Workspace> workspaces(threads);
    for (auto& ws : workspaces) {
        ws.reset(net.n_nodes, net.n_edges);
    }

    parallel_for(n_contingencies, threads, [&](int index, int tid) {
        const int* failed = contingency_edges + index * k;
        const CascadeResult cascade = simulate_cascade(net, failed, k, max_steps, workspaces[tid]);
        ContingencyResult& row = results[index];
        row.failed_edges.assign(failed, failed + k);
        std::sort(row.failed_edges.begin(), row.failed_edges.end());
        row.cascade_trips = cascade.cascade_trips;
        row.cascade_depth = cascade.cascade_depth;
        row.n_islands = static_cast<int>(cascade.solution.islands.size());
        row.unserved_demand = cascade.solution.unserved_demand;
        row.max_loading = cascade.solution.max_loading;
        row.n_overloaded = cascade.solution.n_overloaded;
    });
    return results;
}

}  // namespace nk
