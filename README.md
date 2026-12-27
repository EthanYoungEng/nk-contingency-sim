# nk-contingency-sim

Synthetic **N-k contingency simulator** for an IEEE-style 20-node / 32-edge benchmark network. The engine redistributes linear flow after edge failures, tracks thermal stress, follows sequential cascading overloads, and scores islanding. Two interchangeable backends evaluate the same model: a pure-Python/NumPy reference solver and a C++20 kernel exposed through pybind11.

All topology, capacities, impedances, generation, and demand in this repository are invented benchmark values.

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        BENCH[Built-in 20-node / 32-edge benchmark]
        SYN[Seeded synthetic generator]
    end

    subgraph Engine["src/nk_sim + cpp/"]
        TOPO[Topology and islands]
        PY[Python / NumPy reference solver]
        CPP[C++20 kernel: flow, cascade, OpenMP sweep]
        ENUM[Exhaustive k=1..3 / seeded sampling k<=15]
        RANK[Risk ranking]
        MIT[Mitigation optimizer]
    end

    subgraph Interfaces
        CLI["CLI: nk-sim run --backend python|cpp"]
        API["FastAPI: /simulate /networks/benchmark /health"]
    end

    BENCH --> TOPO
    SYN --> TOPO
    TOPO --> ENUM
    ENUM --> PY
    ENUM --> CPP
    PY --> RANK --> MIT
    CPP --> RANK
    RANK --> CLI
    MIT --> CLI
    RANK --> API
    MIT --> API
```

## Engineering Workflow: Two-Stage Screening & Validation

This repository implements **Stage 1**: a fast linearized screen that ranks thousands of N-k outages. Stage 2 is the intended follow-on check, where a full nonlinear AC solver inspects only the shortlisted cases.

```mermaid
flowchart TD
    NET[Synthetic IEEE-style network<br/>nodes, edges, generation, demand]
    S1["Stage 1 — Fast surrogate / linearized screening<br/>cpp/nk_core.cpp: C++20 + OpenMP<br/>Island-aware Bθ = P flow, sequential cascade,<br/>exhaustive N-k sweep"]
    RANK[Rank worst-case outages,<br/>islanding, and unserved demand]
    SHORT[Shortlist top-ranked scenarios]
    S2["Stage 2 — High-fidelity validation<br/>Full nonlinear 3-phase AC solver<br/>OpenDSS / PSS®E / Synergi Electric"]
    DETAIL[Voltage drop, reactive power Q, line losses,<br/>phase imbalance, regulators, LTCs,<br/>capacitors, and protection]

    NET --> S1 --> RANK --> SHORT --> S2 --> DETAIL
```

**Stage 1 — Fast surrogate / linearized screening (this C++20 + OpenMP kernel).** `cpp/nk_core.cpp` removes the failed edges, finds islands with union-find, balances each island by proportional generation curtailment or demand shedding, and solves a DC-style `B θ = P` system with dense Gaussian elimination. Edge flow is `(θ_u − θ_v) / x_uv`. Thermal stress is `|flow| / capacity`. Overloaded edges trip in successive cascade stages, up to 32 steps. The same kernel then sweeps exhaustive N-k combinations on OpenMP threads, or `std::thread` when OpenMP is unavailable. On this VM the 4-thread C++ path evaluated the exhaustive `k=3` set at **94,521 contingencies/s**, ranking worst-case outages, islanding, and unserved demand across 4,960 combinations.

**Stage 2 — High-fidelity validation (full nonlinear 3-phase AC solver).** After Stage 1 ranks the combinatorial set, a production AC solver such as OpenDSS, PSS®E, or Synergi Electric can re-solve only the shortlisted scenarios. That second pass is the right place for voltage drop, reactive power (Q), line losses, phase imbalance, and discrete controls: regulators, load-tap changers, capacitors, and protection. This repository ships the Stage 1 engine and the ranked shortlist; it does not embed a nonlinear AC solver.

| Dimension | Stage 1: `cpp/nk_core.cpp` | Stage 2: full nonlinear AC solvers |
| --- | --- | --- |
| Physics model | Linearized DC-style real-power flow; island balance by curtailment or load shed | Nonlinear 3-phase AC power flow with voltage and reactive power |
| Solver method | Dense Gaussian elimination on each island Laplacian; sequential overload cascade | Iterative AC power flow, typically Newton-Raphson or current injection |
| Modeling scope | Edge capacity, impedance, nodal generation/demand, islanding, cascade trips | Voltage drop, Q, losses, phase imbalance, regulators, LTCs, capacitors, protection |
| Role / throughput | Exhaustive combinatorial screening; 94,521 scenarios/s on 4 threads for `k=3` | Targeted validation of the top-ranked shortlist |

### Development & Verification Workflow

- Implement the Python/NumPy solver first (`src/nk_sim/solver.py`, `cascade.py`) so the island, flow, and cascade rules stay readable and reviewable.
- Port the same rules to the C++20/OpenMP kernel and lock numerical agreement with `tests/test_parity.py`: island sets, overload counts, cascade trips, and flows within `1e-8` on unit cases plus exhaustive `k=2` and `k=3` sweeps.
- Measure both backends with `nk-sim run --backend python|cpp` and `python benchmarks/bench_parallel.py`, and record the wall time, throughput, and speedup in this README.
- Ship through GitHub Actions CI, which compiles the extension and runs `ruff` plus `pytest` on Python 3.11 and 3.12.

## What the simulator computes

1. **Topology.** Each undirected edge has a capacity and an impedance/weight. Each node has generation and demand. The built-in benchmark is connected, power-balanced at 360 units, and includes two degree-2 nodes so selected N-2 cuts create islands.
2. **Island-aware linear flow.** Failed edges are removed. Each remaining island is balanced by proportional generation curtailment or demand shedding, then solved with a DC-style `B θ = P` system. Edge flow is `(θ_u − θ_v) / x_uv`. Thermal stress is `|flow| / capacity`.
3. **Sequential cascades.** After the initial k failures, every overloaded edge trips, the solver reruns, and the process repeats until the network is stable or the step budget is reached.
4. **N-k evaluation.** Exhaustive mode covers every combination for `k = 1..3` (32, 496, and 4,960 contingencies on the benchmark). Seeded sampling covers `k = 4..15`.
5. **Risk and mitigation.** Contingencies are ranked by a composite of unserved demand, cascade trips, extra islands, and overload. Candidate upgrades increase a stressed edge capacity or add a redundant edge, then are ordered by risk reduction per unit cost.

## Backends

| Backend | Implementation | `--workers` means |
| --- | --- | --- |
| `python` | NumPy reference solver + `ProcessPoolExecutor` | process-pool workers |
| `cpp` | C++20 kernel, pybind11, OpenMP or `std::thread` fallback | kernel threads |
| `auto` (default) | `cpp` when the extension is compiled, otherwise `python` | depends on the resolved backend |

The C++ sources live in `cpp/` and stay intentionally small: contiguous arrays, a reusable per-thread workspace, dense Gaussian elimination for each island, and a batched contingency sweep.

## Quickstart

A C++20 compiler is required to build the accelerated kernel (`g++` on Linux, Clang on macOS, MSVC on Windows). Linux also needs Python development headers.

```bash
git clone https://github.com/EthanYoungEng/nk-contingency-sim.git
cd nk-contingency-sim
python -m pip install -e ".[dev]"

# Side-by-side N-2 runs on the built-in benchmark
nk-sim run --k 2 --backend python --workers 4 --batch-size 256 --output report-python.json
nk-sim run --k 2 --backend cpp --workers 4 --batch-size 256 --output report-cpp.json

# Head-to-head exhaustive k=3 benchmark
python benchmarks/bench_parallel.py

# REST API
uvicorn nk_sim.api:app --host 0.0.0.0 --port 8000
```

Python 3.11+ is required. Runtime dependencies are NumPy, FastAPI, Pydantic v2, and Uvicorn. The editable install compiles `nk_sim._nk_core` with pybind11.

### CLI

```bash
nk-sim run --k 2 --backend python --workers 4 --batch-size 256 --output report-python.json
nk-sim run --k 2 --backend cpp --workers 4 --batch-size 256 --output report-cpp.json
nk-sim run --k 5 --backend cpp --mode sample --seed 42 --sample-size 512 --output sample-k5.json
nk-sim benchmark-network
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--k` | `2` | Simultaneous initial edge failures (`1..15`) |
| `--backend` | `auto` | `python`, `cpp`, or `auto` |
| `--workers` | `1` | Python processes or C++ threads |
| `--batch-size` | `256` | Contingencies per Python worker batch |
| `--mode` | `auto` | `exhaustive` for `k<=3`, otherwise seeded `sample` |
| `--seed` | `42` | Sampling seed |
| `--sample-size` | `512` | Combinations drawn in sample mode |
| `--output` | `report.json` | Ranked JSON report |

### REST API

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/networks/benchmark
curl -s -X POST http://127.0.0.1:8000/simulate \
  -H "Content-Type: application/json" \
  -d '{"k": 2, "backend": "python", "workers": 2, "batch_size": 256, "include_mitigations": true}'
curl -s -X POST http://127.0.0.1:8000/simulate \
  -H "Content-Type: application/json" \
  -d '{"k": 2, "backend": "cpp", "workers": 4, "include_mitigations": false}'
```

`POST /simulate` accepts `k`, `backend`, `workers`, `batch_size`, `mode`, `seed`, `sample_size`, `max_ranked`, and `include_mitigations`. Validation errors return HTTP 422; unsupported exhaustive sizes or a missing C++ extension return HTTP 400.

## Head-to-head benchmark

Measured on this repository's development VM (4 vCPU, Python 3.12, OpenMP enabled) with:

```bash
python benchmarks/bench_parallel.py
```

The run evaluates **exhaustive k=3** on the built-in 20-node / 32-edge network: **4,960 contingencies**, batch size 256, mitigations disabled. Python rows use process-pool workers. C++ rows use kernel threads.

| Backend | Workers / threads | Contingencies | Wall time (s) | Throughput (contingencies/s) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python/NumPy | 1 | 4,960 | 3.155 | 1,571.9 | 1.00 |
| Python/NumPy | 2 | 4,960 | 1.846 | 2,687.6 | 1.71 |
| Python/NumPy | 4 | 4,960 | 1.144 | 4,335.3 | 2.76 |
| C++20 | 1 | 4,960 | 0.102 | 48,550.4 | 1.00 |
| C++20 | 2 | 4,960 | 0.072 | 69,077.1 | 1.42 |
| C++20 | 4 | 4,960 | 0.052 | 94,521.2 | 1.95 |

Speedup is wall time relative to the 1-worker or 1-thread run of the same backend. Re-running the benchmark on other hardware will change the absolute times; the table above is the measured result from this VM.

## Tests and quality checks

```bash
ruff check src tests benchmarks setup.py
pytest
```

The suite covers topology invariants, solver conservation, islanding, cascade behavior, serial vs. parallel determinism, mitigation ranking, the CLI, FastAPI endpoints, and Python vs. C++ parity on unit cases plus exhaustive `k=2` and `k=3` sweeps.

## Docker

```bash
docker build -t nk-contingency-sim .
docker run --rm -p 8000:8000 nk-contingency-sim
```

## Project layout

```
src/nk_sim/          Python engine, CLI, FastAPI app, and backend dispatch
cpp/                 C++20 solver kernel and pybind11 bindings
tests/               Pytest suite, including backend parity checks
benchmarks/          Python vs C++ exhaustive k=3 benchmark
.github/workflows/   CI: compile extension, ruff, pytest
```

## License

MIT. See [LICENSE](LICENSE).
