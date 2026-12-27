# nk-contingency-sim

Synthetic **N-k contingency simulator** for an IEEE-style 20-node / 32-edge benchmark network. The engine redistributes linear flow after edge failures, tracks thermal stress, follows sequential cascading overloads, and scores islanding. A batched process-pool runner evaluates thousands of contingencies, ranks the worst cases, and scores candidate capacity and redundancy upgrades by risk reduction per unit cost.

All topology, capacities, impedances, generation, and demand in this repository are invented benchmark values.

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        BENCH[Built-in 20-node / 32-edge benchmark]
        SYN[Seeded synthetic generator]
    end

    subgraph Engine["src/nk_sim"]
        TOPO[Topology and islands]
        SOLVER[Island-aware linear flow solver]
        CASC[Sequential cascade model]
        ENUM[Exhaustive k=1..3 / seeded sampling k<=15]
        POOL[Batched ProcessPoolExecutor]
        RANK[Risk ranking]
        MIT[Mitigation optimizer]
    end

    subgraph Interfaces
        CLI["CLI: nk-sim run"]
        API["FastAPI: /simulate /networks/benchmark /health"]
    end

    BENCH --> TOPO
    SYN --> TOPO
    TOPO --> SOLVER --> CASC --> ENUM --> POOL --> RANK --> MIT
    RANK --> CLI
    MIT --> CLI
    RANK --> API
    MIT --> API
```

## What the simulator computes

1. **Topology.** Each undirected edge has a capacity and an impedance/weight. Each node has generation and demand. The built-in benchmark is connected, power-balanced at 360 units, and includes two degree-2 nodes so selected N-2 cuts create islands.
2. **Island-aware linear flow.** Failed edges are removed. Each remaining island is balanced by proportional generation curtailment or demand shedding, then solved with a DC-style `B θ = P` system in NumPy. Edge flow is `(θ_u − θ_v) / x_uv`. Thermal stress is `|flow| / capacity`.
3. **Sequential cascades.** After the initial k failures, every overloaded edge trips, the solver reruns, and the process repeats until the network is stable or the step budget is reached.
4. **N-k evaluation.** Exhaustive mode covers every combination for `k = 1..3` (32, 496, and 4,960 contingencies on the benchmark). Seeded sampling covers `k = 4..15`. Results stay deterministic for a fixed seed, worker count, and batch size.
5. **Risk and mitigation.** Contingencies are ranked by a composite of unserved demand, cascade trips, extra islands, and overload. Candidate upgrades increase a stressed edge capacity or add a redundant edge, then are ordered by risk reduction per unit cost.

## Quickstart

```bash
python -m pip install -e ".[dev]"

# Exhaustive N-2 study on the built-in benchmark
nk-sim run --k 2 --workers 4 --batch-size 256 --output report.json

# REST API
uvicorn nk_sim.api:app --host 0.0.0.0 --port 8000
```

Python 3.11+ is required. Runtime dependencies are NumPy, FastAPI, Pydantic v2, and Uvicorn.

### CLI

```bash
nk-sim run --k 2 --workers 4 --batch-size 256 --output report.json
nk-sim run --k 5 --mode sample --seed 42 --sample-size 512 --output sample-k5.json
nk-sim benchmark-network
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--k` | `2` | Simultaneous initial edge failures (`1..15`) |
| `--workers` | `1` | `ProcessPoolExecutor` size |
| `--batch-size` | `256` | Contingencies evaluated per worker task |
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
  -d '{"k": 2, "workers": 2, "batch_size": 256, "include_mitigations": true}'
```

`POST /simulate` accepts `k`, `workers`, `batch_size`, `mode`, `seed`, `sample_size`, `max_ranked`, and `include_mitigations`. Validation errors return HTTP 422; unsupported exhaustive sizes return HTTP 400.

## Parallel benchmark

Measured on this repository's development VM (4 vCPU, Python 3.12, NumPy 1.26) with:

```bash
python benchmarks/bench_parallel.py
```

The run evaluates **exhaustive k=3** on the built-in 20-node / 32-edge network: **4,960 contingencies**, batch size 256, mitigations disabled.

| Workers | Contingencies | Wall time (s) | Throughput (contingencies/s) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,960 | 3.639 | 1,363.0 | 1.00 |
| 2 | 4,960 | 1.885 | 2,631.8 | 1.93 |
| 4 | 4,960 | 1.173 | 4,227.7 | 3.10 |

Speedup is wall time relative to the 1-worker run. Re-running the benchmark on other hardware will change the absolute times; the table above is the measured result from this VM.

## Tests and quality checks

```bash
ruff check src tests benchmarks
pytest
```

The suite covers topology invariants, solver conservation, islanding, cascade behavior, serial vs. parallel determinism, mitigation ranking, the CLI, and the FastAPI endpoints.

## Docker

```bash
docker build -t nk-contingency-sim .
docker run --rm -p 8000:8000 nk-contingency-sim
```

## Project layout

```
src/nk_sim/          Core engine, CLI, and FastAPI app
tests/               Pytest suite
benchmarks/          Parallel throughput benchmark
.github/workflows/   CI: ruff + pytest
```

## License

MIT. See [LICENSE](LICENSE).
