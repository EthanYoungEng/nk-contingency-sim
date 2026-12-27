"""Head-to-head exhaustive k=3 benchmark: Python/NumPy vs C++20."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from nk_sim.backend import cpp_available
from nk_sim.engine import SimulationConfig, run_simulation
from nk_sim.topology import benchmark_network

WORKER_COUNTS = (1, 2, 4)
K = 3
BATCH_SIZE = 256
EXPECTED_CONTINGENCIES = 4960


def _limit_threads() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def run_once(backend: str, workers: int) -> dict[str, float | int | str]:
    config = SimulationConfig(
        k=K,
        workers=workers,
        batch_size=BATCH_SIZE,
        mode="exhaustive",
        include_mitigations=False,
        max_ranked=10,
        backend=backend,
    )
    started = time.perf_counter()
    report = run_simulation(config, network=benchmark_network())
    elapsed = time.perf_counter() - started
    if report.n_contingencies != EXPECTED_CONTINGENCIES:
        raise RuntimeError(
            f"expected {EXPECTED_CONTINGENCIES} contingencies, got {report.n_contingencies}"
        )
    throughput = report.n_contingencies / elapsed if elapsed > 0 else 0.0
    return {
        "backend": backend,
        "workers": workers,
        "contingencies": report.n_contingencies,
        "wall_time_s": elapsed,
        "throughput_cps": throughput,
    }


def _print_table(rows: list[dict[str, float | int | str]]) -> None:
    header = (
        f"{'backend':>8}  {'workers':>8}  {'contingencies':>14}  {'wall_time_s':>12}  "
        f"{'throughput_cps':>15}  {'speedup':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{str(row['backend']):>8}  {int(row['workers']):8d}  {int(row['contingencies']):14d}  "
            f"{float(row['wall_time_s']):12.3f}  {float(row['throughput_cps']):15.1f}  "
            f"{float(row['speedup']):8.2f}"
        )


def main() -> int:
    _limit_threads()
    backends = ["python"]
    if cpp_available():
        backends.append("cpp")
    else:
        print("C++ backend is not compiled; benchmarking Python only.")

    # Warm both solvers before timed runs.
    for backend in backends:
        run_simulation(
            SimulationConfig(
                k=1,
                workers=1,
                include_mitigations=False,
                max_ranked=1,
                backend=backend,
            ),
            network=benchmark_network(),
        )

    rows: list[dict[str, float | int | str]] = []
    for backend in backends:
        backend_rows = [run_once(backend, workers) for workers in WORKER_COUNTS]
        baseline = float(backend_rows[0]["wall_time_s"])
        for row in backend_rows:
            row["speedup"] = baseline / float(row["wall_time_s"]) if row["wall_time_s"] else 0.0
        rows.extend(backend_rows)

    _print_table(rows)
    output = Path(__file__).resolve().parent / "results.json"
    output.write_text(
        json.dumps({"k": K, "batch_size": BATCH_SIZE, "runs": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
