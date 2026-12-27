"""Measure exhaustive k=3 throughput on the built-in 20-node / 32-edge network."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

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


def run_once(workers: int) -> dict[str, float | int]:
    config = SimulationConfig(
        k=K,
        workers=workers,
        batch_size=BATCH_SIZE,
        mode="exhaustive",
        include_mitigations=False,
        max_ranked=10,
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
        "workers": workers,
        "contingencies": report.n_contingencies,
        "wall_time_s": elapsed,
        "throughput_cps": throughput,
    }


def main() -> int:
    _limit_threads()
    # Warm the solver and process-start path before timed runs.
    run_simulation(
        SimulationConfig(k=1, workers=1, include_mitigations=False, max_ranked=1),
        network=benchmark_network(),
    )

    rows = [run_once(workers) for workers in WORKER_COUNTS]
    baseline = float(rows[0]["wall_time_s"])
    for row in rows:
        row["speedup"] = baseline / float(row["wall_time_s"]) if row["wall_time_s"] else 0.0

    header = (
        f"{'workers':>8}  {'contingencies':>14}  {'wall_time_s':>12}  "
        f"{'throughput_cps':>15}  {'speedup':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{int(row['workers']):8d}  {int(row['contingencies']):14d}  "
            f"{float(row['wall_time_s']):12.3f}  {float(row['throughput_cps']):15.1f}  "
            f"{float(row['speedup']):8.2f}"
        )

    output = Path(__file__).resolve().parent / "results.json"
    output.write_text(json.dumps({"k": K, "batch_size": BATCH_SIZE, "runs": rows}, indent=2) + "\n")
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
