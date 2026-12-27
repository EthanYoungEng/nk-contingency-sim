"""Command-line interface for nk-contingency-sim."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nk_sim.engine import SimulationConfig, run_simulation
from nk_sim.topology import benchmark_network


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nk-sim",
        description="Synthetic N-k contingency simulation on an IEEE-style benchmark network.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Evaluate N-k contingencies and write a JSON report")
    run.add_argument("--k", type=int, default=2, help="Number of simultaneous edge failures")
    run.add_argument("--workers", type=int, default=1, help="Process-pool worker count")
    run.add_argument("--batch-size", type=int, default=256, help="Contingencies per worker batch")
    run.add_argument(
        "--mode",
        choices=("auto", "exhaustive", "sample"),
        default="auto",
        help="Exhaustive for k<=3 by default; seeded sampling otherwise",
    )
    run.add_argument("--seed", type=int, default=42, help="Sampling seed")
    run.add_argument(
        "--sample-size",
        type=int,
        default=512,
        help="Sampled contingencies when sampling",
    )
    run.add_argument(
        "--max-ranked",
        type=int,
        default=25,
        help="Worst scenarios to keep in the report",
    )
    run.add_argument(
        "--no-mitigations",
        action="store_true",
        help="Skip capacity and redundancy scoring",
    )
    run.add_argument("--output", type=Path, default=Path("report.json"), help="Report path")
    run.add_argument(
        "--backend",
        choices=("auto", "python", "cpp"),
        default="auto",
        help="Solver backend: auto selects cpp when the extension is compiled",
    )

    sub.add_parser("benchmark-network", help="Print the built-in 20-node / 32-edge network as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark-network":
        json.dump(benchmark_network().to_dict(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    if args.command == "run":
        try:
            report = run_simulation(
                SimulationConfig(
                    k=args.k,
                    workers=args.workers,
                    batch_size=args.batch_size,
                    mode=args.mode,
                    seed=args.seed,
                    sample_size=args.sample_size,
                    max_ranked=args.max_ranked,
                    include_mitigations=not args.no_mitigations,
                    backend=args.backend,
                )
            )
        except ValueError as exc:
            parser.error(str(exc))
            return 2
        args.output.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote {report.n_contingencies} contingencies "
            f"(k={report.k}, mode={report.mode}, backend={report.backend}) to {args.output}"
        )
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
