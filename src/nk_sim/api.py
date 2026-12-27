"""FastAPI service for synthetic N-k contingency simulation."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from nk_sim import __version__
from nk_sim.backend import backend_info
from nk_sim.engine import SimulationConfig, run_simulation
from nk_sim.schemas import (
    HealthResponse,
    NetworkResponse,
    SimulateRequest,
    SimulateResponse,
)
from nk_sim.topology import benchmark_network


def create_app() -> FastAPI:
    app = FastAPI(
        title="nk-contingency-sim",
        version=__version__,
        description=(
            "Synthetic N-k contingency simulation on an IEEE-style "
            "20-node / 32-edge benchmark network."
        ),
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        info = backend_info()
        return HealthResponse(
            status="ok",
            service="nk-contingency-sim",
            version=__version__,
            cpp_available=bool(info["cpp_available"]),
            default_backend=info["default_backend"],  # type: ignore[arg-type]
        )

    @app.get("/networks/benchmark", response_model=NetworkResponse)
    def get_benchmark() -> NetworkResponse:
        return NetworkResponse.model_validate(benchmark_network().to_dict())

    @app.post("/simulate", response_model=SimulateResponse)
    def simulate(request: SimulateRequest) -> SimulateResponse:
        try:
            report = run_simulation(
                SimulationConfig(
                    k=request.k,
                    workers=request.workers,
                    batch_size=request.batch_size,
                    mode=request.mode,
                    seed=request.seed,
                    sample_size=request.sample_size,
                    max_ranked=request.max_ranked,
                    include_mitigations=request.include_mitigations,
                    backend=request.backend,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return SimulateResponse.model_validate(report.to_dict())

    return app


app = create_app()
