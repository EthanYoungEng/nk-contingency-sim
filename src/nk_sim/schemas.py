"""Pydantic v2 request and response models for the REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    cpp_available: bool
    default_backend: Literal["python", "cpp"]


class NodeModel(BaseModel):
    id: int
    label: str
    generation: float
    demand: float


class EdgeModel(BaseModel):
    id: int
    label: str
    u: int
    v: int
    impedance: float
    capacity: float


class NetworkResponse(BaseModel):
    name: str
    n_nodes: int
    n_edges: int
    nodes: list[NodeModel]
    edges: list[EdgeModel]
    total_generation: float
    total_demand: float


class SimulateRequest(BaseModel):
    k: int = Field(default=2, ge=1, le=15)
    workers: int = Field(default=1, ge=1, le=32)
    batch_size: int = Field(default=256, ge=1, le=10_000)
    mode: Literal["auto", "exhaustive", "sample"] = "auto"
    seed: int = 42
    sample_size: int = Field(default=512, ge=1, le=20_000)
    max_ranked: int = Field(default=25, ge=1, le=500)
    include_mitigations: bool = True
    backend: Literal["auto", "python", "cpp"] = "auto"


class ContingencyModel(BaseModel):
    failed_edges: list[int]
    cascade_trips: list[int]
    cascade_depth: int
    n_islands: int
    unserved_demand: float
    max_loading: float
    n_overloaded: int
    risk_score: float


class MitigationModel(BaseModel):
    candidate_id: str
    kind: str
    description: str
    cost: float
    baseline_risk: float
    upgraded_risk: float
    risk_reduction: float
    risk_reduction_per_cost: float


class SimulateResponse(BaseModel):
    network_name: str
    n_nodes: int
    n_edges: int
    k: int
    mode: str
    seed: int
    sample_size: int | None
    workers: int
    batch_size: int
    backend: str
    n_contingencies: int
    summary: dict[str, Any]
    ranked: list[ContingencyModel]
    mitigations: list[MitigationModel]
