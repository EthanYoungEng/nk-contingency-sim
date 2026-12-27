from nk_sim.engine import SimulationConfig, run_simulation


def test_engine_report_contains_ranked_scenarios_and_mitigations():
    report = run_simulation(
        SimulationConfig(k=1, workers=1, batch_size=16, include_mitigations=True, max_ranked=8)
    )
    payload = report.to_dict()
    assert payload["n_nodes"] == 20
    assert payload["n_edges"] == 32
    assert payload["n_contingencies"] == 32
    assert len(payload["ranked"]) == 8
    assert payload["mitigations"]
    assert payload["summary"]["intact_unserved_demand"] == 0.0
    ratios = [item["risk_reduction_per_cost"] for item in payload["mitigations"]]
    assert ratios == sorted(ratios, reverse=True)


def test_engine_rejects_k_outside_supported_range():
    try:
        run_simulation(SimulationConfig(k=16, include_mitigations=False))
    except ValueError as exc:
        assert "k must be between 1 and 15" in str(exc)
    else:
        raise AssertionError("expected ValueError for k=16")
