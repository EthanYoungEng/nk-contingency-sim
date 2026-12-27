import json
from pathlib import Path

import pytest

from nk_sim.cli import main


def test_cli_run_writes_report(tmp_path: Path):
    output = tmp_path / "report.json"
    code = main(
        [
            "run",
            "--k",
            "1",
            "--workers",
            "1",
            "--batch-size",
            "16",
            "--output",
            str(output),
            "--no-mitigations",
        ]
    )
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["k"] == 1
    assert payload["n_contingencies"] == 32
    assert payload["mode"] == "exhaustive"
    assert payload["ranked"]
    assert payload["summary"]["worst_risk"] >= payload["ranked"][-1]["risk_score"]


def test_cli_required_flags_are_accepted(tmp_path: Path):
    output = tmp_path / "report.json"
    code = main(
        [
            "run",
            "--k",
            "2",
            "--workers",
            "2",
            "--batch-size",
            "256",
            "--output",
            str(output),
            "--no-mitigations",
            "--max-ranked",
            "5",
        ]
    )
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["n_contingencies"] == 496
    assert payload["workers"] == 2
    assert payload["batch_size"] == 256
    assert len(payload["ranked"]) == 5


def test_cli_rejects_invalid_k():
    with pytest.raises(SystemExit):
        main(["run", "--k", "0", "--output", "unused.json"])


def test_cli_python_and_cpp_backends(tmp_path: Path):
    python_out = tmp_path / "python.json"
    cpp_out = tmp_path / "cpp.json"
    assert (
        main(
            [
                "run",
                "--k",
                "1",
                "--backend",
                "python",
                "--workers",
                "1",
                "--output",
                str(python_out),
                "--no-mitigations",
            ]
        )
        == 0
    )
    from nk_sim.backend import cpp_available

    if not cpp_available():
        pytest.skip("C++ backend is not compiled")
    assert (
        main(
            [
                "run",
                "--k",
                "1",
                "--backend",
                "cpp",
                "--workers",
                "2",
                "--output",
                str(cpp_out),
                "--no-mitigations",
            ]
        )
        == 0
    )
    python_payload = json.loads(python_out.read_text(encoding="utf-8"))
    cpp_payload = json.loads(cpp_out.read_text(encoding="utf-8"))
    assert python_payload["backend"] == "python"
    assert cpp_payload["backend"] == "cpp"
    assert python_payload["n_contingencies"] == cpp_payload["n_contingencies"] == 32
    assert python_payload["ranked"][0]["failed_edges"] == cpp_payload["ranked"][0]["failed_edges"]


def test_cli_benchmark_network_prints_json(capsys):
    code = main(["benchmark-network"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_nodes"] == 20
    assert payload["n_edges"] == 32
