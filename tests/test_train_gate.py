import json

import pytest

from spam import gate, train

GATE = {"min_roc_auc": 0.95, "min_f1": 0.90, "max_brier": 0.06, "max_ece": 0.04,
        "max_roc_auc_drop": 0.003, "max_brier_increase": 0.003}


def candidate(**test):
    base = {"accuracy": 0.94, "precision": 0.93, "recall": 0.93, "f1": 0.93, "roc_auc": 0.987,
            "brier": 0.042, "ece": 0.02}
    return {"test": {**base, **test}, "uncalibrated": {**base, "brier": 0.046, "ece": 0.055},
            "params": {"n_estimators": 300, "calibration": "isotonic"}, "git_sha": "abc1234",
            "data_sha256": "deadbeef", "trained_at": "2026-11-30T00:00:00+00:00"}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    # Pin the settings: unit tests must not depend on whatever experiment params.yaml currently holds.
    result = train.main(["--out", str(out), "--n-estimators", "60", "--calibration", "isotonic"])
    return out, result


def test_training_writes_every_artifact(trained):
    out, result = trained
    assert {p.name for p in out.iterdir()} == {"model.joblib", "metrics.json", "reliability.png", "model_card.md"}
    assert json.loads((out / "metrics.json").read_text())["params"]["n_estimators"] == 60
    assert "Held-out test metrics" in (out / "model_card.md").read_text()


def test_calibration_improves_calibration_without_hurting_ranking(trained):
    _, result = trained
    assert result["test"]["ece"] < result["uncalibrated"]["ece"]
    assert result["test"]["roc_auc"] == pytest.approx(result["uncalibrated"]["roc_auc"], abs=0.01)


def test_trained_model_passes_absolute_gate(trained):
    _, result = trained
    assert all(ok for _, ok, _ in gate.checks(result, None, GATE))


def test_gate_without_champion_uses_absolute_bars_only():
    assert len(gate.checks(candidate(), None, GATE)) == 4
    assert not all(ok for _, ok, _ in gate.checks(candidate(ece=0.06), None, GATE))


def test_gate_blocks_regression_against_production():
    production = candidate()
    worse = candidate(roc_auc=0.980, brier=0.050)
    failed = [name for name, ok, _ in gate.checks(worse, production, GATE) if not ok]
    assert failed == ["ROC AUC vs production", "Brier vs production"]
    slightly_worse = candidate(roc_auc=0.985, brier=0.044)   # within tolerance
    assert all(ok for _, ok, _ in gate.checks(slightly_worse, production, GATE))


def test_cli_writes_report_output_and_exit_code(tmp_path, monkeypatch):
    params = tmp_path / "params.yaml"
    params.write_text("gate:\n" + "".join(f"  {k}: {v}\n" for k, v in GATE.items()))
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(candidate()))
    bad.write_text(json.dumps(candidate(f=0.5, f1=0.5)))
    github_output = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))
    report = tmp_path / "report.md"

    assert gate.main(["--candidate", str(good), "--champion", str(tmp_path / "none.json"),
                      "--params", str(params), "--report", str(report)]) == 0
    assert report.read_text().startswith(gate.MARKER) and "passes" in report.read_text()
    assert gate.main(["--candidate", str(bad), "--champion", str(good),
                      "--params", str(params), "--report", str(report)]) == 1
    assert github_output.read_text().splitlines() == ["promote=true", "promote=false"]
