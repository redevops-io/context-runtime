"""The calibration fitting script saves the map for one tenant, so the control plane (which loads only a map fit for the
tenant that loads it) can use it once approved; a map for another tenant is quarantined."""
from __future__ import annotations

import json

import pytest

from context_runtime.integrations.calibration import CalibrationLog, CalibrationMap
from context_runtime.learning import state as learned_state
from context_runtime.scripts import fit_calibration


@pytest.fixture
def fresh_registry(monkeypatch):
    monkeypatch.setattr(learned_state, "_quarantined", {})


def _log(path, rows: int = 30) -> None:
    log = CalibrationLog(str(path))
    for i in range(rows):
        log.append("hybrid", "conceptual", 1.0 if i % 2 else 0.0, [{"score": i / rows, "rel": i % 2}])


def _scope(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["cr_learned_state"]["scope"]


def test_a_cr_tenants_tenant_gets_its_own_files_and_scope(tmp_path, monkeypatch, fresh_registry):
    monkeypatch.setenv("CONTEXT_RUNTIME_HOME", str(tmp_path))
    _log(tmp_path / "librechat_calib_log_finance.jsonl")
    assert fit_calibration.main(["--tenant", "finance", "--min-samples", "5"]) == 0
    out = tmp_path / "librechat_calibration_finance.json"
    assert _scope(out) == {"learner": "CalibrationMap", "tenant": "finance"}
    assert CalibrationMap.load(out, require_approved=True, scope={"tenant": "finance"}) is None     # not yet approved
    learned_state.approve(out, by="test operator")
    assert CalibrationMap.load(out, require_approved=True, scope={"tenant": "finance"}).has("hybrid")
    assert CalibrationMap.load(out, require_approved=True, scope={"tenant": "medical"}) is None     # not another's


def test_the_single_tenant_default_uses_the_shim_model_id(tmp_path, monkeypatch, fresh_registry):
    monkeypatch.setenv("CONTEXT_RUNTIME_HOME", str(tmp_path))
    monkeypatch.setenv("CR_SHIM_MODEL_ID", "docs-bot")
    _log(tmp_path / "librechat_calib_log.jsonl")
    assert fit_calibration.main(["--min-samples", "5"]) == 0
    assert _scope(tmp_path / "librechat_calibration.json") == {"learner": "CalibrationMap", "tenant": "docs-bot"}


def test_the_single_tenant_default_out_is_cr_calibration_path_when_set(tmp_path, monkeypatch, fresh_registry):
    """The single chat tenant's map is loaded from CR_CALIBRATION_PATH when it is set, so that is where it is written. A
    CR_TENANTS tenant keeps its own file, and an explicit --out wins."""
    monkeypatch.setenv("CONTEXT_RUNTIME_HOME", str(tmp_path))
    custom = tmp_path / "elsewhere" / "calibration.json"
    custom.parent.mkdir()
    monkeypatch.setenv("CR_CALIBRATION_PATH", str(custom))
    _log(tmp_path / "librechat_calib_log.jsonl")
    _log(tmp_path / "librechat_calib_log_finance.jsonl")
    assert fit_calibration.main(["--min-samples", "5"]) == 0
    assert custom.exists() and not (tmp_path / "librechat_calibration.json").exists()
    assert fit_calibration.main(["--tenant", "finance", "--min-samples", "5"]) == 0
    assert (tmp_path / "librechat_calibration_finance.json").exists()
    explicit = tmp_path / "explicit.json"
    assert fit_calibration.main(["--min-samples", "5", "--out", str(explicit)]) == 0
    assert explicit.exists()


def test_no_rows_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTEXT_RUNTIME_HOME", str(tmp_path))
    assert fit_calibration.main(["--tenant", "finance"]) == 1
    assert not (tmp_path / "librechat_calibration_finance.json").exists()
