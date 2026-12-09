"""Tests for best-effort MLflow tracking (``churnguard.tracking``).

Every test that talks to MLflow uses a throwaway SQLite store under ``tmp_path``
(no server, no network) and runs from ``tmp_path`` so nothing lands in the repo.
"""

from __future__ import annotations

import logging
import re
import sys
import types
from pathlib import Path

import pytest

from churnguard import tracking
from churnguard.config import Config

_ROOT = Path(__file__).resolve().parents[1]


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture()
def tracking_logs():
    """Capture ``churnguard.tracking`` records directly.

    Attached to the module logger itself because the parent ``churnguard`` logger
    stops propagating once the API has configured JSON logging.
    """
    logger = logging.getLogger("churnguard.tracking")
    handler = _ListHandler()
    logger.addHandler(handler)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)


@pytest.fixture()
def enabled(monkeypatch, tmp_path):
    """Enable tracking against a temp SQLite store, running from ``tmp_path``."""
    monkeypatch.setenv("CHURNGUARD_TRACKING", "1")
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "tracking.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{db}")
    return f"sqlite:///{db}"


@pytest.fixture()
def broken_mlflow(monkeypatch):
    """Install a fake ``mlflow`` whose first call fails with a hostile message."""
    fake = types.ModuleType("mlflow")

    def _boom(*_args, **_kwargs):
        raise RuntimeError(
            "store unreachable at https://alice:s3cr3t-pw@mlflow.internal/api\n"
            "2026-01-01 CRITICAL forged log line token=abc123XYZ"
        )

    fake.set_experiment = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    return fake


def _cfg() -> Config:
    return Config(
        raw={
            "seed": 7,
            "model": {"tuning": {"enabled": False}, "calibration": {"enabled": True}},
        }
    )


def _runs(uri: str):
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("churnguard")
    assert exp is not None
    return client.search_runs([exp.experiment_id])


# --- happy path: real MLflow, temp SQLite store ------------------------------


def test_training_run_logged_to_tracking_store(enabled):
    pytest.importorskip("mlflow")
    tracking.log_training_run(
        _cfg(), "logistic_regression", {"logistic_regression": 0.84}, {"C": 0.5}
    )

    (run,) = _runs(enabled)
    assert run.info.run_name == "train-logistic_regression"
    assert run.info.status == "FINISHED"
    assert run.data.params == {
        "selected_model": "logistic_regression",
        "seed": "7",
        "tuning": "False",
        "calibration": "True",
        "C": "0.5",
    }
    assert run.data.metrics == {"cv_auc__logistic_regression": pytest.approx(0.84)}


def test_evaluation_logs_only_numeric_non_bool_metrics(enabled):
    pytest.importorskip("mlflow")
    tracking.log_evaluation({"roc_auc": 0.84, "n_test": 1409, "calibrated": True, "model": "lr"})

    (run,) = _runs(enabled)
    assert run.info.run_name == "evaluate"
    assert run.data.metrics == {"roc_auc": pytest.approx(0.84), "n_test": 1409.0}


def test_default_store_is_mlflow_db_in_working_dir(monkeypatch, tmp_path):
    """With no MLFLOW_TRACKING_URI, runs land in ./mlflow.db (what `make clean` removes)."""
    pytest.importorskip("mlflow")
    monkeypatch.setenv("CHURNGUARD_TRACKING", "1")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.chdir(tmp_path)

    tracking.log_evaluation({"roc_auc": 0.84})

    assert (tmp_path / "mlflow.db").is_file()
    assert _runs(f"sqlite:///{tmp_path / 'mlflow.db'}")


def test_disabled_tracking_is_a_no_op(monkeypatch, tmp_path, broken_mlflow, tracking_logs):
    monkeypatch.setenv("CHURNGUARD_TRACKING", "0")
    monkeypatch.chdir(tmp_path)

    tracking.log_training_run(_cfg(), "lr", {}, {})
    tracking.log_evaluation({"roc_auc": 0.84})

    assert tracking_logs == []
    assert list(tmp_path.iterdir()) == []


# --- failure path: never raise, but say why ------------------------------------


@pytest.mark.parametrize(
    ("call", "stage"),
    [
        (lambda: tracking.log_training_run(_cfg(), "lr", {"lr": 0.8}, {}), "training"),
        (lambda: tracking.log_evaluation({"roc_auc": 0.8}), "evaluation"),
    ],
    ids=["training", "evaluation"],
)
def test_tracking_failure_is_warned_not_swallowed(
    enabled, broken_mlflow, tracking_logs, call, stage
):
    call()  # must not raise

    assert len(tracking_logs) == 1
    record = tracking_logs[0]
    assert record.levelno == logging.WARNING
    message = record.getMessage()
    assert stage in message
    assert "RuntimeError" in message
    assert "store unreachable" in message


def test_failure_warning_is_single_line_and_redacted(enabled, broken_mlflow, tracking_logs):
    tracking.log_evaluation({"roc_auc": 0.8})

    message = tracking_logs[0].getMessage()
    assert not re.search(r"[\r\n\x00-\x1f  ]", message)  # no forged log lines
    assert "s3cr3t-pw" not in message and "alice" not in message
    assert "abc123XYZ" not in message
    assert "https://***@mlflow.internal" in message
    assert "token=***" in message


def test_missing_mlflow_warns(enabled, monkeypatch, tracking_logs):
    monkeypatch.setitem(sys.modules, "mlflow", None)  # makes `import mlflow` fail

    tracking.log_training_run(_cfg(), "lr", {}, {})

    assert len(tracking_logs) == 1
    message = tracking_logs[0].getMessage()
    assert re.search(r"(ModuleNotFound|Import)Error", message) and "mlflow" in message


def test_safe_reason_truncates_and_handles_empty_messages():
    long_reason = tracking._safe_reason(ValueError("x" * 5000))
    assert len(long_reason) < 400 and long_reason.endswith("...")
    assert tracking._safe_reason(KeyError()) == "KeyError"
    assert tracking._safe_reason(OSError("a b\x85c")) == "OSError: a b c"


def test_training_still_succeeds_when_tracking_fails(
    fresh_cfg, enabled, broken_mlflow, tracking_logs
):
    from churnguard.train import train_and_save

    result = train_and_save(fresh_cfg)

    assert Path(fresh_cfg.path("artifacts", "model_path")).is_file()
    assert result.bundle is not None
    assert any("training" in r.getMessage() for r in tracking_logs)


# --- `make clean` matches where MLflow actually writes --------------------------


def test_make_clean_removes_mlflow_store():
    makefile = (_ROOT / "Makefile").read_text(encoding="utf-8")
    recipe = re.search(r"^clean:.*\n((?:\t.*\n)+)", makefile, re.MULTILINE)
    assert recipe is not None
    targets = recipe.group(1).split()
    assert "mlflow.db" in targets
    assert "mlruns" in targets  # MLflow's default artifact root (and legacy file store)
