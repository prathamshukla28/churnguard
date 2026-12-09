"""Best-effort MLflow experiment tracking.

If MLflow is installed and tracking is enabled, training and evaluation runs are
logged (params, cross-validation scores, test metrics) to MLflow's default local
store: a SQLite database ``mlflow.db`` in the working directory, with any
artifacts under ``mlruns/`` (MLflow 3.x; older MLflow, or a directory that already
holds file-store runs, keeps everything under ``mlruns/``). Point
``MLFLOW_TRACKING_URI`` elsewhere to override. Browse runs with
``mlflow ui --backend-store-uri sqlite:///mlflow.db``; ``make clean`` removes both.

Tracking is optional: a missing MLflow, or any logging error, never breaks the
actual pipeline. Such a failure is logged once per call as a warning on the
``churnguard.tracking`` logger, giving the exception type and a sanitised,
truncated message (control characters stripped, URL credentials and token-like
values redacted) so the log line can neither be forged nor leak secrets.

Disable with the environment variable ``CHURNGUARD_TRACKING=0`` (the test suite
and CI set this to keep runs clean).
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from .config import Config

_EXPERIMENT = "churnguard"
_MAX_REASON_CHARS = 300

_log = logging.getLogger("churnguard.tracking")

# C0/C1 control characters (incl. CR/LF/tab) and Unicode line/paragraph separators.
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f  ]")
# scheme://user:password@host -> scheme://***@host
_URL_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^/@\s]+@")
# token=..., password: ..., api_key=... -> token=***
_SECRET_VALUE = re.compile(
    r"(?i)\b((?:access_?|auth_?)?token|password|passwd|secret|api[_-]?key)(\s*[=:]\s*)[^\s&,;'\"]+"
)


def _enabled() -> bool:
    return os.environ.get("CHURNGUARD_TRACKING", "1") == "1"


def _safe_reason(exc: BaseException) -> str:
    """One-line, secret-redacted, length-capped description of ``exc``."""
    text = str(exc)
    text = _URL_USERINFO.sub(r"\1***@", text)
    text = _SECRET_VALUE.sub(r"\1\2***", text)
    text = _CONTROL_CHARS.sub(" ", text).strip()
    if len(text) > _MAX_REASON_CHARS:
        text = text[:_MAX_REASON_CHARS] + "..."
    name = type(exc).__name__
    return f"{name}: {text}" if text else name


def _warn_skipped(stage: str, exc: BaseException) -> None:
    _log.warning(
        "MLflow tracking skipped for %s (set CHURNGUARD_TRACKING=0 to disable): %s",
        stage,
        _safe_reason(exc),
    )


def log_training_run(
    cfg: Config,
    model_name: str,
    cv_scores: dict[str, float],
    best_params: dict[str, Any],
) -> None:
    """Log model selection + tuning results. Never raises; warns on failure."""
    if not _enabled():
        return
    try:
        import mlflow

        mlflow.set_experiment(_EXPERIMENT)
        with mlflow.start_run(run_name=f"train-{model_name}"):
            mlflow.log_param("selected_model", model_name)
            mlflow.log_param("seed", cfg.seed)
            mlflow.log_param("tuning", cfg.get("model", "tuning", "enabled"))
            mlflow.log_param("calibration", cfg.get("model", "calibration", "enabled"))
            for key, value in best_params.items():
                mlflow.log_param(key, value)
            for name, score in cv_scores.items():
                mlflow.log_metric(f"cv_auc__{name}", score)
    except Exception as exc:  # noqa: BLE001 - tracking must never break training
        _warn_skipped("training", exc)


def log_evaluation(metrics: dict[str, Any]) -> None:
    """Log flat numeric test metrics. Never raises; warns on failure."""
    if not _enabled():
        return
    try:
        import mlflow

        mlflow.set_experiment(_EXPERIMENT)
        with mlflow.start_run(run_name="evaluate"):
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    mlflow.log_metric(key, float(value))
    except Exception as exc:  # noqa: BLE001 - tracking must never break evaluation
        _warn_skipped("evaluation", exc)
