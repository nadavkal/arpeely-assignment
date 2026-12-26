"""Thin wrapper around AIE-MDLC local MLflow-compatible tracking."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

try:
    from mdlc import tracking as mdlc_tracking
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "Install AIE-MDLC editable into the project venv: "
        "uv pip install -e ~/repos/AIE-MDLC"
    ) from exc

ROOT = Path(__file__).resolve().parents[2]


def log_run(experiment: str, name: str, params: dict, metrics: dict, artifacts: list | None = None) -> dict:
    clean_p = {}
    for k, v in params.items():
        if isinstance(v, (int, float, str, bool, np.integer, np.floating)):
            clean_p[k] = v.item() if isinstance(v, (np.integer, np.floating)) else v
        else:
            clean_p[k] = json.dumps(v, default=str)[:1200]
    clean_m = {}
    for k, v in metrics.items():
        if v is None:
            continue
        try:
            f = float(v)
        except Exception:
            continue
        if np.isfinite(f):
            clean_m[k] = f
    arts = [str(a) for a in (artifacts or []) if Path(a).exists()]
    rec = mdlc_tracking.log_run(ROOT, experiment, name, clean_p, clean_m, arts)
    return rec
