"""Project-specific Vowpal Wabbit adapter for CTR experiments.

Implements feature namespaces, hashing, quadratic interactions, FTRL, L1/L2
regularization and positive-class importance weighting, using the installed
`vowpalwabbit` package through its Python module entry point.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

_SAFE = re.compile(r"[^A-Za-z0-9_.\-]")


def _tok(s: str) -> str:
    return _SAFE.sub("_", str(s))[:80]


@dataclass
class VWConfig:
    namespace_features: dict[str, list[str]] = field(default_factory=dict)
    numeric_features: list[str] = field(default_factory=list)
    categorical_features: list[str] = field(default_factory=list)
    interactions: list[str] = field(default_factory=lambda: ["ud", "ui", "dc", "ti"])
    bit_precision: int = 22
    learning_rate: float = 0.05
    l1: float = 0.0
    l2: float = 0.0001
    ftrl: bool = True
    ftrl_alpha: float = 0.02
    ftrl_beta: float = 0.5
    passes: int = 10
    positive_weight: float = 1.0
    loss_function: str = "logistic"
    hash_all: bool = True
    extra_args: list[str] = field(default_factory=list)


class VWCTRAdapter:
    """Binary CTR adapter with train-fitted numeric scaling and VW CLI backend."""

    def __init__(self, config: VWConfig):
        self.config = config
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self.medians_: dict[str, float] = {}
        self.model_path: Path | None = None
        self._tmpdir: Path | None = None

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in self.config.numeric_features:
            if c not in out:
                out[c] = np.nan
            med = self.medians_.get(c, 0.0)
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(med)
            mean = self.means_.get(c, 0.0)
            std = self.stds_.get(c, 1.0) or 1.0
            out[c] = np.clip((out[c] - mean) / std, -6.0, 6.0)
        for c in self.config.categorical_features:
            if c not in out:
                out[c] = "MISSING"
            out[c] = out[c].fillna("MISSING").astype(str)
        return out

    def _fit_scalers(self, df: pd.DataFrame) -> None:
        for c in self.config.numeric_features:
            s = pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series([np.nan])
            med = float(s.median()) if s.notna().any() else 0.0
            filled = s.fillna(med)
            self.medians_[c] = med
            self.means_[c] = float(filled.mean())
            self.stds_[c] = float(filled.std(ddof=0)) or 1.0

    def _line(self, row: pd.Series, label: int | None = None, weight: float = 1.0) -> str:
        parts: list[str] = []
        if label is not None:
            # VW logistic loss uses {-1, +1} labels; 0 is reserved/unlabeled in VW.
            lab = 1 if int(label) == 1 else -1
            parts.append(f"{lab} {weight:.6g}")
        for ns, cols in self.config.namespace_features.items():
            feats = []
            for c in cols:
                if c in self.config.numeric_features:
                    feats.append(f"{_tok(c)}={float(row[c]):.5g}")
                elif c in self.config.categorical_features:
                    val = _tok(row.get(c, "MISSING"))
                    feats.append(f"{_tok(c)}={val}")
                else:
                    # binary/small integer feature from a namespace list
                    feats.append(f"{_tok(c)}={float(row.get(c, 0.0)):.5g}")
            if feats:
                parts.append(f"|{ns} " + " ".join(feats))
        return " ".join(parts)

    def _write(self, df: pd.DataFrame, path: Path, y=None, weights=None) -> None:
        prep = self._prepare(df)
        lines = []
        for i, (_, row) in enumerate(prep.iterrows()):
            if y is None:
                lines.append(self._line(row, None))
            else:
                w = float(weights[i]) if weights is not None else 1.0
                lines.append(self._line(row, int(y[i]), w))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _args(self, train_file: Path, model: Path, cache: Path) -> list[str]:
        c = self.config
        args = [
            "-d", str(train_file), "-f", str(model), "--cache_file", str(cache),
            "--passes", str(c.passes), "--holdout_off", "--quiet",
            "--loss_function", c.loss_function, "--link", "logistic",
            "--bit_precision", str(c.bit_precision),
            "--learning_rate", str(c.learning_rate),
            "--l1", str(c.l1), "--l2", str(c.l2),
        ]
        if c.ftrl:
            args.extend(["--ftrl", "--ftrl_alpha", str(c.ftrl_alpha),
                         "--ftrl_beta", str(c.ftrl_beta)])
        if c.hash_all:
            args.append("--hash")
            args.append("all")
        for inter in c.interactions:
            if len(inter) == 2:
                args.extend(["-q", inter])
            elif len(inter) == 3:
                args.extend(["--cubic", inter])
            elif len(inter) == 4:
                args.extend(["--interactions", ":".join(inter)])
        args.extend(c.extra_args)
        return args

    def _run(self, args: list[str], cwd: Path | None = None) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "vowpalwabbit", *args],
            capture_output=True, text=True, cwd=cwd,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"vw failed ({proc.returncode}): {proc.stderr[-2000:]}")

    def fit(self, train_df: pd.DataFrame, y_train, val_df: pd.DataFrame | None = None,
            y_val=None, model_path: str | Path | None = None) -> "VWCTRAdapter":
        self._fit_scalers(train_df)
        tmp = Path(tempfile.mkdtemp(prefix="vw_ctr_"))
        self._tmpdir = tmp
        train_file = tmp / "train.vw"
        weights = None
        if self.config.positive_weight != 1.0:
            y_arr = np.asarray(y_train)
            weights = np.where(y_arr == 1, self.config.positive_weight, 1.0)
        self._write(train_df, train_file, y_train, weights)
        model = Path(model_path) if model_path else tmp / "model.vw"
        model.parent.mkdir(parents=True, exist_ok=True)
        self._run(self._args(train_file, model, tmp / "cache.vw"))
        self.model_path = model
        return self

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        if self.model_path is None:
            raise RuntimeError("VW model is not fitted")
        tmp = Path(tempfile.mkdtemp(prefix="vw_pred_"))
        test_file = tmp / "test.vw"
        pred_file = tmp / "preds.txt"
        self._write(df, test_file)
        self._run(["-i", str(self.model_path), "-t", "-d", str(test_file),
                   "-p", str(pred_file), "--quiet"])
        preds = np.array([float(x) for x in pred_file.read_text().split()], dtype=float)
        shutil.rmtree(tmp, ignore_errors=True)
        return preds

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.predict_raw(df), 1e-6, 1 - 1e-6)
        w = self.config.positive_weight
        if w != 1.0:
            # Invert importance-weighting shift under the standard prior-odds assumption.
            p = p / (w - (w - 1.0) * p)
        return np.clip(p, 1e-6, 1 - 1e-6)
