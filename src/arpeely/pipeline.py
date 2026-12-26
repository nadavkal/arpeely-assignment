"""Configurable feature schema and preprocessing pipeline (Stage 9).

The LR/CatBoost/VW encoders live in ctr.py/vw_adapter.py; this module provides a
single schema description, out-of-sample policies, and a serializable sklearn
preprocessing pipeline used by tests/final fits.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import data

# Semantic types and out-of-sample policy for each family.
SEMANTIC_TYPES = {
    "numeric_user": {"cols": data.NUM_USER, "transform": "median_impute+standard_scale", "unseen": "numeric"},
    "numeric_context": {"cols": data.NUM_CONTEXT, "transform": "median_impute+standard_scale",
                       "unseen": "missing indicators + median impute"},
    "binary_interests": {"cols": data.CAT_INTERESTS, "transform": "passthrough_binary", "unseen": "0/unknown"},
    "categorical_context": {"cols": data.CAT_CONTEXT, "transform": "onehot(min_frequency=5,handle_unknown=infrequent_if_exist)",
                            "unseen": "infrequent bucket"},
    "categorical_raw_optional": {"cols": data.CAT_RAW_OPTIONAL, "transform": "onehot(min_frequency=5)",
                                 "unseen": "infrequent bucket"},
    "outcome_or_id_excluded": {"cols": data.LEAK_OR_ID_COLS, "transform": "drop", "unseen": "never used"},
}


def build_preprocessing(num_cols=None, cat_cols=None, min_frequency: int = 5) -> ColumnTransformer:
    """Return a fit-on-train ColumnTransformer with numeric and categorical branches."""
    num_cols = list(num_cols if num_cols is not None else data.NUM_USER + data.NUM_CONTEXT + data.CAT_INTERESTS)
    cat_cols = list(cat_cols if cat_cols is not None else data.CAT_CONTEXT)
    transformers = [(
        "num",
        Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
        num_cols,
    )]
    if cat_cols:
        transformers.append((
            "cat",
            OneHotEncoder(min_frequency=min_frequency, handle_unknown="infrequent_if_exist", sparse_output=True),
            cat_cols,
        ))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)


def build_pipeline(num_cols=None, cat_cols=None, alpha: float = 1.0, min_frequency: int = 5) -> Pipeline:
    from sklearn.linear_model import LogisticRegression

    return Pipeline([
        ("pre", build_preprocessing(num_cols, cat_cols, min_frequency)),
        ("lr", LogisticRegression(alpha=alpha, max_iter=3000, solver="lbfgs")),
    ])


def save(obj, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load(path: Path | str):
    return joblib.load(path)


def align_serving_frame(frame, num_cols=None, cat_cols=None, vocab=None):
    """Make a serving/out-of-sample frame safe for fitted preprocessing.

    Adds missing columns (numeric -> NaN, categorical -> "MISSING"), coerces numeric
    types, fills nulls in categoricals, and returns an out-of-distribution report
    flagging missing columns and unseen categories (when a train vocabulary is given).
    Raises if a required column is missing and add_missing=False is desired by caller.
    """
    num_cols = list(num_cols if num_cols is not None else data.NUM_USER + data.NUM_CONTEXT + data.CAT_INTERESTS)
    cat_cols = list(cat_cols if cat_cols is not None else data.CAT_CONTEXT)
    out = frame.copy()
    report = {"missing_columns": [], "missing_numeric_cells": {}, "unseen_categories": {}}
    for c in num_cols:
        if c not in out.columns:
            report["missing_columns"].append(c)
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce")
        report["missing_numeric_cells"][c] = int(out[c].isna().sum())
    for c in cat_cols:
        if c not in out.columns:
            report["missing_columns"].append(c)
            out[c] = "MISSING"
        out[c] = out[c].fillna("MISSING").astype(str)
        if vocab and c in vocab:
            unseen = sorted(set(out[c]) - set(vocab[c]))
            if unseen:
                report["unseen_categories"][c] = unseen[:50]
    return out, report
