"""CTR modeling helpers: feature sets, logistic pipeline, CatBoost and evaluation."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import data
from .evaluation import binary_metrics, calibration_table, expected_calibration_error, select_threshold

warnings.filterwarnings("ignore")

NUM_ALL = data.NUM_USER + data.NUM_CONTEXT + data.CAT_INTERESTS
CAT_ALL = data.CAT_CONTEXT


def feature_config(name: str) -> dict:
    """Return numeric/categorical feature lists for a named feature set."""
    if name == "user_numeric_only":
        return {"num": data.NUM_USER, "cat": []}
    if name == "context_only":
        return {"num": data.NUM_CONTEXT, "cat": data.CAT_CONTEXT}
    if name == "combined":
        return {"num": NUM_ALL, "cat": CAT_ALL}
    if name == "combined_plus_raw_ua":
        return {"num": NUM_ALL, "cat": CAT_ALL + ["user_agent"]}
    if name == "minus_shopping":
        num = [c for c in NUM_ALL if c not in {"cat_shopping", "interest_count"}]
        return {"num": num, "cat": CAT_ALL}
    if name == "combined_minus_viewability_session_depth":
        drop = {"viewability_clean", "viewability_missing", "session_depth_clean", "session_depth_missing"}
        return {"num": [c for c in NUM_ALL if c not in drop], "cat": CAT_ALL}
    if name == "minus_all_interests":
        num = [c for c in NUM_ALL if c != "interest_count" and c not in data.CAT_INTERESTS]
        return {"num": num, "cat": CAT_ALL}
    raise ValueError(name)


def make_lr_pipeline(num_cols, cat_cols, alpha: float = 1.0, positive_weight: float = 1.0) -> Pipeline:
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    transformers = [("num", num_pipe, num_cols)]
    if cat_cols:
        transformers.append((
            "cat",
            OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist", sparse_output=True),
            cat_cols,
        ))
    pre = ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0)
    cw = None if positive_weight == 1.0 else {0: 1.0, 1: float(positive_weight)}
    lr = LogisticRegression(alpha=alpha, max_iter=3000, solver="lbfgs", class_weight=cw)
    return Pipeline([("pre", pre), ("lr", lr)])


def prior_correct(p: np.ndarray, weight: float) -> np.ndarray:
    if weight == 1.0:
        return p
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.clip(p / (weight - (weight - 1.0) * p), 1e-6, 1 - 1e-6)


def catboost_frame(df: pd.DataFrame, num_cols, cat_cols) -> pd.DataFrame:
    X = df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].fillna("MISSING").astype(str)
    return X


def fit_catboost(
    train: pd.DataFrame, y_train, val: pd.DataFrame | None = None, y_val=None,
    num_cols=None, cat_cols=None, positive_weight: float = 1.0,
    iterations: int = 500, learning_rate: float = 0.05, depth: int = 6,
    seed: int = 42, verbose: int = 0, thread_count: int = 6,
):
    from catboost import CatBoostClassifier

    num_cols = num_cols or NUM_ALL
    cat_cols = cat_cols or CAT_ALL
    Xtr = catboost_frame(train, num_cols, cat_cols)
    ytr = np.asarray(y_train).astype(int)
    params = dict(
        iterations=iterations, learning_rate=learning_rate, depth=depth,
        l2_leaf_reg=3.0, random_seed=seed, verbose=verbose, thread_count=thread_count,
        loss_function="Logloss", eval_metric="AUC", allow_writing_files=False,
        od_type="Iter", od_wait=80,
    )
    if positive_weight != 1.0:
        params["class_weights"] = [1.0, float(positive_weight)]
    model = CatBoostClassifier(**params)
    if val is not None and y_val is not None:
        Xva = catboost_frame(val, num_cols, cat_cols)
        model.fit(Xtr, ytr, cat_features=cat_cols, eval_set=(Xva, np.asarray(y_val).astype(int)),
                  use_best_model=True)
    else:
        model.fit(Xtr, ytr, cat_features=cat_cols)
    return model


def predict_catboost(model, df: pd.DataFrame, num_cols=None, cat_cols=None) -> np.ndarray:
    num_cols = num_cols or NUM_ALL
    cat_cols = cat_cols or CAT_ALL
    return model.predict_proba(catboost_frame(df, num_cols, cat_cols))[:, 1]


def evaluate_predictions(name: str, y_val, p_val, y_temporal, p_temporal,
                         y_train=None, p_train=None, extra: dict | None = None) -> dict:
    thr = select_threshold(y_val, p_val, "f1")
    val = binary_metrics(y_val, p_val, thr)
    tmp = binary_metrics(y_temporal, p_temporal, thr)
    result = {
        "model": name,
        "val_log_loss": val["log_loss"],
        "val_roc_auc": val["roc_auc"],
        "val_ap": val["ap"],
        "val_brier": val["brier"],
        "val_ece": expected_calibration_error(y_val, p_val),
        "threshold": thr,
        "temporal_log_loss": tmp["log_loss"],
        "temporal_roc_auc": tmp["roc_auc"],
        "temporal_ap": tmp["ap"],
        "temporal_brier": tmp["brier"],
        "temporal_ece": expected_calibration_error(y_temporal, p_temporal),
        "temporal_precision": tmp["precision"],
        "temporal_recall": tmp["recall"],
        "temporal_f1": tmp["f1"],
        "temporal_n": tmp["n"],
        "temporal_positives": tmp["positives"],
    }
    if y_train is not None and p_train is not None:
        tr = binary_metrics(y_train, p_train, thr)
        result.update({"train_log_loss": tr["log_loss"], "train_roc_auc": tr["roc_auc"], "train_ap": tr["ap"]})
    if extra:
        result.update(extra)
    return result


def lr_feature_importance(pipe: Pipeline, top_n: int = 30) -> list[dict]:
    """Aggregate absolute coefficients by original source feature."""
    names = pipe.named_steps["pre"].get_feature_names_out()
    coefs = pipe.named_steps["lr"].coef_[0]
    pre = pipe.named_steps["pre"]
    src_cols = []
    for branch in ("num", "cat"):
        if branch in pre.named_transformers_:
            src_cols.extend(list(pre.transformers_[[t[0] for t in pre.transformers].index(branch)][2]))
    rows = []
    for n, c in zip(names, coefs):
        n = str(n)
        src = n.split("__", 1)[-1]
        if n.startswith("cat__"):
            rest = n[len("cat__"):]
            # Longest matching original category column; one-hot suffixes follow column name.
            matches = [col for col in src_cols if rest == col or rest.startswith(col + "_")]
            if matches:
                src = max(matches, key=len)
        elif n.startswith("num__"):
            src = n[len("num__"):]
        rows.append({"encoded_feature": n, "feature": src, "coefficient": float(c), "abs": float(abs(c))})
    rows.sort(key=lambda r: r["abs"], reverse=True)
    return rows[:top_n]
