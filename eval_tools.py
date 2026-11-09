"""Shared model and scoring tools for steps 5-9 (Deliverable 3).
Same scoring rules as step 4, so the baseline and the new models are compared the same way."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier
from helpers import SEED

# Columns an attacker's own program can change (its processes, DLLs, handles, injected code, hiding).
# Kernel-wide columns (services, kernel modules, callbacks) mostly describe the machine, not the malware.
PROCESS_GROUPS = ("pslist", "dlllist", "handles", "ldrmodules", "malfind", "psxview")
PROCESS_RATIOS = ("hidden_dll_ratio", "handles_file_frac", "handles_mutant_frac", "handles_key_frac",
                  "psxview_hidden_per_proc")
MACHINE_GROUPS = ("svcscan", "modules", "callbacks")


def process_level_columns(columns):
    return [c for c in columns if c.split(".")[0] in PROCESS_GROUPS or c in PROCESS_RATIOS]


def machine_level_columns(columns):
    return [c for c in columns if c.split(".")[0] in MACHINE_GROUPS or c == "svc_driver_frac"]


def log1p_clip(X):
    return np.log1p(np.clip(X, 0, None))


def make_model(name, params=None, n_classes=2):
    """Baseline = logistic regression (same as step 4). Candidates = Random Forest and XGBoost."""
    params = params or {}
    if name == "LogReg":
        return make_pipeline(FunctionTransformer(log1p_clip), StandardScaler(),
                             LogisticRegression(max_iter=3000, random_state=SEED, **params))
    if name == "RandomForest":
        base = dict(n_estimators=300, n_jobs=-1, random_state=SEED)
        base.update(params)
        return RandomForestClassifier(**base)
    if name == "XGBoost":
        base = dict(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                    tree_method="hist", n_jobs=-1, random_state=SEED, verbosity=0)
        if n_classes > 2:
            base.update(objective="multi:softprob", eval_metric="mlogloss")
        else:
            base.update(eval_metric="logloss")
        base.update(params)
        return XGBClassifier(**base)
    raise ValueError(name)


def calibration_error(y, prob, n_bins=10):
    y, prob = np.asarray(y), np.asarray(prob)
    group = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    return float(sum((group == g).mean() * abs(prob[group == g].mean() - y[group == g].mean())
                     for g in range(n_bins) if (group == g).any()))


def score_binary(y, prob, threshold=0.5):
    y, prob = np.asarray(y), np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "false_alarm_rate": fp / (fp + tn) if (fp + tn) else float("nan"),
            "roc_auc": roc_auc_score(y, prob) if len(set(y)) > 1 else float("nan"),
            "pr_auc": average_precision_score(y, prob) if len(set(y)) > 1 else float("nan"),
            "brier": float(np.mean((prob - y) ** 2)), "ece": calibration_error(y, prob),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": threshold}


def _groups(y, sample_ids):
    """Dumps of one malware sample are near-copies, so they are re-drawn together. Safe dumps one by one."""
    g = np.array([s if label == 1 else f"safe{i}" for i, (s, label) in enumerate(zip(sample_ids, y))])
    codes, _ = pd.factorize(g)
    return np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])


def bootstrap_binary(y, prob, sample_ids, threshold=0.5, n_draws=500):
    """95% range (2.5th-97.5th percentile) from a grouped bootstrap, same method as step 4."""
    rng = np.random.RandomState(SEED)
    y, prob = np.asarray(y), np.asarray(prob)
    rows_of_group = _groups(y, sample_ids)
    out = {"precision": [], "recall": [], "false_alarm_rate": [], "f1": [], "pr_auc": []}
    for _ in range(n_draws):
        rows = np.concatenate([rows_of_group[g] for g in rng.randint(0, len(rows_of_group), len(rows_of_group))])
        yy, pp = y[rows], prob[rows]
        pred = pp >= threshold
        tp, fn = (pred & (yy == 1)).sum(), (~pred & (yy == 1)).sum()
        fp, tn = (pred & (yy == 0)).sum(), (~pred & (yy == 0)).sum()
        out["precision"].append(tp / max(tp + fp, 1)); out["recall"].append(tp / (tp + fn))
        out["false_alarm_rate"].append(fp / (fp + tn)); out["f1"].append(2 * tp / (2 * tp + fp + fn))
        out["pr_auc"].append(average_precision_score(yy, pp))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def bootstrap_accuracy(y_true, y_pred, sample_ids, n_draws=500):
    """95% range for type accuracy and macro-F1, re-drawing whole malware samples."""
    rng = np.random.RandomState(SEED)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    codes, _ = pd.factorize(np.asarray(sample_ids))
    rows_of_group = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    acc, mf1 = [], []
    for _ in range(n_draws):
        rows = np.concatenate([rows_of_group[g] for g in rng.randint(0, len(rows_of_group), len(rows_of_group))])
        acc.append(accuracy_score(y_true[rows], y_pred[rows]))
        mf1.append(f1_score(y_true[rows], y_pred[rows], average="macro"))
    return {"accuracy": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
            "macro_f1": [float(np.percentile(mf1, 2.5)), float(np.percentile(mf1, 97.5))]}


def family_folds(info, seed=SEED):
    """Leave-one-family-out folds: each malware family is one fold; safe dumps are spread randomly."""
    families = sorted(info.loc[info.is_malware == 1, "family"].unique())
    rng = np.random.RandomState(seed)
    fold = pd.Series(-1, index=info.index)
    safe = info.index[info.is_malware == 0]
    fold[safe] = rng.randint(0, len(families), len(safe))
    for i, fam in enumerate(families):
        fold[info.family == fam] = i
    return fold, families


def lofo_predict(name, params, X, info):
    """Out-of-fold malware probability for every row, hiding one family at a time."""
    fold, families = family_folds(info)
    prob = pd.Series(np.nan, index=X.index)
    for i in range(len(families)):
        test = fold == i
        model = make_model(name, params).fit(X[~test], info.is_malware[~test])
        prob[test] = model.predict_proba(X[test])[:, 1]
    return prob, fold, families


def pick_threshold(y, prob, max_far=0.01):
    """Lowest cut-off whose false alarm rate stays at or below max_far (so recall is as high as possible).
    Chosen on out-of-fold training predictions only, never on validation or test."""
    y, prob = np.asarray(y), np.asarray(prob)
    safe_scores = np.sort(prob[y == 0])
    allowed = int(np.floor(max_far * len(safe_scores)))
    cut = safe_scores[-allowed - 1] if allowed < len(safe_scores) else 0.0
    return float(np.nextafter(cut, 1))
