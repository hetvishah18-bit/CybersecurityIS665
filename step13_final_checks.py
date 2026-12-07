"""STEP 13 - Final-report additions.
A. Locked-test confusion matrices (detection for all 3 models, type for XGBoost).
B. Operational cost: training time, scoring time per dump, saved model size.
C. Hardened defense (planned in Deliverable 3): an OR-ensemble of two adversarially trained XGBoost models,
   one on all columns and one on process-level columns only. Measured on Split B validation (new families):
   false alarms on clean safe dumps, and recall under the real-safe-dump mimicry attack from step 8.
The locked test set was already opened once in step 7 with frozen settings; part A only re-draws those
same predictions as matrices, no setting is chosen on it."""
import pickle
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from helpers import *
from eval_tools import *

X = pd.read_pickle("data/processed/features.pkl")
info = pd.read_pickle("data/processed/labels.pkl")
splits = pd.read_csv("data/processed/splits.csv", index_col=0).loc[X.index]
best = load_json("model_comparison.json")["best_params"]
MODELS = ["LogReg", "RandomForest", "XGBoost"]
out = {}

# ---------- A + B. locked test matrices and cost ----------
fit, test = splits.split_b.isin(["train", "val"]), splits.split_b == "test"
out["locked_test_confusion"], out["cost"] = {}, {}
for name in MODELS:
    t0 = time.perf_counter()
    m = make_model(name, best[name]).fit(X[fit], info.is_malware[fit])
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(3):
        p = m.predict_proba(X[test])[:, 1]
    score_ms = (time.perf_counter() - t0) / 3 / test.sum() * 1000
    cm = confusion_matrix(info.is_malware[test], (p >= 0.5).astype(int), labels=[0, 1])
    out["locked_test_confusion"][name] = cm.tolist()
    out["cost"][name] = {"train_seconds": round(train_s, 2), "score_ms_per_dump": round(score_ms, 4),
                         "model_size_kb": round(len(pickle.dumps(m)) / 1024, 1)}
    print(name, cm.tolist(), out["cost"][name], flush=True)
labels = sorted(info.loc[info.is_malware == 1, "type"].unique()); code = {t: k for k, t in enumerate(labels)}
mf, mt = fit & (info.is_malware == 1), test & (info.is_malware == 1)
tm = make_model("XGBoost", best["XGBoost"], n_classes=3).fit(X[mf], info.type[mf].map(code))
type_cm = confusion_matrix(info.type[mt].map(code), tm.predict(X[mt]).astype(int))
out["locked_test_type_confusion_xgboost"], out["type_labels"] = type_cm.tolist(), labels

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, cm, lab, title in ((ax[0], np.array(out["locked_test_confusion"]["XGBoost"]), ["Safe", "Malware"], "Detection (XGBoost)"),
                          (ax[1], type_cm, labels, "Malware type (XGBoost)")):
    pct = cm / cm.sum(axis=1, keepdims=True)
    a.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(lab)):
        for j in range(len(lab)):
            a.text(j, i, f"{cm[i, j]:,}\n({pct[i, j]:.1%})", ha="center", va="center", fontsize=9,
                   color="white" if pct[i, j] > 0.6 else "black")
    a.set_xticks(range(len(lab))); a.set_xticklabels(lab); a.set_yticks(range(len(lab))); a.set_yticklabels(lab)
    a.set_xlabel("Predicted"); a.set_ylabel("True"); a.set_title(title + "\nlocked test families: Conti, TIBS, Reconyc", fontsize=10)
plt.tight_layout(); plt.savefig("results/figures/fig7_locked_test_confusion.png", dpi=180); plt.close()

# ---------- C. hardened defense: OR-ensemble ----------
proc = process_level_columns(X.columns)
tr, va = splits.split_b == "train", splits.split_b == "val"
safe_median = X.loc[tr & (info.is_malware == 0), proc].median()
mal_val, safe_val = va & (info.is_malware == 1), va & (info.is_malware == 0)
rng = np.random.RandomState(SEED)
sample = X[tr].sample(4000, random_state=SEED).index


def adv_train(cols, order):
    Xtr, ytr = X.loc[tr, cols], info.is_malware[tr]
    m = Xtr[ytr == 1].copy()
    ks = rng.randint(1, len(order) + 1, len(m))
    vals = m.values.copy()
    for j, k in enumerate(ks):
        idx = [Xtr.columns.get_loc(c) for c in order[:k]]
        vals[j, idx] = safe_median[order[:k]].values
    Xa = pd.concat([Xtr.reset_index(drop=True), pd.DataFrame(vals, columns=cols)], ignore_index=True)
    ya = np.concatenate([ytr.values, np.ones(len(m), int)])
    return make_model("XGBoost", best["XGBoost"]).fit(Xa, ya)


base_p = make_model("XGBoost", best["XGBoost"]).fit(X.loc[tr, proc], info.is_malware[tr])
imp = permutation_importance(base_p, X.loc[sample, proc], info.is_malware[sample], n_repeats=3,
                             random_state=SEED, scoring="average_precision")
order = list(pd.Series(imp.importances_mean, index=proc).sort_values(ascending=False).index)
m_all = adv_train(list(X.columns), order)
m_proc = adv_train(proc, order)
budgets = [0, 1, 3, 5, 10, len(proc)]
donors = X.loc[safe_val]
pick = donors.iloc[np.random.RandomState(SEED).randint(0, len(donors), mal_val.sum())]


def scores(Xm):
    return m_all.predict_proba(Xm)[:, 1], m_proc.predict_proba(Xm[proc])[:, 1]


res = {"budgets": budgets, "recall": {"all_columns_defended": [], "process_only_defended": [], "or_ensemble": []}}
for k in budgets:
    Xm = X.loc[mal_val].copy()
    if k:
        Xm[order[:k]] = pick[order[:k]].values
    a, p = scores(Xm)
    res["recall"]["all_columns_defended"].append(float((a >= 0.5).mean()))
    res["recall"]["process_only_defended"].append(float((p >= 0.5).mean()))
    res["recall"]["or_ensemble"].append(float(((a >= 0.5) | (p >= 0.5)).mean()))
a, p = scores(X.loc[safe_val])
res["false_alarm_rate"] = {"all_columns_defended": float((a >= 0.5).mean()), "process_only_defended": float((p >= 0.5).mean()),
                           "or_ensemble": float(((a >= 0.5) | (p >= 0.5)).mean())}
res["n_safe_val"] = int(safe_val.sum()); res["n_malware_val"] = int(mal_val.sum())
out["ensemble_defense"] = res
print({k: [round(x, 3) for x in v] for k, v in res["recall"].items()}, res["false_alarm_rate"])
save_json(out, "final_checks.json")
print("Done step 13")
