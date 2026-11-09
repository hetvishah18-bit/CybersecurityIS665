"""STEP 5 - Compare the baseline (logistic regression) with Random Forest and XGBoost.
1. Tune each model with a small grid, scored by hiding one TRAINING family at a time (Split B training rows only).
2. Pick an alarm cut-off per model from those same out-of-fold training predictions (false alarms <= 1%).
3. Score every model the same way on: Split A validation, Split B validation (new families),
   and leave-one-family-out over all 12 non-test families. 95% ranges use a grouped bootstrap.
4. Second job: name the malware TYPE under three designs (random rows, new samples of known families, new families).
The Split B TEST rows stay locked here (they are opened once in step 7)."""
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_curve, confusion_matrix
from sklearn.model_selection import GroupKFold
from helpers import *
from eval_tools import *

X = pd.read_pickle("data/processed/features.pkl")
info = pd.read_pickle("data/processed/labels.pkl")
splits = pd.read_csv("data/processed/splits.csv", index_col=0).loc[X.index]
MODELS = ["LogReg", "RandomForest", "XGBoost"]
GRIDS = {
    "LogReg": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "RandomForest": [{"max_depth": d, "min_samples_leaf": l, "max_features": f}
                     for d, l, f in itertools.product((None, 12), (1, 5), ("sqrt", 0.5))],
    "XGBoost": [{"max_depth": d, "learning_rate": lr} for d, lr in itertools.product((3, 6), (0.05, 0.1))],
}
out = {"tuning": {}, "threshold": {}, "split_a": {}, "split_b": {}, "lofo": {}, "type": {}}

# ---------- 1-2. Tuning + cut-off (Split B training rows only) ----------
tr_b = splits.split_b == "train"
Xt, it = X[tr_b], info[tr_b]
best = {}
for name in MODELS:
    results = []
    for params in GRIDS[name]:
        prob, _, _ = lofo_predict(name, params, Xt, it)
        results.append((log_loss(it.is_malware, prob.clip(1e-6, 1 - 1e-6)), params, prob))
    results.sort(key=lambda r: r[0])
    loss, params, oof = results[0]
    best[name] = params
    out["tuning"][name] = {"best_params": params, "best_logloss": loss,
                           "grid": [{"params": p, "logloss": l} for l, p, _ in results]}
    out["threshold"][name] = pick_threshold(it.is_malware, oof, max_far=0.01)
    print(name, "best", params, "logloss", round(loss, 4), "cut-off", round(out["threshold"][name], 4), flush=True)

# ---------- 3. Detection scores ----------
val_probs = {}
for name in MODELS:
    for split in ("split_a", "split_b"):
        tr, va = splits[split] == "train", splits[split] == "val"
        model = make_model(name, best[name]).fit(X[tr], info.is_malware[tr])
        prob = model.predict_proba(X[va])[:, 1]
        y = info.is_malware[va].values
        res = {"at_0.5": score_binary(y, prob, 0.5),
               "at_tuned": score_binary(y, prob, out["threshold"][name]),
               "range_95": bootstrap_binary(y, prob, info.loc[va, "sample_id"].values, 0.5)}
        missed = info[va][(y == 1) & (prob < 0.5)]
        res["missed_by_family"] = missed["family"].value_counts().to_dict()
        out[split][name] = res
        val_probs[(name, split)] = pd.Series(prob, index=X.index[va])
    # leave-one-family-out over train + validation of Split B (12 families; test families excluded)
    use = splits.split_b.isin(["train", "val"])
    prob, fold, families = lofo_predict(name, best[name], X[use], info[use])
    iu = info[use]
    res = {"at_0.5": score_binary(iu.is_malware, prob, 0.5),
           "at_tuned": score_binary(iu.is_malware, prob, out["threshold"][name]),
           "range_95": bootstrap_binary(iu.is_malware.values, prob.values, iu.sample_id.values, 0.5)}
    res["recall_by_family"] = {f: float((prob[iu.family == f] >= 0.5).mean()) for f in families}
    out["lofo"][name] = res
    prob.to_frame("prob").join(iu).to_pickle(f"data/processed/lofo_{name}.pkl")
    r = out["split_b"][name]["at_0.5"]
    print(f"{name:12s} B-val recall {r['recall']:.4f} FAR {r['false_alarm_rate']:.4f} PR-AUC {r['pr_auc']:.4f} | "
          f"LOFO recall {res['at_0.5']['recall']:.4f} FAR {res['at_0.5']['false_alarm_rate']:.4f}", flush=True)

# ---------- 4. Malware TYPE (malware rows only) ----------
mal = info.is_malware == 1
designs = {}
designs["random_rows (Split A)"] = [(mal & (splits.split_a == "train"), mal & (splits.split_a == "val"))]
designs["new_families (Split B)"] = [(mal & (splits.split_b == "train"), mal & (splits.split_b == "val"))]
# new samples of KNOWN families: 5 folds grouped by sample id (no sample in two parts), non-test rows only
nt = mal & (splits.split_b != "test")
gkf = GroupKFold(n_splits=5)
idx = X.index[nt]
designs["new_samples_known_families (5-fold grouped)"] = [
    (pd.Series(X.index.isin(idx[a]), index=X.index), pd.Series(X.index.isin(idx[b]), index=X.index))
    for a, b in gkf.split(idx, groups=info.loc[idx, "sample_id"])]
labels = sorted(info.loc[mal, "type"].unique())
code = {t: k for k, t in enumerate(labels)}
type_confusion = {}
for name in MODELS:
    out["type"][name] = {}
    for design, folds in designs.items():
        y_all, p_all, s_all = [], [], []
        for tr, va in folds:
            m = make_model(name, best[name] if name != "LogReg" else {}, n_classes=3)
            m.fit(X[tr], info.type[tr].map(code))
            p_all.append(m.predict(X[va])); y_all.append(info.type[va].map(code).values)
            s_all.append(info.sample_id[va].values)
        y_all, p_all, s_all = np.concatenate(y_all), np.concatenate(p_all).astype(int), np.concatenate(s_all)
        out["type"][name][design] = {"accuracy": accuracy_score(y_all, p_all),
                                     "macro_f1": f1_score(y_all, p_all, average="macro"),
                                     "range_95": bootstrap_accuracy(y_all, p_all, s_all),
                                     "guessing": float(pd.Series(y_all).value_counts(normalize=True).max())}
        if design.startswith("new_samples"):
            type_confusion[name] = confusion_matrix(y_all, p_all).tolist()
        print(name, design, round(out["type"][name][design]["accuracy"], 3), flush=True)
out["type_labels"], out["type_confusion_new_samples"] = labels, type_confusion
out["best_params"] = best
save_json(out, "model_comparison.json")

# ---------- Figure: precision-recall curves on Split B validation (new families) ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
colors = {"LogReg": "#2b7bba", "RandomForest": "#3a9e5f", "XGBoost": "#d1495b"}
va = splits.split_b == "val"
for name in MODELS:
    p = val_probs[(name, "split_b")]
    prec, rec, _ = precision_recall_curve(info.is_malware[va], p)
    ax[0].plot(rec, prec, label=f"{name} (PR-AUC {out['split_b'][name]['at_0.5']['pr_auc']:.4f})", color=colors[name])
ax[0].set_xlim(0.95, 1.001); ax[0].set_ylim(0.95, 1.001)
ax[0].set_xlabel("Recall (share of malware caught)"); ax[0].set_ylabel("Precision")
ax[0].set_title("Detection, Split B validation (new families)\n(zoomed to 0.95-1.0)"); ax[0].legend(loc="lower left", fontsize=8)
d = "new_samples_known_families (5-fold grouped)"
design_names = ["random_rows (Split A)", d, "new_families (Split B)"]
short = ["Random rows\n(Split A, leaky)", "New samples,\nknown families", "New families\n(Split B)"]
w = 0.26
for k, name in enumerate(MODELS):
    vals = [out["type"][name][dn]["accuracy"] for dn in design_names]
    err = np.array([[v - out["type"][name][dn]["range_95"]["accuracy"][0], out["type"][name][dn]["range_95"]["accuracy"][1] - v]
                    for v, dn in zip(vals, design_names)]).T
    ax[1].bar(np.arange(3) + (k - 1) * w, vals, w, yerr=err, capsize=3, label=name, color=colors[name])
ax[1].axhline(0.80, ls="--", color="gray", lw=1); ax[1].text(2.45, 0.81, "goal 80%", fontsize=8, ha="right", color="gray")
ax[1].axhline(0.34, ls=":", color="gray", lw=1); ax[1].text(2.45, 0.35, "guessing", fontsize=8, ha="right", color="gray")
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(short, fontsize=8); ax[1].set_ylim(0, 1)
ax[1].set_ylabel("Type accuracy"); ax[1].set_title("Naming the type (ransomware / spyware / trojan)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("results/figures/fig3_model_comparison.png", dpi=180); plt.close()
print("Done step 5")
