"""STEP 8 - Adversarial evasion test (feature-space mimicry) and a first defense.
Threat model: the attacker controls their own malware program, so they can change PROCESS-level columns
(processes, DLLs, handles, injected code, hiding). They cannot freely change machine-wide columns
(services, kernel modules, callbacks) without admin/kernel access. They do NOT see the model's weights
(grey box) but can guess which signals matter.
Attack: for each malware dump in Split B validation (new families), copy the k most important process-level
columns from a typical safe dump (training safe median). k = 0, 1, 3, 5, 10, all process columns.
Run on (a) full-column models and (b) process-only models (what remains once lab side effects are removed).
Defense: adversarial training - add 'mimicked' malware copies (random k) to the training rows."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from helpers import *
from eval_tools import *

X = pd.read_pickle("data/processed/features.pkl")
info = pd.read_pickle("data/processed/labels.pkl")
splits = pd.read_csv("data/processed/splits.csv", index_col=0).loc[X.index]
best = load_json("model_comparison.json")["best_params"]
proc = process_level_columns(X.columns)
tr, va = splits.split_b == "train", splits.split_b == "val"
safe_median = X.loc[tr & (info.is_malware == 0), proc].median()
mal_val = va & (info.is_malware == 1)
safe_val = va & (info.is_malware == 0)
BUDGETS = [0, 1, 3, 5, 10, len(proc)]
rng = np.random.RandomState(SEED)


def ranking(model, Xs, ys, cols):
    """Order process-level columns by permutation importance on a training sample (what a careful attacker might estimate)."""
    imp = permutation_importance(model, Xs, ys, n_repeats=3, random_state=SEED, scoring="average_precision", n_jobs=1)
    s = pd.Series(imp.importances_mean, index=Xs.columns)
    return [c for c in s.sort_values(ascending=False).index if c in cols]


def attack(Xm, order, k):
    Xa = Xm.copy()
    if k:
        cols = order[:k]
        Xa[cols] = np.broadcast_to(safe_median[cols].values, (len(Xa), k))
    return Xa


def attack_real(Xm, order, k, donor_pool):
    """Stronger, more realistic attack: copy the k columns from a REAL safe dump (a different random one per
    malware dump, taken from validation safe rows the model never trained on), not from the median."""
    Xa = Xm.copy()
    if k:
        cols = order[:k]
        donors = donor_pool.iloc[np.random.RandomState(SEED).randint(0, len(donor_pool), len(Xa))]
        Xa[cols] = donors[cols].values
    return Xa


def augment(Xtr, ytr, order, n_copies=1):
    """Adversarial training: for each training malware dump add one copy with a random number of top columns mimicked."""
    m = Xtr[ytr == 1]
    copies = []
    for _ in range(n_copies):
        c = m.copy()
        ks = rng.randint(1, len(order) + 1, len(c))
        vals = c.values
        for j, k in enumerate(ks):
            idx = [Xtr.columns.get_loc(col) for col in order[:k]]
            vals[j, idx] = safe_median[order[:k]].values
        copies.append(pd.DataFrame(vals, index=None, columns=Xtr.columns))
    Xaug = pd.concat([Xtr.reset_index(drop=True)] + copies, ignore_index=True)
    yaug = np.concatenate([ytr.values] + [np.ones(len(m), int)] * n_copies)
    return Xaug, yaug


out = {"budgets": BUDGETS, "n_process_columns": len(proc)}
sample = X[tr].sample(4000, random_state=SEED).index
for colset_name, cols in (("all_columns", list(X.columns)), ("process_only", proc)):
    out[colset_name] = {}
    for name in ("LogReg", "RandomForest", "XGBoost"):
        model = make_model(name, best[name]).fit(X.loc[tr, cols], info.is_malware[tr])
        order = ranking(model, X.loc[sample, cols], info.is_malware[sample], proc)
        far = float((model.predict_proba(X.loc[safe_val, cols])[:, 1] >= 0.5).mean())
        rec = []
        for k in BUDGETS:
            Xa = attack(X.loc[mal_val, cols], order, k)
            rec.append(float((model.predict_proba(Xa)[:, 1] >= 0.5).mean()))
        res = {"clean_false_alarm_rate": far, "recall_by_budget": rec, "attack_order_top5": order[:5]}
        # defense: adversarial training (same attack order)
        Xaug, yaug = augment(X.loc[tr, cols], info.is_malware[tr], order)
        dmodel = make_model(name, best[name]).fit(Xaug, yaug)
        res["defended_clean_false_alarm_rate"] = float((dmodel.predict_proba(X.loc[safe_val, cols])[:, 1] >= 0.5).mean())
        res["defended_recall_by_budget"] = [float((dmodel.predict_proba(attack(X.loc[mal_val, cols], order, k))[:, 1] >= 0.5).mean())
                                            for k in BUDGETS]
        donor = X.loc[safe_val, cols]
        res["real_donor_recall_by_budget"] = [float((model.predict_proba(attack_real(X.loc[mal_val, cols], order, k, donor))[:, 1] >= 0.5).mean()) for k in BUDGETS]
        res["defended_real_donor_recall_by_budget"] = [float((dmodel.predict_proba(attack_real(X.loc[mal_val, cols], order, k, donor))[:, 1] >= 0.5).mean()) for k in BUDGETS]
        out[colset_name][name] = res
        print(colset_name, name, "recall", [round(v, 3) for v in rec], "| defended", [round(v, 3) for v in res["defended_recall_by_budget"]],
              "| real-donor", [round(v, 3) for v in res["real_donor_recall_by_budget"]], "defended", [round(v, 3) for v in res["defended_real_donor_recall_by_budget"]],
              "| FAR", round(far, 4), "->", round(res["defended_clean_false_alarm_rate"], 4), flush=True)
save_json(out, "adversarial.json")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
colors = {"LogReg": "#2b7bba", "RandomForest": "#3a9e5f", "XGBoost": "#d1495b"}
labels = [str(b) if b != len(proc) else f"all ({b})" for b in BUDGETS]
for a, cs, title in ((ax[0], "all_columns", "All columns (incl. machine-wide)"), (ax[1], "process_only", "Process-level columns only")):
    for name in ("LogReg", "RandomForest", "XGBoost"):
        a.plot(range(len(BUDGETS)), out[cs][name]["real_donor_recall_by_budget"], "-o", color=colors[name], label=f"{name}, no defense")
    a.plot(range(len(BUDGETS)), out[cs]["XGBoost"]["defended_real_donor_recall_by_budget"], "--x", color="black", label="XGBoost + adversarial training")
    a.axhline(0.80, ls=":", color="gray"); a.set_xticks(range(len(BUDGETS))); a.set_xticklabels(labels)
    a.set_xlabel("Process columns copied from a real safe dump (k)"); a.set_title(title, fontsize=10)
ax[0].set_ylabel("Recall on new-family malware (Split B val)"); ax[0].set_ylim(-0.02, 1.02); ax[0].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.savefig("results/figures/fig5_adversarial.png", dpi=180); plt.close()
print("Done step 8")
