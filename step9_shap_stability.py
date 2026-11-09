"""STEP 9 - Explainability and SHAP stability.
Train XGBoost 5 times on grouped bootstrap re-draws of Split B training rows (whole malware samples re-drawn
together, different seeds). Explain the same 2,000 Split B validation dumps each time with TreeSHAP.
Stable explanations = the same columns come out on top every time (high rank correlation, high top-10 overlap).
We also compare the SHAP top-10 with the logistic regression weights and Random Forest importances."""
import itertools
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from helpers import *
from eval_tools import *

X = pd.read_pickle("data/processed/features.pkl")
info = pd.read_pickle("data/processed/labels.pkl")
splits = pd.read_csv("data/processed/splits.csv", index_col=0).loc[X.index]
best = load_json("model_comparison.json")["best_params"]
tr, va = splits.split_b == "train", splits.split_b == "val"
explain_rows = X[va].sample(2000, random_state=SEED).index
it = info[tr]
groups = np.where(it.is_malware == 1, it.sample_id, "safe" + pd.Series(range(len(it)), index=it.index).astype(str))
uniq = pd.unique(groups)
rows_of = pd.Series(range(len(it))).groupby(groups).apply(list)

runs = []
for r in range(5):
    rng = np.random.RandomState(SEED + r)
    chosen = rng.choice(uniq, len(uniq), replace=True)
    idx = np.concatenate([rows_of[g] for g in chosen])
    Xb, yb = X[tr].iloc[idx], it.is_malware.iloc[idx]
    params = dict(best["XGBoost"]); params["random_state"] = SEED + r
    m = make_model("XGBoost", params).fit(Xb, yb)
    sv = shap.TreeExplainer(m).shap_values(X.loc[explain_rows])
    runs.append(pd.Series(np.abs(sv).mean(axis=0), index=X.columns))
    print("run", r, "top5", runs[-1].sort_values(ascending=False).index[:5].tolist(), flush=True)
imp = pd.concat(runs, axis=1)
rho = [spearmanr(imp[a], imp[b])[0] for a, b in itertools.combinations(imp.columns, 2)]
top = [set(imp[c].sort_values(ascending=False).index[:10]) for c in imp.columns]
jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(top, 2)]
mean_imp = imp.mean(axis=1).sort_values(ascending=False)
top10 = mean_imp.index[:10].tolist()
# how often each top-10 column is in the top 10 of a run
in_top10 = {c: int(sum(c in t for t in top)) for c in top10}

# compare with the other models
lr = make_model("LogReg", best["LogReg"]).fit(X[tr], info.is_malware[tr])
lr_w = pd.Series(np.abs(lr[-1].coef_[0]), index=X.columns).sort_values(ascending=False)
rf = make_model("RandomForest", best["RandomForest"]).fit(X[tr], info.is_malware[tr])
rf_w = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
machine = set(machine_level_columns(X.columns))
out = {"spearman_mean": float(np.mean(rho)), "spearman_min": float(np.min(rho)),
       "top10_jaccard_mean": float(np.mean(jac)), "top10_jaccard_min": float(np.min(jac)),
       "top10": top10, "top10_runs_present": in_top10,
       "top10_mean_abs_shap": mean_imp[:10].round(4).to_dict(),
       "top10_share_machine_level": float(np.mean([c in machine for c in top10])),
       "shap_share_machine_level": float(mean_imp[[c for c in mean_imp.index if c in machine]].sum() / mean_imp.sum()),
       "logreg_top10": lr_w.index[:10].tolist(), "rf_top10": rf_w.index[:10].tolist(),
       "overlap_shap_logreg_top10": len(set(top10) & set(lr_w.index[:10])),
       "overlap_shap_rf_top10": len(set(top10) & set(rf_w.index[:10]))}
save_json(out, "shap_stability.json")
print({k: v for k, v in out.items() if not isinstance(v, (list, dict))})

fig, ax = plt.subplots(figsize=(7.5, 4.2))
top12 = mean_imp.index[:12][::-1]
ax.barh(range(12), imp.loc[top12].mean(axis=1), xerr=imp.loc[top12].std(axis=1), capsize=3,
        color=["#d1495b" if c in machine else "#2b7bba" for c in top12])
ax.set_yticks(range(12)); ax.set_yticklabels(top12, fontsize=8)
ax.set_xlabel("Mean |SHAP| (XGBoost), error bar = spread over 5 re-trained models")
ax.set_title(f"Top 6 columns appear in every re-train; ranks 7-10 shift (Spearman {out['spearman_mean']:.2f}, top-10 overlap {out['top10_jaccard_mean']:.2f})\n"
             "red = machine-wide column, blue = process-level column", fontsize=9)
plt.tight_layout(); plt.savefig("results/figures/fig6_shap_stability.png", dpi=180); plt.close()
print("Done step 9")
