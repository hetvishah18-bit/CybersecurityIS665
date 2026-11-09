"""STEP 10 - Error-analysis figure: (left) XGBoost type confusion matrix for new samples of known families;
(right) the machine-wide service count for missed malware, false alarms, caught malware and normal safe dumps."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from helpers import *

mc = load_json("model_comparison.json")
cm = np.array(mc["type_confusion_new_samples"]["XGBoost"]); labels = mc["type_labels"]
raw = load_data()
d = pd.read_pickle("data/processed/lofo_XGBoost.pkl")
ns = raw.loc[d.index, "svcscan.nservices"].clip(lower=384)   # 384 = "384 or fewer"
pred = d.prob >= 0.5
groups = {"Normal safe": (d.is_malware == 0) & ~pred, "False alarm (safe)": (d.is_malware == 0) & pred,
          "Caught malware": (d.is_malware == 1) & pred, "Missed malware": (d.is_malware == 1) & ~pred}

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
pct = cm / cm.sum(axis=1, keepdims=True)
ax[0].imshow(pct, cmap="Blues", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax[0].text(j, i, f"{pct[i, j]:.0%}\n({cm[i, j]:,})", ha="center", va="center", fontsize=8,
                   color="white" if pct[i, j] > 0.6 else "black")
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(labels); ax[0].set_yticks(range(3)); ax[0].set_yticklabels(labels)
ax[0].set_xlabel("Predicted type"); ax[0].set_ylabel("True type")
ax[0].set_title("XGBoost type confusion\n(new samples of known families, 5-fold grouped)", fontsize=10)
vals = sorted(ns.unique())
w = 0.2
for k, (g, mask) in enumerate(groups.items()):
    share = ns[mask].value_counts(normalize=True).reindex(vals, fill_value=0)
    ax[1].bar(np.arange(len(vals)) + (k - 1.5) * w, share.values, w, label=f"{g} (n={int(mask.sum()):,})")
ax[1].set_xticks(range(len(vals))); ax[1].set_xticklabels(["<=384"] + [str(v) for v in vals[1:]], fontsize=8)
ax[1].set_xlabel("svcscan.nservices (Windows services in the dump)"); ax[1].set_ylabel("Share of group")
ax[1].set_title("Errors follow the machine-wide service count\n(XGBoost, leave-one-family-out)", fontsize=10)
ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("results/figures/fig4_error_analysis.png", dpi=180); plt.close()
pd.set_option("display.width", 200); print(pd.crosstab(ns, pd.Series(np.select(list(groups.values()), list(groups.keys()), default="?"), index=d.index)))
