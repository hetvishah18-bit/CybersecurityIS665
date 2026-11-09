"""STEP 12 - External test: score the 9 outside memory images (from step 11) with the FROZEN models.
Models are trained exactly as for the locked test (Split B train + validation, settings from step 5).
All 9 images are infected, so the measure is recall (how many are flagged) with an exact 95% range.
We also measure how different the images are from CIC-MalMem-2022 (columns outside the training range)."""
import numpy as np
import pandas as pd
from scipy.stats import beta
from helpers import *
from eval_tools import *

X = pd.read_pickle("data/processed/features.pkl")
info = pd.read_pickle("data/processed/labels.pkl")
splits = pd.read_csv("data/processed/splits.csv", index_col=0).loc[X.index]
best = load_json("model_comparison.json")["best_params"]
cut = load_json("model_comparison.json")["threshold"]
ext = pd.read_csv("data/external/external_features.csv")

raw_cols = [c for c in ext.columns if "." in c]
Xe, _ = add_ratio_features(ext[raw_cols].astype(float).copy())
Xe = Xe.reindex(columns=X.columns).fillna(0)
fit = splits.split_b.isin(["train", "val"])


def exact_range(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


out = {"n_images": len(ext), "images": ext[["image", "profile", "malware", "closest_cic_type"]].to_dict(orient="records")}
# how far outside the CIC data each image is
lo, hi = X[fit].min(), X[fit].max()
outside = ((Xe < lo) | (Xe > hi))
out["columns_outside_cic_range_per_image"] = dict(zip(ext.image, outside.sum(axis=1).astype(int)))
out["share_of_columns_outside_range"] = float(outside.values.mean())
comp = pd.DataFrame({"CIC_safe_median": X[fit & (info.is_malware == 0)].median(),
                     "CIC_malware_median": X[fit & (info.is_malware == 1)].median(),
                     "external_median": Xe.median()})
key = ["pslist.nproc", "dlllist.avg_dlls_per_proc", "handles.nhandles", "malfind.ninjections", "ldrmodules.not_in_load",
       "psxview.not_in_pslist", "svcscan.nservices", "svc_driver_frac", "modules.nmodules", "callbacks.ncallbacks"]
out["profile_compare"] = comp.loc[[k for k in key if k in comp.index]].round(3).to_dict(orient="index")

proc = process_level_columns(X.columns)
probs = pd.DataFrame({"image": ext.image})
out["results"] = {}
for colset, cols in (("all_columns", list(X.columns)), ("process_only", proc)):
    out["results"][colset] = {}
    for name in ("LogReg", "RandomForest", "XGBoost"):
        m = make_model(name, best[name]).fit(X.loc[fit, cols], info.is_malware[fit])
        p = m.predict_proba(Xe[cols])[:, 1]
        probs[f"{colset}:{name}"] = p
        k = int((p >= 0.5).sum())
        out["results"][colset][name] = {"flagged": k, "recall": k / len(p), "range_95": exact_range(k, len(p)),
                                        "flagged_at_tuned_cutoff": int((p >= cut[name]).sum()),
                                        "prob_by_image": dict(zip(ext.image, np.round(p, 4)))}
        print(f"{colset:12s} {name:12s} flagged {k}/{len(p)}  95% range {np.round(exact_range(k, len(p)), 3)}", flush=True)
probs.to_csv("results/external_scores.csv", index=False)
save_json(out, "external_test.json")
print(pd.Series(out["columns_outside_cic_range_per_image"]))
print(comp.loc[[k for k in key if k in comp.index]].round(2))
