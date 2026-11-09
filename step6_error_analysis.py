"""STEP 6 - Error analysis + 'what does the data really show?' checks.
Uses the leave-one-family-out predictions saved by step 5 (every row scored by a model that never saw its family).
A. Missed malware (false negatives) and false alarms (false positives): which families, and how do their
   columns compare with typical safe and typical caught malware?
B. Evidence check for the 'fileless' wording: how many malware dumps show injected-code signs outside the safe range?
C. Lab-artifact check: how often do the machine-wide columns alone separate the classes?"""
import numpy as np
import pandas as pd
from helpers import *

raw = load_data()
X = pd.read_pickle("data/processed/features.pkl")
raw = raw.loc[X.index]
info = pd.read_pickle("data/processed/labels.pkl")
out = {}

KEY = ["malfind.ninjections", "malfind.commitCharge", "ldrmodules.not_in_load", "psxview.not_in_pslist",
       "pslist.nproc", "dlllist.avg_dlls_per_proc", "handles.nhandles", "svcscan.nservices",
       "svcscan.kernel_drivers", "callbacks.ncallbacks"]

for name in ("LogReg", "RandomForest", "XGBoost"):
    d = pd.read_pickle(f"data/processed/lofo_{name}.pkl")
    pred = d.prob >= 0.5
    fn = d[(d.is_malware == 1) & ~pred]
    fp = d[(d.is_malware == 0) & pred]
    caught = d[(d.is_malware == 1) & pred]
    safe_ok = d[(d.is_malware == 0) & ~pred]
    r = {"n_fn": len(fn), "n_fp": len(fp),
         "fn_by_family": fn.family.value_counts().to_dict(),
         "fn_samples": int(fn.sample_id.nunique()),
         "fn_prob_median": float(fn.prob.median()) if len(fn) else None,
         "fp_prob_median": float(fp.prob.median()) if len(fp) else None}
    # column profile (medians) of each group, using the ORIGINAL numbers so they are easy to read
    prof = pd.DataFrame({g: raw.loc[rows.index, KEY].median() for g, rows in
                         (("missed_malware", fn), ("caught_malware", caught), ("false_alarm_safe", fp), ("normal_safe", safe_ok))})
    r["profile_median"] = prof.round(2).to_dict()
    # share of missed malware that looks 'safe' on the machine-wide service count
    r["fn_share_nservices_like_safe"] = float((raw.loc[fn.index, "svcscan.nservices"] >= 393).mean()) if len(fn) else None
    r["caught_share_nservices_like_safe"] = float((raw.loc[caught.index, "svcscan.nservices"] >= 393).mean())
    r["fp_share_nservices_like_malware"] = float((raw.loc[fp.index, "svcscan.nservices"] <= 390).mean()) if len(fp) else None
    out[name] = r
    print(name, "FN", len(fn), fn.family.value_counts().head(5).to_dict(), "FP", len(fp))

# B. Injected-code evidence (the 'fileless' question)
safe = info.is_malware == 0
inj_p99 = raw.loc[safe, "malfind.ninjections"].quantile(0.99)
cc_max = raw.loc[safe, "malfind.commitCharge"].max()
hidden_p99 = raw.loc[safe, "psxview.not_in_pslist"].quantile(0.99)
flags = pd.DataFrame({
    "injections_above_safe_p99": raw["malfind.ninjections"] > inj_p99,
    "commit_above_safe_max": raw["malfind.commitCharge"] > cc_max,
    "hidden_procs_above_safe_p99": raw["psxview.not_in_pslist"] > hidden_p99})
flags["any_strong_in_memory_sign"] = flags.any(axis=1)
by_type = flags.groupby(info.type).mean().round(4)
out["in_memory_evidence"] = {"thresholds": {"injections_safe_p99": float(inj_p99), "commit_safe_max": float(cc_max),
                                            "hidden_safe_p99": float(hidden_p99)},
                             "share_by_type": by_type.to_dict(orient="index"),
                             "median_injections_by_type": raw.groupby(info.type)["malfind.ninjections"].median().to_dict(),
                             "median_not_in_load_by_type": raw.groupby(info.type)["ldrmodules.not_in_load"].median().to_dict()}
print(by_type)

# C. Lab artifact: one machine-wide column alone
ns = raw["svcscan.nservices"]
out["lab_artifact"] = {"nservices_mode_safe": int(ns[safe].mode()[0]), "nservices_mode_malware": int(ns[~safe].mode()[0]),
                       "share_safe_at_mode": float((ns[safe] == ns[safe].mode()[0]).mean()),
                       "share_malware_at_mode": float((ns[~safe] == ns[~safe].mode()[0]).mean()),
                       "rule_accuracy_nservices_ge_393_is_safe": float(((ns >= 393) == safe).mean())}
print(out["lab_artifact"])
save_json(out, "error_analysis.json")
