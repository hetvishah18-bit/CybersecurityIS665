"""STEP 7 - Generalization tests.
T1. Locked Split B TEST (Conti, TIBS, Reconyc + held-out safe dumps). Opened ONCE here, with the settings and
    cut-offs frozen in step 5. Models are trained on Split B train + validation.
T2. Hide a whole malware TYPE (train on two types, test on the third) - a bigger shift than a new family.
T3. Drop the machine-wide columns (services, kernel modules, callbacks) that look like lab side effects and
    re-run leave-one-family-out and the locked test with process-level columns only."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from helpers import *
from eval_tools import *

X = pd.read_pickle("data/processed/features.pkl")
info = pd.read_pickle("data/processed/labels.pkl")
splits = pd.read_csv("data/processed/splits.csv", index_col=0).loc[X.index]
mc = load_json("model_comparison.json")
best, cut = mc["best_params"], mc["threshold"]
MODELS = ["LogReg", "RandomForest", "XGBoost"]
proc_cols = process_level_columns(X.columns)
out = {"process_level_columns": proc_cols, "machine_level_columns": machine_level_columns(X.columns)}

fit_rows = splits.split_b.isin(["train", "val"])
test_rows = splits.split_b == "test"


def locked_test(cols, tag):
    res = {}
    yt = info.is_malware[test_rows].values
    for name in MODELS:
        m = make_model(name, best[name]).fit(X.loc[fit_rows, cols], info.is_malware[fit_rows])
        prob = m.predict_proba(X.loc[test_rows, cols])[:, 1]
        r = {"at_0.5": score_binary(yt, prob, 0.5), "at_tuned": score_binary(yt, prob, cut[name]),
             "range_95": bootstrap_binary(yt, prob, info.sample_id[test_rows].values, 0.5)}
        it = info[test_rows]
        r["recall_by_family"] = {f: float((prob[(it.family == f).values] >= 0.5).mean())
                                 for f in sorted(it.loc[it.is_malware == 1, "family"].unique())}
        # type naming on the never-seen test families
        mal_fit, mal_test = fit_rows & (info.is_malware == 1), test_rows & (info.is_malware == 1)
        labels = sorted(info.loc[info.is_malware == 1, "type"].unique()); code = {t: k for k, t in enumerate(labels)}
        tm = make_model(name, best[name] if name != "LogReg" else {}, n_classes=3).fit(X.loc[mal_fit, cols], info.type[mal_fit].map(code))
        tp = tm.predict(X.loc[mal_test, cols]).astype(int); ty = info.type[mal_test].map(code).values
        r["type_accuracy"] = float(accuracy_score(ty, tp)); r["type_macro_f1"] = float(f1_score(ty, tp, average="macro"))
        r["type_range_95"] = bootstrap_accuracy(ty, tp, info.sample_id[mal_test].values)
        res[name] = r
        print(tag, name, "recall %.4f FAR %.4f PR-AUC %.4f type %.3f" % (r["at_0.5"]["recall"], r["at_0.5"]["false_alarm_rate"],
                                                                        r["at_0.5"]["pr_auc"], r["type_accuracy"]), flush=True)
    return res


out["T1_locked_test_all_columns"] = locked_test(list(X.columns), "T1")

# T2: hide a whole type. Safe dumps: Split B train+val safe rows train, Split B test safe rows evaluate.
out["T2_hide_type"] = {}
safe_fit = fit_rows & (info.is_malware == 0)
safe_eval = test_rows & (info.is_malware == 0)
for hidden in ("Ransomware", "Spyware", "Trojan"):
    tr = safe_fit | ((info.is_malware == 1) & (info.type != hidden))
    ev = safe_eval | (info.type == hidden)
    out["T2_hide_type"][hidden] = {}
    for name in MODELS:
        m = make_model(name, best[name]).fit(X[tr], info.is_malware[tr])
        prob = m.predict_proba(X[ev])[:, 1]
        r = score_binary(info.is_malware[ev].values, prob, 0.5)
        r["range_95"] = bootstrap_binary(info.is_malware[ev].values, prob, info.sample_id[ev].values, 0.5)
        out["T2_hide_type"][hidden][name] = r
        print("T2 hide", hidden, name, "recall %.4f FAR %.4f" % (r["recall"], r["false_alarm_rate"]), flush=True)

# T3: process-level columns only
out["T3_process_only_lofo"] = {}
use = splits.split_b.isin(["train", "val"])
for name in MODELS:
    prob, fold, fams = lofo_predict(name, best[name], X.loc[use, proc_cols], info[use])
    iu = info[use]
    r = score_binary(iu.is_malware, prob, 0.5)
    r["range_95"] = bootstrap_binary(iu.is_malware.values, prob.values, iu.sample_id.values, 0.5)
    r["recall_by_family"] = {f: float((prob[iu.family == f] >= 0.5).mean()) for f in fams}
    out["T3_process_only_lofo"][name] = r
    print("T3 LOFO process-only", name, "recall %.4f FAR %.4f PR-AUC %.4f" % (r["recall"], r["false_alarm_rate"], r["pr_auc"]), flush=True)
out["T3_process_only_locked_test"] = locked_test(proc_cols, "T3-test")
save_json(out, "generalization.json")
print("Done step 7")
