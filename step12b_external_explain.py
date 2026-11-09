"""STEP 12b - WHY were the external images flagged? TreeSHAP on the frozen XGBoost for the 9 outside images.
If the push toward 'malware' comes from columns that are simply out of the CIC range (fewer services,
handles, processes - Windows XP vs Windows 10), the flags are not evidence of real detection."""
import numpy as np, pandas as pd, shap
from helpers import *
from eval_tools import *
X = pd.read_pickle("data/processed/features.pkl"); info = pd.read_pickle("data/processed/labels.pkl")
splits = pd.read_csv("data/processed/splits.csv", index_col=0).loc[X.index]
best = load_json("model_comparison.json")["best_params"]
ext = pd.read_csv("data/external/external_features.csv")
Xe, _ = add_ratio_features(ext[[c for c in ext.columns if "." in c]].astype(float).copy()); Xe = Xe.reindex(columns=X.columns).fillna(0)
fit = splits.split_b.isin(["train", "val"])
lo, hi = X[fit].min(), X[fit].max()
outside = (Xe < lo) | (Xe > hi)
out = {}
for colset, cols in (("all_columns", list(X.columns)), ("process_only", process_level_columns(X.columns))):
    m = make_model("XGBoost", best["XGBoost"]).fit(X.loc[fit, cols], info.is_malware[fit])
    sv = pd.DataFrame(shap.TreeExplainer(m).shap_values(Xe[cols]), columns=cols)
    pos = sv.clip(lower=0)                       # pushes toward 'malware'
    share_out = float((pos * outside[cols].values).sum().sum() / pos.sum().sum())
    malfind_cols = [c for c in cols if c.startswith("malfind") or c == "inj_per_proc"]
    share_mal = float(pos[malfind_cols].sum().sum() / pos.sum().sum()) if malfind_cols else 0.0
    top = pos.mean().sort_values(ascending=False).head(6)
    out[colset] = {"share_of_malware_push_from_out_of_range_columns": share_out,
                   "share_of_malware_push_from_injected_code_columns": share_mal,
                   "top_columns_pushing_to_malware": {k: round(float(v), 3) for k, v in top.items()},
                   "top_columns_outside_range": {k: bool(outside[k].mean() > 0.5) for k in top.index}}
    print(colset, round(share_out, 3), round(share_mal, 3), out[colset]["top_columns_outside_range"])
save_json(out, "external_explain.json")
