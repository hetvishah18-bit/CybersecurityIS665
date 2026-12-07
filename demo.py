"""LIVE DEMO - memory-dump malware detector as an analyst would see it.

  python demo.py --prepare      # once, after run_all.py: trains and saves the demo models (~1 minute)
  python demo.py                # interactive menu
  python demo.py --case 1       # run one scenario (1-6); add --auto to skip the analyst prompt
  python demo.py --all --auto   # run every scenario without prompts (backup / rehearsal)

Scenarios (all use dumps the deciding model never saw in training):
  1 Caught ransomware   - Conti dump from the locked test families
  2 Normal safe dump    - held-out safe dump
  3 False alarm         - safe dump with the infected lab machine's service count (leave-one-family-out model)
  4 Missed malware      - Trojan-Reconyc dump from the locked test that looks like a safe machine
  5 Mimicry attack      - scenario 1's dump with its top-5 process columns copied from a real safe dump:
                          plain process-only model vs the hardened OR-ensemble
  6 External image      - Zeus, Windows XP memory image (external test): alert + drift warning
Every alert is written to results/demo_alert_log.csv with the analyst's verdict (feedback loop)."""
import argparse
import csv
import datetime as dt
import os
import pickle
import sys
import numpy as np
import pandas as pd
from helpers import *
from eval_tools import *

MODEL_FILE = "results/demo_models.pkl"
LOG = "results/demo_alert_log.csv"
STABLE6 = ["svc_driver_frac", "pslist.avg_handlers", "svcscan.nservices", "dlllist.avg_dlls_per_proc",
           "handles_key_frac", "handles.nevent"]
USE_COLOR = sys.stdout.isatty() and os.name != "nt" or os.environ.get("FORCE_COLOR")
def c(text, code): return f"\033[{code}m{text}\033[0m" if USE_COLOR else text
RED, GREEN, YELLOW, BOLD, DIM = "1;31", "1;32", "1;33", "1", "2"


# ------------------------------------------------------------------ prepare
def prepare():
    from sklearn.inspection import permutation_importance
    X = pd.read_pickle("data/processed/features.pkl")
    info = pd.read_pickle("data/processed/labels.pkl")
    splits = pd.read_csv("data/processed/splits.csv", index_col=0).loc[X.index]
    best = load_json("model_comparison.json")["best_params"]
    fit, test = splits.split_b.isin(["train", "val"]), splits.split_b == "test"
    proc = process_level_columns(X.columns)
    print("Training main XGBoost (all columns) ...")
    main = make_model("XGBoost", best["XGBoost"]).fit(X[fit], info.is_malware[fit])
    labels = sorted(info.loc[info.is_malware == 1, "type"].unique()); code = {t: k for k, t in enumerate(labels)}
    mf = fit & (info.is_malware == 1)
    typ = make_model("XGBoost", best["XGBoost"], n_classes=3).fit(X[mf], info.type[mf].map(code))

    print("Training adversarially trained models (process-only + all columns) ...")
    safe_med = X.loc[fit & (info.is_malware == 0), proc].median()
    plain_proc = make_model("XGBoost", best["XGBoost"]).fit(X.loc[fit, proc], info.is_malware[fit])
    sample = X[fit].sample(4000, random_state=SEED).index
    imp = permutation_importance(plain_proc, X.loc[sample, proc], info.is_malware[sample], n_repeats=3,
                                 random_state=SEED, scoring="average_precision")
    order = list(pd.Series(imp.importances_mean, index=proc).sort_values(ascending=False).index)
    rng = np.random.RandomState(SEED)

    def adv(cols):
        Xt, yt = X.loc[fit, cols], info.is_malware[fit]
        m = Xt[yt == 1].copy(); vals = m.values.copy()
        for j, k in enumerate(rng.randint(1, len(order) + 1, len(m))):
            idx = [Xt.columns.get_loc(cc) for cc in order[:k]]
            vals[j, idx] = safe_med[order[:k]].values
        Xa = pd.concat([Xt.reset_index(drop=True), pd.DataFrame(vals, columns=cols)], ignore_index=True)
        return make_model("XGBoost", best["XGBoost"]).fit(Xa, np.r_[yt.values, np.ones(len(m), int)])
    adv_all, adv_proc = adv(list(X.columns)), adv(proc)

    # pick the demo dumps
    p_test = pd.Series(main.predict_proba(X[test])[:, 1], index=X.index[test])
    it = info[test]
    conti = it[(it.family == "Ransomware-Conti")].index
    case1 = p_test[conti].sort_values(ascending=False).index[len(conti) // 2]     # a typical caught Conti dump
    safe_t = it[it.is_malware == 0].index
    case2 = p_test[safe_t].sort_values().index[len(safe_t) // 2]
    missed = it[(it.is_malware == 1)].index[(p_test[it[it.is_malware == 1].index] < 0.5).values]
    case4 = missed[0]
    # false alarm: a safe dump flagged in leave-one-family-out; rebuild that fold's model
    lofo = pd.read_pickle("data/processed/lofo_XGBoost.pkl")
    fp_rows = lofo[(lofo.is_malware == 0) & (lofo.prob >= 0.5)].index
    case3 = fp_rows[0]
    use = splits.split_b.isin(["train", "val"])
    fold, fams = family_folds(info[use])
    f3 = fold[case3]
    fold_model = make_model("XGBoost", best["XGBoost"]).fit(X[use][fold != f3], info.is_malware[use][fold != f3])
    donor = X.loc[test & (info.is_malware == 0)].iloc[7]          # a real held-out safe dump for the attack
    ext = pd.read_csv("data/external/external_features.csv")
    Xe, _ = add_ratio_features(ext[[cc for cc in ext.columns if "." in cc]].astype(float).copy())
    Xe = Xe.reindex(columns=X.columns).fillna(0); Xe.index = ext.image

    bundle = dict(main=main, typ=typ, labels=labels, adv_all=adv_all, adv_proc=adv_proc, plain_proc=plain_proc,
                  proc=proc, order=order, fold_model=fold_model,
                  rows={1: X.loc[case1], 2: X.loc[case2], 3: X.loc[case3], 4: X.loc[case4], 6: Xe.loc["zeus"]},
                  meta={1: info.loc[case1].to_dict(), 2: info.loc[case2].to_dict(), 3: info.loc[case3].to_dict(),
                        4: info.loc[case4].to_dict(), 6: {"family": "Zeus (external Windows XP image)", "is_malware": 1}},
                  donor=donor, safe_median=X.loc[fit & (info.is_malware == 0)].median(),
                  malware_median=X.loc[fit & (info.is_malware == 1)].median(),
                  lo=X[fit].min(), hi=X[fit].max())
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(bundle, f)
    print("Saved", MODEL_FILE)


# ------------------------------------------------------------------ alert card
def explain(model, row):
    import shap
    sv = shap.TreeExplainer(model).shap_values(row.to_frame().T)[0]
    return pd.Series(sv, index=row.index)


def input_check(B, row):
    out = [cc for cc in row.index if row[cc] < B["lo"][cc] or row[cc] > B["hi"][cc]]
    return out


def card(B, row, title, model=None, truth=None, note=None):
    model = model or B["main"]
    p = float(model.predict_proba(row.to_frame().T)[:, 1][0])
    alert = p >= 0.5
    print("\n" + "=" * 74)
    print(c(f" {title}", BOLD))
    print("=" * 74)
    drift = input_check(B, row)
    if drift:
        print(c(f" INPUT CHECK: {len(drift)} of {len(row)} columns outside the training range -> DRIFT WARNING", YELLOW))
        print(c("   " + ", ".join(drift[:6]) + (" ..." if len(drift) > 6 else ""), DIM))
    else:
        print(c(" INPUT CHECK: all 46 columns inside the training range", DIM))
    verdict = c(f"ALERT  malware probability {p:.4f}", RED) if alert else c(f"no alert  malware probability {p:.4f}", GREEN)
    print(f" VERDICT    : {verdict}   (alert cut-off 0.50)")
    if alert:
        tp = B["typ"].predict_proba(row.to_frame().T)[0]
        ranked = sorted(zip(B["labels"], tp), key=lambda t: -t[1])
        print(" TYPE GUESS : " + ", ".join(f"{l} {v:.0%}" for l, v in ranked) + c("   (suggestion only, 62% accurate on new families)", DIM))
    sv = explain(model, row)
    print(" WHY (6 stable SHAP columns)        value    safe typical  infected typical  push")
    for col in STABLE6:
        if col in row.index:
            arrow = c("-> malware", RED) if sv[col] > 0 else c("-> safe", GREEN)
            print(f"   {col:30s} {row[col]:9.3f}  {B['safe_median'][col]:12.3f}  {B['malware_median'][col]:14.3f}   {arrow}")
    machine = sum(abs(sv[cc]) for cc in sv.index if cc in set(machine_level_columns(sv.index)))
    share = machine / max(sum(abs(sv)), 1e-9)
    print(f" Machine-wide columns carry {share:.0%} of this explanation", end="")
    print(c("  -> compare with the host's own clean baseline before acting" if share > 0.5 else "", YELLOW))
    if alert:
        print(c(" ACTION     : open Tier-1 ticket; analyst checks host (EDR, process list, malfind) before any isolation", BOLD))
    if truth is not None:
        print(c(f" GROUND TRUTH (for the demo only): {truth}", DIM))
    if note:
        print(c(" NOTE: " + note, DIM))
    return p, alert


def log_feedback(case, p, alert, truth_is_malware, auto):
    if not alert:
        return
    if auto:
        verdict = "malware" if truth_is_malware else "safe"
        print(f" ANALYST VERDICT (auto): {verdict}")
    else:
        ans = input(" ANALYST: confirm malware? [y/n] ").strip().lower()
        verdict = "malware" if ans.startswith("y") else "safe"
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "case", "score", "analyst_verdict"])
        w.writerow([dt.datetime.now().isoformat(timespec="seconds"), case, round(p, 4), verdict])
    df = pd.read_csv(LOG)
    fa = (df.analyst_verdict == "safe").mean()
    print(c(f" FEEDBACK LOG: {len(df)} alert(s) reviewed, {fa:.0%} closed as false alarm "
            f"(weekly review trigger: confirmed false alarm rate > 0.5% of scanned hosts)", DIM))


# ------------------------------------------------------------------ scenarios
def run(B, case, auto):
    m = B["meta"].get(case, {})
    if case == 1:
        p, a = card(B, B["rows"][1], "1. Endpoint dump - locked test family (never seen in training)",
                    truth=f"{m['family']} (malware)")
        log_feedback(1, p, a, True, auto)
    elif case == 2:
        p, a = card(B, B["rows"][2], "2. Endpoint dump - held-out safe machine", truth="safe")
        log_feedback(2, p, a, False, auto)
    elif case == 3:
        row = B["rows"][3]
        p, a = card(B, row, "3. FALSE ALARM - safe dump, model trained without this fold",
                    model=B["fold_model"], truth="safe",
                    note=f"this safe dump has {row['svcscan.nservices']:.0f} services = the infected lab machine's value (389)")
        log_feedback(3, p, a, False, auto)
    elif case == 4:
        row = B["rows"][4]
        card(B, row, "4. MISSED MALWARE - locked test dump", truth=f"{m['family']} (malware)",
             note="looks like the safe machine on the stable columns; a lower cut-off would not catch it")
    elif case == 5:
        row = B["rows"][1].copy()
        cols = B["order"][:5]
        row[cols] = B["donor"][cols].values
        print("\n" + "=" * 74)
        print(c(" 5. MIMICRY ATTACK - scenario 1's malware copies 5 process columns from a real safe dump", BOLD))
        print("=" * 74)
        print(c("   copied: " + ", ".join(cols), DIM))
        pp = B["plain_proc"].predict_proba(row[B["proc"]].to_frame().T)[0, 1]
        pa = B["adv_all"].predict_proba(row.to_frame().T)[0, 1]
        pq = B["adv_proc"].predict_proba(row[B["proc"]].to_frame().T)[0, 1]
        pr = lambda x: c(f"{x:.4f} ALERT", RED) if x >= 0.5 else c(f"{x:.4f} missed", GREEN)
        print(f" plain process-only model (no defense)      : {pr(pp)}")
        print(f" adversarially trained, all columns         : {pr(pa)}")
        print(f" adversarially trained, process-only        : {pr(pq)}")
        ens = (pa >= 0.5) or (pq >= 0.5)
        print(c(f" HARDENED OR-ENSEMBLE -> {'ALERT' if ens else 'missed'}", RED if ens else GREEN))
        print(c(" Report: undefended process-only recall falls to 0.28 at k=5; the ensemble keeps 1.00 up to k=10,"
                " 0.957 when all 35 columns are copied.", DIM))
    elif case == 6:
        p, a = card(B, B["rows"][6], "6. EXTERNAL IMAGE - Zeus, Windows XP memory dump (outside CIC)",
                    truth="Zeus (malware)",
                    note="alert is right, but driven by XP-vs-Windows-10 differences: low trust, verify on the host")
        log_feedback(6, p, a, True, auto)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--case", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--auto", action="store_true")
    a = ap.parse_args()
    if a.prepare:
        prepare(); return
    if not os.path.exists(MODEL_FILE):
        sys.exit("Run `python demo.py --prepare` first (after `python run_all.py`).")
    with open(MODEL_FILE, "rb") as f:
        B = pickle.load(f)
    if a.case:
        run(B, a.case, a.auto); return
    if a.all:
        for k in range(1, 7):
            run(B, k, a.auto)
        return
    while True:
        print("\nRAM Defenders - memory-dump detector demo")
        print(" 1 caught ransomware  2 safe dump  3 false alarm  4 missed malware  5 mimicry attack  6 external XP image  q quit")
        k = input("choose: ").strip().lower()
        if k == "q":
            break
        if k.isdigit() and 1 <= int(k) <= 6:
            run(B, int(k), a.auto)


if __name__ == "__main__":
    main()
