"""STEP 11 - Build CIC-MalMem-2022-style features from OUTSIDE memory images (external test).

Images: 9 public, already-infected Windows XP memory images used for teaching memory forensics
(Cridex from the Volatility memory-samples list; BlackEnergy 2, CoreFlood, Laqma, Prolaco, Sality,
SilentBanker, Tigger, Zeus from the Malware Analyst's Cookbook). We only READ these image files;
no malware is run.

Tool: Volatility 2.6.1 (needs Python 2.7) - the same plugin family CIC used (pslist, dlllist, handles,
ldrmodules, malfind, psxview, modules, svcscan, callbacks). Column rules follow VolMemLyzer
(CIC's open-source extractor) and the value ranges in the CIC CSV.

Usage:
  python step11_external_extract.py --images DIR --vol2 /path/to/volatility/vol.py --py2 /path/to/python2.7
Output: data/external/external_features.csv (one row per image) + raw plugin JSON in data/external/json/"""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

PLUGINS = ["pslist", "dlllist", "handles", "ldrmodules", "malfind", "psxview", "modules", "svcscan", "callbacks"]
# Which malware each image contains (from the image source) and our closest CIC "type" for reference.
IMAGE_INFO = {
    "cridex": ("Cridex (banking trojan / worm)", "Trojan"),
    "zeus": ("Zeus (banking trojan, spyware)", "Spyware"),
    "silentbanker": ("SilentBanker (banking trojan)", "Trojan"),
    "be2": ("BlackEnergy 2 (rootkit / DDoS trojan)", "Trojan"),
    "coreflood": ("CoreFlood (botnet trojan, spyware)", "Spyware"),
    "laqma": ("Laqma (trojan with rootkit)", "Trojan"),
    "prolaco": ("Prolaco (worm / trojan)", "Trojan"),
    "sality": ("Sality (file-infecting virus, injects code)", "Trojan"),
    "tigger": ("Tigger (data-stealing trojan with rootkit)", "Spyware"),
}


def run(cmd, timeout=1800):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def pick_profile(py2, vol, img):
    out = run([py2, vol, "-f", img, "imageinfo"]).stdout
    m = re.search(r"Suggested Profile\(s\)\s*:\s*([^\s,]+)", out)
    if not m:
        raise RuntimeError("no profile for " + img + "\n" + out[-500:])
    return m.group(1)


def plugin_rows(py2, vol, img, profile, plugin, outdir):
    path = os.path.join(outdir, plugin + ".json")
    if not os.path.exists(path):
        r = run([py2, vol, "-f", img, "--profile=" + profile, "--output=json", "--output-file=" + path, plugin])
        if not os.path.exists(path):
            raise RuntimeError(f"{plugin} failed on {img}: {r.stderr[-400:]}")
    d = json.load(open(path))
    return pd.DataFrame(d["rows"], columns=d["columns"])


def flag_value(flags, name):
    m = re.search(name + r":\s*(\d+)", str(flags))
    return int(m.group(1)) if m else 0


def features(t):
    """t = dict plugin -> DataFrame (Volatility 2 JSON output). Returns the 55 CIC columns."""
    f = {}
    ps = t["pslist"]
    f["pslist.nproc"] = len(ps)
    f["pslist.nppid"] = ps["PPID"].nunique()
    f["pslist.avg_threads"] = ps["Thds"].mean()
    f["pslist.nprocs64bit"] = int(ps["Wow64"].astype(int).sum())
    f["pslist.avg_handlers"] = ps["Hnds"].mean()

    dl = t["dlllist"]
    dl = dl[dl["Base"] != 0]                       # drop "Error reading PEB" rows
    f["dlllist.ndlls"] = len(dl)
    f["dlllist.avg_dlls_per_proc"] = len(dl) / max(dl["Pid"].nunique(), 1)

    h = t["handles"]
    f["handles.nhandles"] = len(h)
    f["handles.avg_handles_per_proc"] = len(h) / max(h["Pid"].nunique(), 1)
    for col, typ in [("nport", "Port"), ("nfile", "File"), ("nevent", "Event"), ("ndesktop", "Desktop"),
                     ("nkey", "Key"), ("nthread", "Thread"), ("ndirectory", "Directory"), ("nsemaphore", "Semaphore"),
                     ("ntimer", "Timer"), ("nsection", "Section"), ("nmutant", "Mutant")]:
        f["handles." + col] = int((h["Type"] == typ).sum())

    ld = t["ldrmodules"]
    n = max(len(ld), 1)
    for col, src in [("not_in_load", "InLoad"), ("not_in_init", "InInit"), ("not_in_mem", "InMem")]:
        k = int((ld[src].astype(str) == "False").sum())
        f["ldrmodules." + col] = k
        f["ldrmodules." + col + "_avg"] = k / n

    mf = t["malfind"]
    f["malfind.ninjections"] = len(mf)
    f["malfind.commitCharge"] = int(sum(flag_value(x, "CommitCharge") for x in mf["Flags"])) if len(mf) else 0
    f["malfind.protection"] = int(sum(flag_value(x, "Protection") for x in mf["Flags"])) if len(mf) else 0
    f["malfind.uniqueInjections"] = len(mf) / mf["Pid"].nunique() if len(mf) else 0

    px = t["psxview"]
    nproc = max(len(px), 1)
    for col, src in [("not_in_pslist", "pslist"), ("not_in_eprocess_pool", "psscan"), ("not_in_ethread_pool", "thrdproc"),
                     ("not_in_pspcid_list", "pspcid"), ("not_in_csrss_handles", "csrss"), ("not_in_session", "session"),
                     ("not_in_deskthrd", "deskthrd")]:
        k = int((px[src].astype(str) == "False").sum())
        f["psxview." + col] = k
        f["psxview." + col + "_false_avg"] = k / nproc

    f["modules.nmodules"] = len(t["modules"])

    sv = t["svcscan"]
    st = sv["ServiceType"].astype(str)
    f["svcscan.nservices"] = len(sv)
    f["svcscan.kernel_drivers"] = int((st == "SERVICE_KERNEL_DRIVER").sum())
    f["svcscan.fs_drivers"] = int((st == "SERVICE_FILE_SYSTEM_DRIVER").sum())
    f["svcscan.process_services"] = int(st.str.contains("SERVICE_WIN32_OWN_PROCESS").sum())
    f["svcscan.shared_process_services"] = int(st.str.contains("SERVICE_WIN32_SHARE_PROCESS").sum())
    f["svcscan.interactive_process_services"] = int(st.str.contains("SERVICE_INTERACTIVE_PROCESS").sum())
    f["svcscan.nactive"] = int((sv["State"].astype(str) == "SERVICE_RUNNING").sum())

    cb = t["callbacks"]
    f["callbacks.ncallbacks"] = len(cb)
    f["callbacks.nanonymous"] = int((cb["Module"].astype(str).str.upper() == "UNKNOWN").sum())
    f["callbacks.ngeneric"] = int(cb["Type"].astype(str).str.contains("Generic").sum())
    return f


def process_image(img, args):
    name = os.path.splitext(os.path.basename(img))[0]
    outdir = os.path.join("data/external/json", name)
    os.makedirs(outdir, exist_ok=True)
    prof_file = os.path.join(outdir, "profile.txt")
    if os.path.exists(prof_file):
        profile = open(prof_file).read().strip()
    else:
        profile = pick_profile(args.py2, args.vol2, img)
        open(prof_file, "w").write(profile)
    tables = {p: plugin_rows(args.py2, args.vol2, img, profile, p, outdir) for p in PLUGINS}
    row = {"image": name, "profile": profile, "malware": IMAGE_INFO.get(name, ("?", "?"))[0],
           "closest_cic_type": IMAGE_INFO.get(name, ("?", "?"))[1]}
    row.update(features(tables))
    print("done", name, profile, flush=True)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--vol2", required=True)
    ap.add_argument("--py2", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    imgs = sorted(os.path.join(args.images, f) for f in os.listdir(args.images) if f.endswith((".vmem", ".raw", ".mem", ".dmp")))
    with ThreadPoolExecutor(args.workers) as ex:
        rows = list(ex.map(lambda i: process_image(i, args), imgs))
    os.makedirs("data/external", exist_ok=True)
    pd.DataFrame(rows).to_csv("data/external/external_features.csv", index=False)
    print("saved data/external/external_features.csv", len(rows), "images")
