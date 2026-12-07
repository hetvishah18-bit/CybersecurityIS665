"""STEP 15 - EDA figure for the final report: (left) how many dumps each malware sample has - why the splits keep
a sample's dumps together; (right) share of dumps with injected-code / hiding signs beyond the safe range, by type."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from helpers import *

info = pd.read_pickle("data/processed/labels.pkl")
ea = load_json("error_analysis.json")["in_memory_evidence"]
per_sample = info[info.is_malware == 1].groupby("sample_id").size()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
counts = per_sample.value_counts().sort_index()
ax[0].bar(counts.index, counts.values, color="#2b7bba")
ax[0].set_xlabel("Memory dumps per malware sample"); ax[0].set_ylabel("Malware samples")
ax[0].set_title(f"{len(per_sample):,} samples, median {int(per_sample.median())} dumps each\n"
                "-> random splits put the same sample in train and test", fontsize=9.5)
order = ["Benign", "Ransomware", "Spyware", "Trojan"]
share = [ea["share_by_type"][t]["any_strong_in_memory_sign"] * 100 for t in order]
bars = ax[1].bar(order, share, color=["#2b7bba", "#d1495b", "#edae49", "#66a182"])
for b, v in zip(bars, share):
    ax[1].text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9)
ax[1].set_ylabel("% of dumps"); ax[1].set_ylim(0, 22)
ax[1].set_title("Dumps with injected-code or hiding signs\nbeyond the safe range (malfind / psxview)", fontsize=9.5)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("results/figures/fig9_eda_groups_and_signals.png", dpi=180); plt.close()
print(per_sample.describe(), share)
