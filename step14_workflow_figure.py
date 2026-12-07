"""STEP 14 - Monitoring, feedback and response workflow diagram for the final report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(11, 5.2))
ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
BLUE, GREEN, RED, GRAY, AMBER = "#dbe8f5", "#dcefe2", "#f6dada", "#ececec", "#fbedd0"


def box(x, y, w, h, text, color, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12", fc=color, ec="#555", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2, weight="bold" if bold else "normal", wrap=True)


def arrow(x1, y1, x2, y2, text="", dashed=False):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.1, ls="--" if dashed else "-"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=7.2, color="#333")


# main path (top row)
box(0.1, 3.7, 1.7, 1.0, "Endpoint agent\ncollects memory\nfeatures (no raw dump)", BLUE)
box(2.2, 3.7, 1.7, 1.0, "Input checks\nschema, ranges,\ndrift (PSI)", GRAY)
box(4.3, 3.7, 1.7, 1.0, "Scoring\nXGBoost (all cols) OR\nprocess-only model", BLUE, bold=True)
box(6.4, 3.7, 1.9, 1.0, "Alert if score >= 0.5\nticket + top SHAP\ncolumns + type guess", AMBER)
box(8.7, 3.7, 2.2, 1.0, "Tier-1 SOC analyst\nchecks host (EDR,\nprocess list)", GREEN)
arrow(1.8, 4.2, 2.2, 4.2); arrow(3.9, 4.2, 4.3, 4.2); arrow(6.0, 4.2, 6.4, 4.2); arrow(8.3, 4.2, 8.7, 4.2)

# decisions (middle row)
box(8.7, 2.1, 2.2, 1.0, "Confirmed malware:\nisolate host, type\nplaybook, escalate to IR", RED, bold=True)
box(6.4, 2.1, 1.9, 1.0, "False alarm:\nclose ticket,\nlabel = safe", GRAY)
arrow(9.8, 3.7, 9.8, 3.1, "confirmed"); arrow(8.8, 3.7, 7.6, 3.1, "not malware")

# monitoring and feedback (bottom row)
box(2.2, 0.3, 1.7, 1.0, "Drift alarm:\nPSI > 0.2 or unseen\nservice count", GRAY)
box(4.3, 0.3, 2.2, 1.0, "Label store\nanalyst verdicts +\nIR findings", GREEN)
box(6.9, 0.3, 2.0, 1.0, "Weekly review\nFAR > 0.5% or any\nmissed incident", AMBER)
box(9.2, 0.3, 1.7, 1.0, "Retrain, check on\nheld-out families,\nredeploy to Scoring", BLUE)
arrow(7.35, 2.1, 5.4, 1.3, dashed=True); arrow(9.8, 2.1, 6.0, 1.3, dashed=True)
arrow(6.5, 0.8, 6.9, 0.8); arrow(8.9, 0.8, 9.2, 0.8)
arrow(3.05, 3.7, 3.05, 1.3, "drift", dashed=True); arrow(3.9, 0.8, 4.3, 0.8)
ax.text(0.1, 2.6, "No automatic blocking:\na person confirms every\nalert before isolation.", fontsize=8, style="italic", color="#7a1f1f")
plt.tight_layout(); plt.savefig("results/figures/fig8_workflow.png", dpi=180); plt.close()
print("saved fig8_workflow.png")
