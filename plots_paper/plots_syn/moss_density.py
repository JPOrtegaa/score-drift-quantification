import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, r"C:\2Mestrado\score-drift-quantification")
from methods.quantifiers_utils import MoSS

OUT = sys.argv[1]
POS, NEG = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

np.random.seed(0)
ms = [0.05, 0.1, 0.25, 0.5, 0.75, 0.95]
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
for ax, m in zip(axes.flat, ms):
    s = MoSS(4000, 0.5, m)
    df = pd.DataFrame({"score": s[:, 0], "Class": np.where(s[:, 1] == 1, "Positive", "Negative")})
    sns.kdeplot(data=df, x="score", hue="Class", hue_order=["Positive", "Negative"],
                palette=[POS, NEG], fill=True, alpha=0.25, linewidth=2, cut=0,
                common_norm=False, clip=(0, 1), ax=ax, legend=(m == ms[0]))
    ax.set_title(f"m = {m}", color=TEXT, fontsize=12, loc="left")
    ax.set_xlim(0, 1)
    ax.set_xlabel("score", color=TEXT2)
    ax.set_ylabel("density", color=TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
leg = axes.flat[0].get_legend()
leg.set_title(None); leg.set_frame_on(False)
fig.suptitle("MoSS score distributions by overlap m  (n = 4000, α = 0.5; positives = U^m, negatives = 1 − U^m)",
             color=TEXT, fontsize=13, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT, dpi=130)
print("saved", OUT)
