import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SP = sys.argv[1]
PAIRS = {  # Syn name -> classic name
    "HDySyn": "HDy", "DySyn-TS": "DyS-TS", "MSSyn-TS": "MS", "MS2Syn-TS": "MS2",
    "SMMSyn-TS": "SMM", "MAXSyn-TS": "MAX", "ACCSyn-TS": "ACC", "XSyn-TS": "X",
    "PACCSyn-TS": "PACC", "T50Syn-TS": "T50",
}
df = pd.read_csv(r"C:\2Mestrado\score-drift-quantification\results_paper\results_syn_t50.csv",
                 usecols=["MFtr", "MFte", "AE", "Qnt"])
g = df.groupby(["Qnt", "MFtr", "MFte"]).AE.agg(["mean", "std", "count"]).reset_index()
rows = []
for syn, cls in PAIRS.items():
    a = g[g.Qnt == cls].set_index(["MFtr", "MFte"])
    b = g[g.Qnt == syn].set_index(["MFtr", "MFte"])
    j = a.join(b, lsuffix="_c", rsuffix="_s")
    j["diff"] = j.mean_c - j.mean_s  # >0: Syn better
    j["se"] = np.sqrt(j.std_c**2 / j.count_c + j.std_s**2 / j.count_s)
    j["z"] = j["diff"] / j.se
    j["outcome"] = np.select([j.z > 1.96, j.z < -1.96], ["Syn wins", "classic wins"], "tie")
    j["pair"] = cls
    rows.append(j.reset_index())
R = pd.concat(rows)
R.to_csv(f"{SP}/syn_vs_classic_cells.csv", index=False)

# ---------- text summaries ----------
R["regime"] = np.select([R.MFte < R.MFtr - 1e-9, R.MFte > R.MFtr + 1e-9], ["test easier", "test harder"], "same")
print(R.groupby(["regime", "outcome"]).size().unstack(fill_value=0))
print()
print(R.groupby(["pair", "outcome"]).size().unstack(fill_value=0)
       .assign(share_syn=lambda t: (t["Syn wins"] / t.sum(axis=1)).round(2)).sort_values("share_syn", ascending=False))
print()
agg = R.groupby(["MFtr", "MFte"]).agg(wins=("outcome", lambda s: (s == "Syn wins").sum()),
                                      losses=("outcome", lambda s: (s == "classic wins").sum()),
                                      diff=("diff", "mean")).reset_index()
agg.to_csv(f"{SP}/syn_vs_classic_agg.csv", index=False)
# per MFtr: range of MFte where Syn wins in >= 8/10 pairs
for mtr, t in agg.groupby("MFtr"):
    w = t[t.wins >= 8].MFte.tolist()
    l = t[t.losses >= 5].MFte.tolist()
    print(f"MFtr={mtr:.2f}  Syn wins>=8/10 at MFte: {w}   classic wins>=5/10 at MFte: {l}")

# ---------- plots ----------
TEXT, TEXT2 = "#191919", "#666666"
cmap = LinearSegmentedColormap.from_list("div", ["#dc3c3d", "#f3b5ab", "#efefef", "#9dc8f7", "#1b64be"])
mvals = sorted(R.MFtr.unique())
lab = [f"{m:.2f}" for m in mvals]

def heat(ax, piv, norm, title):
    im = ax.imshow(piv.values, origin="lower", cmap=cmap, norm=norm, aspect="equal")
    ax.plot([-0.5, len(mvals) - 0.5], [-0.5, len(mvals) - 0.5], color=TEXT, lw=1, ls="--")
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.tick_params(colors=TEXT2, labelsize=7, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im

# Figure 1: aggregate
piv = agg.pivot(index="MFtr", columns="MFte", values="diff")
wins = agg.pivot(index="MFtr", columns="MFte", values="wins")
fig, ax = plt.subplots(figsize=(10, 8.6))
lim = np.nanmax(np.abs(piv.values))
im = heat(ax, piv, TwoSlopeNorm(0, -lim, lim), "")
for i in range(len(mvals)):
    for k in range(len(mvals)):
        v = int(wins.values[i, k])
        ax.text(k, i, v, ha="center", va="center", fontsize=7,
                color="#ffffff" if abs(piv.values[i, k]) > 0.55 * lim else TEXT)
ax.set_xticks(range(len(mvals)), lab, rotation=90)
ax.set_yticks(range(len(mvals)), lab)
ax.set_xlabel("MFte  (test overlap m)", color=TEXT2)
ax.set_ylabel("MFtr  (training overlap m)", color=TEXT2)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("mean AE(classic) − AE(Syn)   ·   blue = QuaDapt-Syn better, red = classic better", color=TEXT2)
cb.outline.set_visible(False)
fig.suptitle("Where QuaDapt-Syn beats classic quantifiers (MoSS synthetic, results_syn_t50.csv)\n"
             "colour = AE gap averaged over 10 pairs · number = pairs where Syn wins (|z| > 1.96) · dashed = MFte = MFtr",
             color=TEXT, fontsize=11, x=0.02, ha="left")
fig.tight_layout()
fig.savefig(f"{SP}/syn_wins_heatmap.png", dpi=130)

# Figure 2: per pair small multiples
fig, axes = plt.subplots(2, 5, figsize=(18, 8.2))
lim = np.nanpercentile(np.abs(R["diff"]), 99)
norm = TwoSlopeNorm(0, -lim, lim)
for ax, cls in zip(axes.flat, PAIRS.values()):
    p = R[R.pair == cls].pivot(index="MFtr", columns="MFte", values="diff")
    nw = (R[R.pair == cls].outcome == "Syn wins").mean()
    im = heat(ax, p, norm, (f"{cls.replace('-TS','')} vs {cls.replace('-TS','')}Syn\nSyn wins {nw:.0%} of cells").replace("DySSyn", "DySyn"))
    ax.set_xticks([0, 9, 18], [lab[0], lab[9], lab[18]])
    ax.set_yticks([0, 9, 18], [lab[0], lab[9], lab[18]])
for ax in axes[1]:
    ax.set_xlabel("MFte", color=TEXT2)
for ax in axes[:, 0]:
    ax.set_ylabel("MFtr", color=TEXT2)
cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
cb.set_label("AE(classic) − AE(Syn)  ·  blue = Syn better", color=TEXT2)
cb.outline.set_visible(False)
fig.suptitle("Per-pair gap, classic vs QuaDapt-Syn  (dashed diagonal: MFte = MFtr; below it the test is easier than training)",
             color=TEXT, fontsize=12, x=0.01, ha="left")
fig.savefig(f"{SP}/syn_wins_per_pair.png", dpi=120, bbox_inches="tight")
print("saved")
