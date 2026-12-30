"""Figure for the re-zoning experiment (descriptive): TV of each allocator divided by the TV of the best fixed rule
(better of food count, jobs + residents) against the number of zones, for the nested zonings of SF and DC.
Numbers are parsed from ../results/s3_test.txt and ../results/s4_dev.txt. Output: figs/fig_rezoning.pdf (argument: folder)."""
import re, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = sys.argv[1] if len(sys.argv) > 1 else "."
s3 = open("../results/s3_test.txt", encoding="utf-8").read(); s4 = open("../results/s4_dev.txt", encoding="utf-8").read()
LEV = ["tracts", "R/2", "R/4", "R/8", "R/16"]
data = {}
for city in ("sf", "dc"):
    blk = s3[s3.index(f"[{city}] per level"):]; d = {}
    for lev in LEV:
        m = re.search(rf"^\s+{re.escape(lev)}\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", blk, re.M)
        K, food, jr, xd, xf, nf = map(float, m.groups()); d[lev] = dict(K=K, food=food, jr=jr, xgb_direct=xd, xgb_fts=xf, neural_fts=nf)
    t = s4[s4.index(f"===== {city}:"):]
    for k in ("MAR", "HYB"):
        d["tracts"][k] = float(re.search(rf"^\s+{k}\s+TV ([\d.]+)", t, re.M).group(1))
    for lev in LEV[1:]:
        m = re.search(rf"{city} {re.escape(lev)}\s+food ([\d.]+)\s+jobs_res ([\d.]+)\s+MAR ([\d.]+)\s+neural_fts ([\d.]+)\s+HYB ([\d.]+)", s4)
        d[lev]["MAR"], d[lev]["HYB"] = float(m.group(3)), float(m.group(5))
    data[city] = d

SER = [("xgb_direct", "XGBoost, direct", "#257de0", "o", "-"), ("xgb_fts", "XGBoost, fine-then-sum", "#257de0", "o", "--"),
       ("neural_fts", "Neural, fine-then-sum", "#f47230", "s", "--"), ("MAR", "Mixture of additive rules", "#00b894", "^", "-"),
       ("HYB", "Hybrid", "#6a4ce2", "D", "-")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, (city, title) in zip(axes, [("sf", "San Francisco"), ("dc", "Washington, DC")]):
    d = data[city]; K = np.array([d[l]["K"] for l in LEV]); best = np.array([min(d[l]["food"], d[l]["jr"]) for l in LEV])
    ax.axhline(1.0, color="#666666", lw=1, ls=":"); ax.text(K[-1], 0.99, "best fixed rule", fontsize=7.5, color="#666666", ha="right", va="top")
    for key, lab, col, mk, ls in SER:
        y = np.array([d[l][key] for l in LEV]) / best
        ax.plot(K, y, color=col, lw=2, ls=ls, marker=mk, ms=5.5, mec="white", mew=0.8, label=lab)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_xticks(K); ax.set_xticklabels([f"{int(k)}" for k in K]); ax.minorticks_off()
    ax.set_title(title, fontsize=9.5); ax.set_xlabel("Number of zones (coarser to the right)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.tick_params(colors="#444444")
axes[0].set_ylabel("TV / TV of best fixed rule")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(f"{out}/fig_rezoning.pdf", bbox_inches="tight"); fig.savefig(f"{out}/fig_rezoning.png", dpi=160, bbox_inches="tight")
for c in data:
    print(c, {l: {k: round(data[c][l][k] / min(data[c][l]['food'], data[c][l]['jr']), 3) for k in ('xgb_direct', 'xgb_fts', 'neural_fts', 'MAR', 'HYB')} for l in LEV})
