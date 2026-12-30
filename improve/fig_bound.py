"""Figure (descriptive): signed change in share error from direct to fine-then-sum (XGBoost allocator) against the inconsistency
TV(p_direct, p_FTS), for the 40 nested zonings and the two official coarse zonings of SF and DC, with the bound of Proposition 2
(|change| <= inconsistency). Parsed from ../results/s3_bound.txt (inconsistency with the slot weights of the share error). Output: fig_bound.pdf in the folder given as argument."""
import re, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = sys.argv[1] if len(sys.argv) > 1 else "."
sb = open("../results/s3_bound.txt", encoding="utf-8").read()   # matched weights (s3_bound.py), same slot weights as the share error
pts = {"sf": [], "dc": []}; off = {}
for m in re.finditer(r"^(sf|dc)_(L(\d)_f\d|official)\s+\d+\s+[\d.]+\s+[\d.]+\s+([-+\d.]+)\s+[\d.]+\s+([\d.]+)", sb, re.M):
    c, d, inc = m.group(1), float(m.group(4)), float(m.group(5))
    if m.group(2) == "official": off[c] = (inc, d)
    else: pts[c].append((inc, d, int(m.group(3))))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(4.6, 3.4))
x = np.linspace(0, 0.38, 10); ax.fill_between(x, -x, x, color="#f0f0f0", lw=0); ax.plot(x, x, color="#888888", lw=1, ls=":"); ax.plot(x, -x, color="#888888", lw=1, ls=":")
ax.axhline(0, color="#bbbbbb", lw=0.8)
ax.text(0.372, 0.262, "bound of Proposition 2", fontsize=7.5, color="#666666", ha="right", va="bottom")
for c, col, lab in (("sf", "#257de0", "San Francisco"), ("dc", "#f47230", "Washington, DC")):
    a = np.array(pts[c]); ax.scatter(a[:, 0], a[:, 1], s=14 + 9 * a[:, 2], color=col, edgecolor="white", lw=0.6, label=f"{lab}, nested zonings", zorder=3)
    ax.scatter(*off[c], s=60, marker="*", color=col, edgecolor="black", lw=0.5, zorder=4, label=f"{lab}, official coarse")
ax.set_xlim(0, 0.38); ax.set_ylim(-0.08, 0.30)
ax.set_xlabel("Inconsistency TV(direct, fine-then-sum)"); ax.set_ylabel("TV direct minus TV fine-then-sum")
ax.legend(frameon=False, fontsize=7, loc="upper left"); ax.grid(color="#eeeeee", lw=0.5)
fig.tight_layout(); fig.savefig(f"{out}/fig_bound.pdf", bbox_inches="tight"); fig.savefig(f"{out}/fig_bound.png", dpi=160, bbox_inches="tight")
print({c: len(v) for c, v in pts.items()}, off)
