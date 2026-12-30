"""S5 of PROTOCOL_V21.md (+ Amendment 1): held-out PARTITION test on Austin merged squares (2x2, 3x3, 4x4 cells), run once
after the S4 choice was written into the protocol. Austin trips at these zonings are read here for the first time.
MAR / MCI functions are the exact code of s4_dev.py (executed from its source). Output: ../results/s5_heldout.txt"""
import sys, numpy as np
from datetime import timedelta
from scipy.optimize import minimize
from s2common import *
_s = open("s4_dev.py", encoding="utf-8").read(); exec(_s[_s.index("def day_type"):_s.index("OFFICIAL = [")])
PICK = sys.argv[1]                                     # the S4 choice, as written in PROTOCOL_V21.md
assert PICK in ("MAR", "HYB")

log = open("../results/s5_heldout.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")


tag = "austin"; SL = {tag: slots_totals(tag)}; di, si, Tt, hourly = SL[tag]; n = len(di)
Y = np.load(YP[tag]).astype(np.float64); nd, _, R = Y.shape
ks = common_set(tag); PI = fit_mar(HELP[tag], ks); A, scale = fit_mci(HELP[tag], ks)
C = components(tag); nM, nN, ch = neural(tag, "M"), neural(tag, "N"), chi(tag)
runs = xgb_fit(HELP[tag]); Xt = np.load(SP[tag])["X"]
Z = [("cells (seen, reference)", np.eye(R), Xt)] + [(f"merged {k}x{k}", np.load(f"data/s2/austin_sq{k}.npz")["Mm"], np.load(f"data/s2/austin_sq{k}.npz")["X"]) for k in (2, 3, 4)]
sh = xgb_shares(runs, [Xt] + [z[2] for z in Z[1:]], START[tag], di, si)
rep = lambda v: np.repeat((v / v.sum())[None], n, 0)
say(f"S5 HELD-OUT PARTITION TEST, Austin (PROTOCOL_V21 + Amendment 1). Chosen candidate (S4): {PICK}. Components: {', '.join(COMP[k] for k in ks)}")
say("TV = demand-weighted share error per slot; strict = fully strict MAE / RMSE with Austin's archived slot totals.\n")
wins = 0
for j, (name, Mm, X) in enumerate(Z):
    Yz = (Y.reshape(-1, R) @ Mm.T).reshape(nd, 48, -1); Cz = Mm @ C
    mar = apply(tag, Cz[:, ks], PI=PI); mci = apply(tag, Cz[:, ks], A=A, scale=scale)
    P = {"MAR": mar, "MCI": mci, "HYB": 0.5 * mar + 0.5 * nM @ Mm.T, "food (= Chi class)": rep(Cz[:, 0]), "jobs_res": rep(Cz[:, 8] + Cz[:, 9]),
         "chi FTS": ch @ Mm.T, "neural M FTS": nM @ Mm.T, "neural N FTS": nN @ Mm.T, "xgb_N DIRECT": sh[j], "xgb_N FTS": sh[0] @ Mm.T}
    r = {k: evaluate(Yz, di, si, Tt, hourly, v) for k, v in P.items()}
    say(f"===== {name}: {Mm.shape[0]} zones")
    for k, v in sorted(r.items(), key=lambda kv: kv[1]["TV"]):
        say(f"   {k:20s} TV {v['TV']:.4f}   strict MAE / RMSE {v['MAE']:.4f} / {v['RMSE']:.4f}")
    bestrule = min(("food (= Chi class)", "jobs_res"), key=lambda k: r[k]["TV"])
    Bi = boot_idx(nd)
    for ref in ("neural M FTS", bestrule, "MCI"):
        d = lambda idx: 1 - tv_of(r[PICK], idx) / tv_of(r[ref], idx); lo, hi = ci([d(i) for i in Bi])
        say(f"   {PICK} vs {ref}: TV {100*d(None):+.1f}% lower (95% block-bootstrap interval {100*lo:+.1f}% to {100*hi:+.1f}%)")
    if j > 0:
        w = r[PICK]["TV"] < r["neural M FTS"]["TV"] and r[PICK]["TV"] < r[bestrule]["TV"]; wins += w
        say(f"   success at this zoning (beats neural final M and the best fixed rule): {w}")
say(f"\nS5 READING (fixed rule: success at >= 2 of 3 merged zonings): {wins}/3 -> {'PASS' if wins >= 2 else 'FAIL'}")
say("Austin is a held-out partition test of an already examined city, not independent external validation (Amendment 1, item 8).")
