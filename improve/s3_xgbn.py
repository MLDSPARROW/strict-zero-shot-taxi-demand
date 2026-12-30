"""Descriptive, after S3-S5 (no decision rule): the XGBoost allocator with NATIVE helpers, ten runs (seeds 0-9, settings of
xgb_save.py via s2common), applied directly at every official target, so that the gain of scale matching for XGBoost can be read
at the held-out targets too (the paper had native XGBoost only for Chicago and New York City). Chicago is the reproduction check:
the paper reports 2.78 / 7.52 for ten native runs. Scale-matched XGBoost values are those already in the paper (tab:xgbheld).
Output: ../results/s3_xgbn.txt."""
import numpy as np
from s2common import *

log = open("../results/s3_xgbn.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")


PAPER_M = {"chicago": (2.451, 6.991), "nyc": (6.286, 16.950), "sf": (0.505, 1.170), "dc": (0.923, 2.780), "sf_zcta": (3.113, 5.199),
           "dc_cluster": (4.162, 11.619), "austin": (0.120, 1.095)}
say("XGBoost allocator, native helpers, 10 runs, direct at each official target. strict MAE / RMSE and TV; scale-matched values from the paper.\n")
for tag in ["chicago", "nyc", "sf", "dc", "sf_zcta", "dc_cluster", "austin"]:
    city = CITY[tag]
    di, si, Tt, hourly = slots_totals(tag)
    Y = np.load(YP[tag]).astype(np.float64)
    X = np.load(SP[tag])["X"]
    runs = xgb_fit(HELP[city], seeds=range(10))
    p = xgb_shares(runs, [X], START[city], di, si)[0]
    r = evaluate(Y, di, si, Tt, hourly, p)
    m = PAPER_M[tag]
    say(f"{tag:11s} native: MAE {r['MAE']:.3f} RMSE {r['RMSE']:.3f} TV {r['TV']:.4f} | scale-matched (paper): MAE {m[0]:.3f} RMSE {m[1]:.3f} "
        f"| matched minus native MAE {m[0] - r['MAE']:+.3f} ({100 * (m[0] - r['MAE']) / r['MAE']:+.1f}%)")
