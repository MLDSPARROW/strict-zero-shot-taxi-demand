"""Descriptive, after S3-S5 (no decision rule): gain of scale matching for the XGBoost allocator at the targets outside the
development cities in which scale matching applies (DC tracts, SF ZIP areas, DC clusters, Austin cells). Native: ten runs, seeds 0-9,
s2common settings, which reproduce the paper's ten native runs for Chicago (2.78 / 7.52) and New York City (7.99 / 18.23), see
../results/s3_xgbn.txt. Scale-matched: the saved ten-run ensembles of xgb_save.py (out_xgb/xgb_sm_<T>.npy). Paired 7-day block
bootstrap of the daily MAE difference, 2000 draws, as in the paper. Output: ../results/s3_xgbn_boot.txt."""
import numpy as np
from s2common import *

log = open("../results/s3_xgbn_boot.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()


def daily_abs(Y, di, si, Tt, hourly, p):
    nd, R = Y.shape[0], Y.shape[2]
    F = np.full(Y.shape, np.nan); F[di, si] = p * Tt[:, None]
    if hourly: F, Yh = F.reshape(nd, 24, 2, R).sum(2), Y.reshape(nd, 24, 2, R).sum(2)
    else: Yh = Y
    E = np.abs(F - Yh); ok = ~np.isnan(E)
    return np.where(ok, E, 0).sum((1, 2)), ok.sum((1, 2))


say("Gain of scale matching for the XGBoost allocator (scale-matched minus native, fully strict MAE; negative = scale matching helps).")
say("Paired 7-day block bootstrap over days, 2000 draws.\n")
for tag in ["dc", "sf_zcta", "dc_cluster", "austin"]:
    city = CITY[tag]
    di, si, Tt, hourly = slots_totals(tag)
    Y = np.load(YP[tag]).astype(np.float64); nd = Y.shape[0]
    X = np.load(SP[tag])["X"]
    pn = xgb_shares(xgb_fit(HELP[city], seeds=range(10)), [X], START[city], di, si)[0]
    pm = np.load(f"out_xgb/xgb_sm_{tag}.npy").astype(np.float64); pm = pm / pm.sum(1, keepdims=True)
    rn, rm = evaluate(Y, di, si, Tt, hourly, pn), evaluate(Y, di, si, Tt, hourly, pm)
    an, cn = daily_abs(Y, di, si, Tt, hourly, pn); am, cm = daily_abs(Y, di, si, Tt, hourly, pm)
    assert (cn == cm).all()
    stat = lambda idx: (am[idx].sum() - an[idx].sum()) / cn[idx].sum()
    rel = lambda idx: (am[idx].sum() - an[idx].sum()) / an[idx].sum()
    B = boot_idx(nd, n=2000)
    d, (lo, hi) = stat(np.arange(nd)), ci([stat(i) for i in B]); r, (rlo, rhi) = rel(np.arange(nd)), ci([rel(i) for i in B])
    better = np.mean(am / np.maximum(cm, 1) < an / np.maximum(cn, 1))
    say(f"{tag:11s} native MAE {rn['MAE']:.3f} RMSE {rn['RMSE']:.3f} | scale-matched MAE {rm['MAE']:.3f} RMSE {rm['RMSE']:.3f} | "
        f"difference {d:+.4f} [{lo:+.4f}, {hi:+.4f}] = {100*r:+.1f}% [{100*rlo:+.1f}%, {100*rhi:+.1f}%] | scale-matched better on {100*better:.0f}% of days")
