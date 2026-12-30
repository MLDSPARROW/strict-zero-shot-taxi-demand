"""Check of the bound of Proposition 2 with matched weights (after the review of the S3 write-up; no rule or number of S3 changes).
s3_test.py weighted the inconsistency TV(p_direct, p_FTS) by the predicted slot totals and used half-hour slots in DC, whereas the
share error TV weights slots by their observed totals and uses hourly sums in DC. The slot-wise bound
|TV(q,p_direct) - TV(q,p_FTS)| <= TV(p_direct,p_FTS) survives averaging only with identical slot weights, so this script recomputes the
inconsistency with exactly the weights and the hourly convention of evaluate(), and checks the bound zoning by zoning.
Same XGBoost runs (seeds 0-4) as s3_test.py; the TV values are re-derived and compared with ../results/s3_test.txt.
Output: ../results/s3_bound.txt."""
import glob, re, numpy as np
from s2common import *

log = open("../results/s3_bound.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")


def matched(Y, di, si, Tt, hourly, pa, pb):
    """Inconsistency with the weights of evaluate(): observed slot totals, DC hourly sums of predicted half-hour counts."""
    nd, R = Y.shape[0], Y.shape[2]
    out = []
    for p in (pa, pb):
        F = np.full(Y.shape, np.nan); F[di, si] = p * Tt[:, None]
        if hourly: F = F.reshape(nd, 24, 2, R).sum(2)
        out.append(F)
    Yh = Y.reshape(nd, 24, 2, R).sum(2) if hourly else Y
    w = Yh.sum(2); keep = np.isfinite(out[0]).all(2) & np.isfinite(out[1]).all(2) & (w > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        a, b = (F / F.sum(2, keepdims=True) for F in out); tv = 0.5 * np.abs(a - b).sum(2)
    return np.where(keep, w * np.nan_to_num(tv), 0).sum() / np.where(keep, w, 0).sum()


s3 = open("../results/s3_test.txt", encoding="utf-8").read()
ref = {m.group(1): (float(m.group(2)), float(m.group(3)), float(m.group(4))) for m in
       re.finditer(r"^\s+((?:sf|dc)_L\d_f\d)\s+K=\s*\d+ food [\d.]+ jr [\d.]+ xgbDIR ([\d.]+) xgbFTS ([\d.]+) neuFTS [\d.]+ incons ([\d.]+)", s3, re.M)}
say("BOUND CHECK with matched weights. inc_pred = inconsistency weighted by predicted slot totals at half-hour slots (as in s3_test.txt);")
say("inc_match = weighted exactly as the share error TV (observed slot totals; DC hourly). bound holds if |TVdir - TVfts| <= inc_match.\n")
say(f"{'zoning':14s} {'K':>4s} {'TVdir':>7s} {'TVfts':>7s} {'diff':>8s} {'inc_pred':>8s} {'inc_match':>9s} {'ratio':>6s} {'holds':>5s} {'s3 TV check':>12s}")
OFF = {"sf": "sf_zcta", "dc": "dc_cluster"}
allok, maxdev = True, 0.0
for city in ["sf", "dc"]:
    di, si, Tt, hourly = slots_totals(city)
    Y = np.load(YP[city]).astype(np.float64); nd, _, R = Y.shape
    Xt = np.load(SP[city])["X"]
    Mo = coarse_membership(city, OFF[city])
    Zs = [(f"{city}_official", Mo, np.load(SP[OFF[city]])["X"])]
    for f in sorted(glob.glob(f"data/s2/{city}_L*_f*.npz")):
        z = np.load(f); Zs.append((os.path.basename(f)[:-4], z["Mm"], z["X"]))
    runs = xgb_fit(HELP[city]); sh = xgb_shares(runs, [Xt] + [x for _, _, x in Zs], START[city], di, si)
    p_tr = sh[0]
    for j, (name, Mm, X) in enumerate(Zs):
        Yz = (Y.reshape(-1, R) @ Mm.T).reshape(nd, 48, -1)
        direct, fts = sh[1 + j], p_tr @ Mm.T
        rd, rf = evaluate(Yz, di, si, Tt, hourly, direct), evaluate(Yz, di, si, Tt, hourly, fts)
        ip = (Tt * 0.5 * np.abs(direct - fts).sum(1)).sum() / Tt.sum()
        im = matched(Yz, di, si, Tt, hourly, direct, fts)
        d = rd["TV"] - rf["TV"]; ok = abs(d) <= im + 1e-12; allok &= ok
        chk = ""
        if name in ref:
            dev = max(abs(rd["TV"] - ref[name][0]), abs(rf["TV"] - ref[name][1]), abs(ip - ref[name][2])); maxdev = max(maxdev, dev); chk = f"dev {dev:.1e}"
        say(f"{name:14s} {Mm.shape[0]:4d} {rd['TV']:7.4f} {rf['TV']:7.4f} {d:+8.4f} {ip:8.4f} {im:9.4f} {abs(d)/im:6.3f} {str(ok):>5s} {chk:>12s}")
say(f"\nBound holds at every zoning with matched weights: {allok}. Largest deviation from the TV and inc values of s3_test.txt: {maxdev:.1e}")
