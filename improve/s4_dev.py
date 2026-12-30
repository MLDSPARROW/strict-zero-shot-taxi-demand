"""S4 of PROTOCOL_V21.md (+ Amendment 1; frozen before this script ran): aggregation-consistent allocators on development data.
MAR = mixture of additive rules, p_r(t) = sum_k pi_k(t) s_rk (s_rk = zone r's share of the city total of component k), pi per
slot type (48 half-hours x working day / weekend-or-holiday) fitted by EM on the helpers only. MCI = matched-component
intensity transfer, p_r(t) proportional to sum_c n_rc a_c(t), a fitted on the helpers (the published model class).
HYB = 0.5 MAR + 0.5 neural final method (fine-then-sum where a finer official unit exists).
Usage (from improve/): python s4_dev.py  -> ../results/s4_dev.txt, data/s4_<tag>.npz"""
import glob, numpy as np
from datetime import timedelta
from scipy.optimize import minimize
from s2common import *

log = open("../results/s4_dev.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")


def day_type(city, nd):
    st = START[city]; hol = set(USFederalHolidayCalendar().holidays(start=str(st), end=str(st + timedelta(days=nd + 5))).date)
    return np.array([int((st + timedelta(days=d)).weekday() >= 5 or (st + timedelta(days=d)) in hol) for d in range(nd)])


def helper_counts(h):
    """Per slot type (2 x 48) trip vectors of a helper at its native zones."""
    Y = np.load(YP[h]).astype(np.float64); dt = day_type(h, Y.shape[0])
    return np.stack([Y[dt == t].sum(0) for t in (0, 1)])           # (2, 48, R)


def common_set(tag):
    tot = [components(tag).sum(0)] + [components(h).sum(0) for h in HELP[CITY[tag]]]
    return [k for k in range(len(COMP)) if all(t[k] > 0 for t in tot)]


def fit_mar(helpers, ks, iters=200):
    S = [components(h)[:, ks] for h in helpers]; S = [s / s.sum(0) for s in S]; Yh = [helper_counts(h) for h in helpers]
    K = len(ks); PI = np.zeros((2, 48, K))
    for t in (0, 1):
        for s in range(48):
            ys = [y[t, s] for y in Yh]; m = min(y.sum() for y in ys); ys = [y * (m / max(y.sum(), 1e-12)) for y in ys]
            pi = np.full(K, 1 / K)
            for _ in range(iters):
                acc = np.ones(K)                                      # prior: 1 pseudo-trip per component
                for y, sh in zip(ys, S):
                    mix = sh * pi; den = mix.sum(1, keepdims=True); acc += (y[:, None] * mix / np.maximum(den, 1e-300)).sum(0)
                pi = acc / acc.sum()
            PI[t, s] = pi
    return PI


def fit_mci(helpers, ks):
    Nn = [components(h)[:, ks] for h in helpers]; scale = np.mean([n.sum(0) for n in Nn], 0); Nn = [n / scale for n in Nn]
    Yh = [helper_counts(h) for h in helpers]; K = len(ks); A = np.zeros((2, 48, K)); H = len(helpers)
    for t in (0, 1):
        for s in range(48):
            ys = [y[t, s] for y in Yh]; m = min(y.sum() for y in ys); ys = [y * (m / max(y.sum(), 1e-12)) for y in ys]
            ys = [y + (n / n.sum(0)).sum(1) / H for y, n in zip(ys, Nn)]      # prior: 1 pseudo-trip per component, spread by its shares
            def f(th):
                a = np.exp(th); ll, g = 0.0, np.zeros(K)
                for y, n in zip(ys, Nn):
                    q = n @ a; Z = q.sum(); ll += (y * np.log(np.maximum(q, 1e-300))).sum() - y.sum() * np.log(Z)
                    g += a * ((y / np.maximum(q, 1e-300)) @ n - y.sum() * n.sum(0) / Z)
                return -ll, -g
            A[t, s] = np.exp(minimize(f, np.zeros(K), jac=True, method="L-BFGS-B").x)
    return A, scale


def apply(tag, Cz, PI=None, A=None, scale=None):
    """Shares on the target's scored slots for zone components Cz (zones x ks)."""
    di, si, Tt, hourly = SL[tag]; dt = day_type(CITY[tag], int(di.max()) + 1)[di]
    if PI is not None:
        sh = Cz / Cz.sum(0); P = np.einsum("rk,nk->nr", sh, PI[dt, si])
    else:
        P = np.einsum("rk,nk->nr", Cz / scale, A[dt, si])
    return P / P.sum(1, keepdims=True)


OFFICIAL = ["chicago", "nyc", "sf", "dc", "sf_zcta", "dc_cluster"]
FINE = {"sf_zcta": "sf", "dc_cluster": "dc"}
SL = {t: slots_totals(t) for t in OFFICIAL}
say("S4 DEVELOPMENT (PROTOCOL_V21 + Amendment 1). TV = demand-weighted share error per slot; strict = fully strict MAE / RMSE.")
say("Components dropped where any of target / helpers has a zero city total (common set). Best fixed rule = better of food, jobs + residents.\n")
RES, PIs = {}, {}
for tag in OFFICIAL:
    city = CITY[tag]; di, si, Tt, hourly = SL[tag]; n = len(di)
    Y = np.load(YP[tag]).astype(np.float64); ks = common_set(tag)
    key = (city, tuple(ks))
    if key not in PIs: PIs[key] = (fit_mar(HELP[city], ks), *fit_mci(HELP[city], ks))
    PI, A, scale = PIs[key]
    Cz = components(tag)[:, ks]; mar = apply(tag, Cz, PI=PI); mci = apply(tag, Cz, A=A, scale=scale)
    if tag in FINE:
        Mo = coarse_membership(city, tag); nf = neural_final(FINE[tag]) @ Mo.T
    else:
        nf = neural_final(tag)
    C = components(tag); rep = lambda v: np.repeat((v / v.sum())[None], n, 0)
    P = {"food": rep(C[:, 0]), "jobs_res": rep(C[:, 8] + C[:, 9]), "chi": chi(tag), "neural_final": neural_final(tag),
         "MAR": mar, "MCI": mci, "HYB": 0.5 * mar + 0.5 * nf}
    if tag in FINE: P["neural_fts"] = nf
    x = np.load(f"out_xgb/xgb_sm_{tag}.npy")
    if x.shape == (n, Y.shape[2]): P["xgb_M"] = norm(x.astype(np.float64))
    RES[tag] = {k: evaluate(Y, di, si, Tt, hourly, v) for k, v in P.items()}
    np.savez_compressed(f"data/s4_{tag}.npz", MAR=mar.astype(np.float32), MCI=mci.astype(np.float32), HYB=P["HYB"].astype(np.float32))
    say(f"===== {tag}: components used: {', '.join(COMP[k] for k in ks)}")
    for k, r in sorted(RES[tag].items(), key=lambda kv: kv[1]["TV"]):
        say(f"   {k:13s} TV {r['TV']:.4f}   strict MAE / RMSE {r['MAE']:8.3f} / {r['RMSE']:8.3f}")
    pim = PI.reshape(-1, len(ks)).mean(0); say("   MAR mean pi: " + ", ".join(f"{COMP[k]} {v:.2f}" for k, v in zip(ks, pim)))

# choice rule (cities weighted equally)
CITIES = {"chicago": ["chicago"], "nyc": ["nyc"], "sf": ["sf", "sf_zcta"], "dc": ["dc", "dc_cluster"]}
best = lambda t: min(RES[t]["food"]["TV"], RES[t]["jobs_res"]["TV"])
score = {c: np.mean([np.mean([RES[t][c]["TV"] / best(t) for t in ts]) for ts in CITIES.values()]) for c in ("MAR", "HYB", "MCI", "neural_final", "chi")}
say("\nCity-equal mean of TV / best fixed rule: " + ", ".join(f"{k} {v:.3f}" for k, v in score.items()))
pick = "MAR" if score["MAR"] <= score["HYB"] else "HYB"
say(f"CHOICE (fixed rule): {pick}")
# framing rule with bootstrap intervals
wins_nf = sum(RES[t][pick]["TV"] < RES[t]["neural_final"]["TV"] for t in OFFICIAL)
wins_chi = sum(RES[t][pick]["TV"] < RES[t]["chi"]["TV"] for t in OFFICIAL)
wins_fts = all(RES[t][pick]["TV"] < RES[t]["neural_fts"]["TV"] for t in FINE)
wins_mci = sum(RES[t][pick]["TV"] < RES[t]["MCI"]["TV"] for t in OFFICIAL)
cm = lambda c: np.mean([np.mean([RES[t][c]["TV"] for t in ts]) for ts in CITIES.values()])
gain = 1 - cm(pick) / cm("neural_final")
say(f"   beats neural final at {wins_nf}/6, Chi at {wins_chi}/6, MCI at {wins_mci}/6, neural FTS at both coarse targets: {wins_fts}; "
    f"city-equal mean TV {100*gain:.1f}% lower than neural final")
for t in OFFICIAL:
    Bi = boot_idx(len(RES[t][pick]["num"]))
    line = f"   {t:11s}"
    for ref in ("neural_final", "chi", "MCI", "food", "jobs_res"):
        d = lambda idx: 1 - tv_of(RES[t][pick], idx) / tv_of(RES[t][ref], idx)
        lo, hi = ci([d(i) for i in Bi]); line += f" vs {ref} {100*d(None):+.1f}% [{100*lo:+.1f}, {100*hi:+.1f}]"
    say(line)
method = wins_nf >= 5 and wins_chi >= 5 and gain >= 0.05 and wins_fts and wins_mci >= 5
say(f"FRAMING (fixed rule): {'METHOD framing' if method else 'DIAGNOSTIC framing'}")

# nested development zonings (reported separately)
say("\nNested development zonings (mean TV over 5 families): food, jobs+res, MAR, neural FTS, HYB")
for city in ("sf", "dc"):
    di, si, Tt, hourly = SL[city]; Y = np.load(YP[city]).astype(np.float64); nd, _, R = Y.shape; n = len(di)
    ks = common_set(city); PI = PIs[(city, tuple(ks))][0]; C = components(city); nf = neural_final(city)
    rep = lambda v: np.repeat((v / v.sum())[None], n, 0)
    for l, d in enumerate([2, 4, 8, 16], 1):
        acc = {k: [] for k in ("food", "jobs_res", "MAR", "neural_fts", "HYB")}
        for f in sorted(glob.glob(f"data/s2/{city}_L{l}_f*.npz")):
            Mm = np.load(f)["Mm"]; Yz = (Y.reshape(-1, R) @ Mm.T).reshape(nd, 48, -1); Cz = Mm @ C
            mar = apply(city, Cz[:, ks], PI=PI); nfz = nf @ Mm.T
            P = {"food": rep(Cz[:, 0]), "jobs_res": rep(Cz[:, 8] + Cz[:, 9]), "MAR": mar, "neural_fts": nfz, "HYB": 0.5 * mar + 0.5 * nfz}
            for k, v in P.items(): acc[k].append(evaluate(Yz, di, si, Tt, hourly, v)["TV"])
        say(f"   {city} R/{d:<3d} " + "  ".join(f"{k} {np.mean(v):.4f}" for k, v in acc.items()))
