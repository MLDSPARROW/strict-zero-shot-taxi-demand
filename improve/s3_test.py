"""S3 of PROTOCOL_V21.md (+ Amendment 1; frozen before this script ran): is there an aggregation effect?
XGBoost allocator (native helpers, 5 runs) applied DIRECT to each zoning's features vs FINE-THEN-SUM from tracts; neural
final method FTS from its saved tract predictions; food-count and jobs + residents. Nested hierarchies of SF and DC (S2) and
the official coarse targets (after the slot-by-slot compatibility check). Output: ../results/s3_test.txt, data/s3_<city>.npz."""
import glob, numpy as np
from s2common import *

log = open("../results/s3_test.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")


say("S3 AGGREGATION TEST (PROTOCOL_V21 + Amendment 1). TV = demand-weighted share error per slot (DC hourly sums of predicted")
say("half-hour counts). DIRECT = learned allocator applied to the zoning's own features; FTS = applied to tracts, summed.")
say("Delta = (TV_direct - TV_FTS) / TV_direct. Incons = Tt-weighted mean TV(p_direct, p_FTS) (no target data). Ratio = TV / best fixed rule.\n")
OFF = {"sf": "sf_zcta", "dc": "dc_cluster"}
verdict = {}
for city in ["sf", "dc"]:
    di, si, Tt, hourly = slots_totals(city)
    Y = np.load(YP[city]).astype(np.float64); nd, _, R = Y.shape; n = len(di)
    Xt = np.load(SP[city])["X"]; C = components(city); food, jr = C[:, 0], C[:, 8] + C[:, 9]
    rep = lambda v: np.repeat((v / v.sum())[None], n, 0)
    Mo = coarse_membership(city, OFF[city]); Yo = np.load(YP[OFF[city]]).astype(np.float64)
    Ysum = (Y.reshape(-1, R) @ Mo.T).reshape(nd, 48, -1); dmax = np.abs(Ysum - Yo).max()
    say(f"[{city}] official {OFF[city]}: {Mo.shape[0]} zones; tract trips summed vs official file, max abs difference per zone-slot = {dmax:.3g}"
        f" -> {'compatible' if dmax == 0 else 'NOT compatible (dropped from the controlled comparison)'}")
    Zs = [("official", Mo, np.load(SP[OFF[city]])["X"], 0, -1)]
    for f in sorted(glob.glob(f"data/s2/{city}_L*_f*.npz")):
        z = np.load(f); Zs.append((os.path.basename(f)[:-4], z["Mm"], z["X"], int(z["level"]), int(z["fam"])))
    runs = xgb_fit(HELP[city]); sh = xgb_shares(runs, [Xt] + [x for _, _, x, _, _ in Zs], START[city], di, si)
    p_tr, neu = sh[0], neural_final(city)
    res = {}
    for name, Mm, X, lev, fam in [("tracts", np.eye(R), Xt, 0, -1)] + Zs:
        Yz = (Y.reshape(-1, R) @ Mm.T).reshape(nd, 48, -1)
        direct = p_tr if name == "tracts" else sh[1 + [z[0] for z in Zs].index(name)]
        fts = p_tr @ Mm.T
        P = {"xgb_direct": direct, "xgb_fts": fts, "neural_fts": neu @ Mm.T, "food": rep(Mm @ food), "jobs_res": rep(Mm @ jr)}
        if name == "official":
            P["neural_direct_M"] = neural(OFF[city], "M"); P["neural_direct_N"] = neural(OFF[city], "N"); P["chi"] = chi(OFF[city])
        r = {k: evaluate(Yz, di, si, Tt, hourly, v) for k, v in P.items()}
        inc = (Tt * 0.5 * np.abs(direct - fts).sum(1)).sum() / Tt.sum()
        res[name] = dict(r=r, lev=lev, fam=fam, inc=inc, K=Mm.shape[0])
    np.savez_compressed(f"data/s3_{city}.npz", p_tract_xgb=p_tr.astype(np.float32))
    # per-level summary
    say(f"\n[{city}] per level (mean over 5 nested families; tracts and official shown alone)")
    say(f"   {'zoning':10s} {'K':>4s} {'food':>7s} {'jobs+r':>7s} {'xgbDIR':>7s} {'xgbFTS':>7s} {'neuFTS':>7s} {'Delta':>7s} {'absDiff':>8s} {'Incons':>7s} {'ratioDIR':>8s} {'ratioFTS':>8s} {'ratioNEU':>8s}")
    rows = [("tracts", ["tracts"])] + [(f"R/{d}", [k for k, v in res.items() if v["lev"] == l and v["fam"] >= 0]) for l, d in enumerate([2, 4, 8, 16], 1)] + [("official", ["official"])]
    for lab, ks in rows:
        g = lambda key: np.mean([res[k]["r"][key]["TV"] for k in ks])
        best = np.mean([min(res[k]["r"]["food"]["TV"], res[k]["r"]["jobs_res"]["TV"]) for k in ks])
        dl = np.mean([(res[k]["r"]["xgb_direct"]["TV"] - res[k]["r"]["xgb_fts"]["TV"]) / res[k]["r"]["xgb_direct"]["TV"] for k in ks])
        ad = np.mean([res[k]["r"]["xgb_direct"]["TV"] - res[k]["r"]["xgb_fts"]["TV"] for k in ks])
        say(f"   {lab:10s} {np.mean([res[k]['K'] for k in ks]):4.0f} {g('food'):7.4f} {g('jobs_res'):7.4f} {g('xgb_direct'):7.4f} {g('xgb_fts'):7.4f} "
            f"{g('neural_fts'):7.4f} {100*dl:6.1f}% {ad:8.4f} {np.mean([res[k]['inc'] for k in ks]):7.4f} {g('xgb_direct')/best:8.3f} {g('xgb_fts')/best:8.3f} {g('neural_fts')/best:8.3f}")
    o = res["official"]["r"]
    say(f"   official extra: neural DIRECT M TV {o['neural_direct_M']['TV']:.4f} (strict {o['neural_direct_M']['MAE']:.3f} / {o['neural_direct_M']['RMSE']:.3f}), "
        f"DIRECT N {o['neural_direct_N']['TV']:.4f}, neural FTS {o['neural_fts']['TV']:.4f} (strict {o['neural_fts']['MAE']:.3f} / {o['neural_fts']['RMSE']:.3f}), "
        f"Chi {o['chi']['TV']:.4f} (strict {o['chi']['MAE']:.3f} / {o['chi']['RMSE']:.3f}), food strict {o['food']['MAE']:.3f} / {o['food']['RMSE']:.3f}")
    # bootstrap of the S3 statistic at the two coarsest levels
    B = boot_idx(nd)
    for l, d in ((3, 8), (4, 16)):
        ks = [k for k, v in res.items() if v["lev"] == l and v["fam"] >= 0]
        stat = lambda idx: np.mean([(tv_of(res[k]["r"]["xgb_direct"], idx) - tv_of(res[k]["r"]["xgb_fts"], idx)) / tv_of(res[k]["r"]["xgb_direct"], idx) for k in ks])
        m, (lo, hi) = stat(None), ci([stat(i) for i in B])
        verdict[(city, l)] = m
        say(f"   S3 statistic at R/{d}: mean Delta = {100*m:.1f}% (95% block-bootstrap interval {100*lo:.1f}% to {100*hi:.1f}%)")
    for k in sorted(res, key=lambda k: (res[k]["lev"], res[k]["fam"])):
        if res[k]["fam"] < 0: continue
        r = res[k]["r"]; say(f"      {k:12s} K={res[k]['K']:3d} food {r['food']['TV']:.4f} jr {r['jobs_res']['TV']:.4f} xgbDIR {r['xgb_direct']['TV']:.4f} "
                             f"xgbFTS {r['xgb_fts']['TV']:.4f} neuFTS {r['neural_fts']['TV']:.4f} incons {res[k]['inc']:.4f}")
ok = all(verdict[(c, l)] >= 0.05 for c in ("sf", "dc") for l in (3, 4))
say(f"\nS3 READING (fixed rule: mean Delta >= 5% at R/8 and R/16 in both cities): {'AGGREGATION EFFECT PRESENT' if ok else 'NOT PRESENT by the fixed rule'}")
say("   " + ", ".join(f"{c} R/{8 if l == 3 else 16}: {100*v:.1f}%" for (c, l), v in verdict.items()))
