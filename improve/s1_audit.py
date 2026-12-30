"""S1 baseline audit (PROTOCOL_V20.md, frozen before this script ran). Saved predictions only, no training.
City totals per slot exactly as the archived scorers: coarse_eval.py `totals` (chicago, nyc with the share helpers of
chi_eval.py, sf, dc, sf_zcta, dc_cluster) and austin_eval.py (austin). For every allocator: fully strict MAE / RMSE,
allocation-only MAE / RMSE (true slot totals), demand-weighted share TV and KL, static TV. A1: reproduction of archived
values within 0.01. A2: one total vector per target. A3: Chi vs food-count share.
Usage (from improve/): python s1_audit.py"""
import os, io, sys, contextlib, numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
B, MC = f"{HERE}/../bench77/data", f"{HERE}/../multicity/data"
norm = lambda p: p / p.sum(1, keepdims=True)

src = open("coarse_eval.py", encoding="utf-8").read(); ns = {"__file__": f"{HERE}/coarse_eval.py"}
exec(src[:src.index("def boot")], ns)
totals, YP, SHARE = ns["totals"], ns["YP"], ns["SHARE"]
SHARE.update({"chicago": ["nyc", "sf"], "nyc": ["chicago", "sf"]})          # as chi_eval.py

asrc = open("austin_eval.py", encoding="utf-8").read(); ans = {"__file__": f"{HERE}/austin_eval.py"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(asrc[:asrc.index("Y = np.load(f\"{MC}/austin_2016")], ans)

ARCH = {  # archived strict MAE / RMSE (results/chi_eval.txt, coarse_eval.txt, paper_numbers.txt, eval_sf.txt, xgb_save.txt, austin_eval.txt)
    "chicago": {"Uniform": (4.06, 10.53), "Jobs-proportional": (2.52, 8.71), "Jobs + residents": (2.59, 7.41), "Chi et al.": (2.71, 7.88),
                "Final M (scale-matched)": (1.83, 5.21), "XGBoost M": (2.45, 6.99)},
    "nyc": {"Uniform": (10.03, 20.29), "Jobs-proportional": (7.49, 17.51), "Jobs + residents": (8.64, 18.57), "Chi et al.": (8.75, 19.42),
            "Final M (scale-matched)": (7.45, 17.59), "XGBoost M": (6.29, 16.95)},
    "sf": {"Uniform": (0.56, 1.14), "Jobs-proportional": (0.48, 1.15), "Jobs + residents": (0.49, 1.01), "Chi et al.": (0.48, 0.98),
           "Final N (native)": (0.48, 1.08)},
    "dc": {"Uniform": (0.937, 2.688), "Jobs-proportional": (0.835, 2.690), "Jobs + residents": (0.804, 2.404), "Chi et al.": (0.85, 2.48),
           "Final N (native)": (0.868, 2.707), "Final M (scale-matched)": (0.856, 2.658)},
    "sf_zcta": {"Uniform": (3.347, 5.025), "Jobs-proportional": (2.638, 4.424), "Jobs + residents": (2.487, 4.049), "Chi et al.": (2.38, 3.93),
                "Final N (native)": (3.589, 6.763), "Final M (scale-matched)": (3.443, 6.262)},
    "dc_cluster": {"Uniform": (3.529, 6.850), "Jobs-proportional": (3.006, 7.180), "Jobs + residents": (2.637, 6.001), "Chi et al.": (2.92, 6.19),
                   "Final N (native)": (3.325, 8.469), "Final M (scale-matched)": (3.181, 7.998)},
    "austin": {"Uniform": (0.126, 1.104), "Jobs-proportional": (0.121, 1.097), "Jobs + residents": (0.123, 1.099), "Chi et al.": (0.121, 1.098),
               "Final N (native)": (0.122, 1.098), "Final M (scale-matched)": (0.121, 1.096)}}
ARCH_ORACLE = {"chicago": {"Final M (scale-matched)": (1.51, 4.12)}, "nyc": {"Final M (scale-matched)": (7.45, 17.27)},
               "austin": {"Uniform": (0.198, 1.091), "Jobs-proportional": (0.157, 0.909), "Jobs + residents": (0.166, 0.957),
                          "Chi et al.": (0.153, 0.942), "Final N (native)": (0.157, 0.953), "Final M (scale-matched)": (0.152, 0.924)}}
CITY = {"chicago": "chicago", "nyc": "nyc", "sf": "sf", "dc": "dc", "sf_zcta": "sf", "dc_cluster": "dc", "austin": "austin"}
YFILE = {"sf_zcta": f"{MC}/sf_zcta_30min.npy", "dc_cluster": f"{MC}/dc_cluster_30min.npy", "austin": f"{MC}/austin_2016_cell_30min.npy"}
SFILE = {"chicago": f"{B}/region_static_chicago.npz", "nyc": f"{B}/region_static_nyc.npz"}


def ens(fs): return norm(np.mean([np.load(f) for f in fs], 0))
def fin(fe, fo): return 0.5 * ens(fe) + 0.5 * ens(fo)


def preds(tag, n, R):
    O, X = "out_cal", "out_xgb"; E_ = np.load(f"data/extra_{tag}.npz"); jr = E_["jobs"] + E_["res"]
    S = np.load(SFILE.get(tag, f"{MC}/region_static_{tag}.npz")); cnt = np.expm1(S["X"][:, :8].astype(np.float64)) * S["area_km2"][:, None]
    rep = lambda v: np.repeat((v / v.sum())[None], n, 0)
    P = {"Uniform": np.full((n, R), 1 / R), "Jobs-proportional": rep(E_["jobs"]), "Jobs + residents": rep(jr),
         "Food-count proportional": rep(cnt[:, 0]), "All-POI-count proportional": rep(cnt.sum(1)),
         "Chi et al.": np.mean([norm(np.load(f"{O}/chi_{tag}_seed{s}.npy")) for s in range(10)], 0)}
    F = lambda pat: [pat.format(r=r, s=r - 1) for r in range(1, 11)]
    if tag == "chicago":
        P["Final M (scale-matched)"] = fin(*[F("out/multi_chicago_from_nyc_for_chicago_p{r}+sf_for_chicago_p{r}_v" + h + "_seed{s}.npy") for h in ("eh", "eo")])
    elif tag == "nyc":
        P["Final M (scale-matched)"] = fin(*[F("out/multi_nyc_from_chicago+sf_for_nyc_p{r}_v" + h + "_seed{s}.npy") for h in ("eh", "eo")])
    elif tag == "sf":
        P["Final N (native)"] = fin(*[[f"{O}/multi_sf_from_chicago+nyc_v{h}_seed{s}.npy" for s in range(10)] for h in ("eh", "eo")])
    else:
        nat = {"dc": "chicago+nyc+sf", "sf_zcta": "chicago+nyc", "dc_cluster": "chicago+nyc+sf", "austin": "chicago+nyc+sf"}[tag]
        mat = {"dc": "chicago+nyc+sf_for_dc_p{r}", "sf_zcta": "chicago+nyc_for_sf_zcta_p{r}",
               "dc_cluster": "chicago+nyc_for_dc_cluster_p{r}+sf_for_dc_cluster_p{r}", "austin": "chicago+nyc+sf_for_austin_p{r}"}[tag]
        P["Final N (native)"] = fin(*[[f"{O}/multi_{tag}_from_{nat}_v{h}_seed{s}.npy" for s in range(10)] for h in ("eh", "eo")])
        P["Final M (scale-matched)"] = fin(*[F(f"{O}/multi_{tag}_from_{mat}_v{h}_seed{{s}}.npy") for h in ("eh", "eo")])
    x = np.load(f"{X}/xgb_sm_{tag}.npy")
    if x.shape == (n, R): P["XGBoost M"] = norm(x.astype(np.float64))
    return P


def evaluate(Y, di, si, Tt, hourly, p):
    nd, R = Y.shape[0], Y.shape[2]; true_T = Y[di, si].sum(1); out = {}
    for name, tot in (("strict", Tt), ("oracle", true_T)):
        Fc = np.full(Y.shape, np.nan); Fc[di, si] = p * tot[:, None]; E = Fc - Y
        if hourly: E = E.reshape(nd, 24, 2, -1).sum(2)
        E = E.reshape(nd, -1); ok = ~np.isnan(E); out[name] = (np.abs(E[ok]).mean(), np.sqrt((E[ok] ** 2).mean()))
        if name == "oracle":
            Fh, Yh = (Fc.reshape(nd, 24, 2, R).sum(2), Y.reshape(nd, 24, 2, R).sum(2)) if hourly else (Fc, Y)
            Fh, Yh = Fh.reshape(-1, R), Yh.reshape(-1, R); w = Yh.sum(1); keep = np.isfinite(Fh).all(1) & (w > 0)
            Fh, Yh, w = Fh[keep], Yh[keep], w[keep]
            q = Yh / w[:, None]; pp = Fh / Fh.sum(1, keepdims=True)
            tv = 0.5 * np.abs(q - pp).sum(1); pf = np.maximum(pp, 1e-6); pf /= pf.sum(1, keepdims=True)
            kl = np.where(q > 0, q * np.log(np.where(q > 0, q, 1) / pf), 0).sum(1)
            qbar = Yh.sum(0) / Yh.sum(); pbar = (w[:, None] * pp).sum(0) / w.sum()
            out["TV"], out["KL"], out["sTV"] = (w * tv).sum() / w.sum(), (w * kl).sum() / w.sum(), 0.5 * np.abs(qbar - pbar).sum()
    return out


fails, summary = [], {}
print("S1 BASELINE AUDIT (PROTOCOL_V20). strict = fully strict MAE / RMSE; oracle = same shares with the TRUE slot total;")
print("TV / KL = demand-weighted share errors per slot (DC hourly); sTV = TV of the year-total share map. A1 marks: ok / MISMATCH vs archived.")
for tag in ["chicago", "nyc", "sf", "dc", "sf_zcta", "dc_cluster", "austin"]:
    city = CITY[tag]
    if tag == "austin":
        di, si, Tt, hourly = ans["di"], ans["si"], ans["Tt"], False
    else:
        di, si, Tt, unit, lev = totals(city, tag); hourly = city == "dc"
    Y = np.load(YFILE.get(tag, YP.get(city, ""))).astype(np.float64); R = Y.shape[2]; n = len(di)
    assert Tt.shape == (n,), tag                                               # A2: one total vector for all allocators
    P = preds(tag, n, R)
    print(f"\n===== {tag} ({R} regions, {n} slots{', hourly scoring' if hourly else ''}) =====")
    print(f"   {'allocator':28s} {'strict MAE / RMSE':>19s} {'oracle MAE / RMSE':>19s} {'TV':>7s} {'KL':>7s} {'sTV':>7s}  A1")
    res = {}
    for k, p in P.items():
        r = evaluate(Y, di, si, Tt, hourly, p); res[k] = r
        mark = ""
        for D, key in ((ARCH, "strict"), (ARCH_ORACLE, "oracle")):
            if k in D.get(tag, {}):
                a = D[tag][k]; ok = abs(r[key][0] - a[0]) <= 0.01 and abs(r[key][1] - a[1]) <= 0.01
                mark += f" {key}:{'ok' if ok else 'MISMATCH (archived %.3f / %.3f)' % a}"
                if not ok: fails.append((tag, k, key, r[key], a))
        print(f"   {k:28s} {r['strict'][0]:8.3f} / {r['strict'][1]:7.3f}  {r['oracle'][0]:8.3f} / {r['oracle'][1]:7.3f} "
              f"{r['TV']:7.4f} {r['KL']:7.4f} {r['sTV']:7.4f} {mark}")
    for key in ("strict", "oracle"):
        rk = sorted(res, key=lambda k: res[k][key][0]); print(f"   ranking by {key} MAE: " + " < ".join(rk))
    rk = sorted(res, key=lambda k: res[k]["TV"]); print(f"   ranking by TV:         " + " < ".join(rk))
    S = np.load(SFILE.get(tag, f"{MC}/region_static_{tag}.npz")); food = np.expm1(S["X"][:, 0].astype(np.float64)) * S["area_km2"]
    chi = P["Chi et al."]; rho = spearmanr(chi.mean(0), food).correlation
    cv = np.mean(chi.std(0) / np.maximum(chi.mean(0), 1e-12))
    print(f"   A3 Chi: Spearman(mean Chi share, food-count share) = {rho:+.3f}; mean coefficient of variation of Chi shares over slots = {cv:.3f}")
    summary[tag] = res
print("\n===== AUDIT RESULT =====")
print(f"A1 reproduction: {'PASS (all archived values reproduced within 0.01)' if not fails else 'FAIL'}")
for f in fails: print("   MISMATCH", f)
print("A2 same totals: PASS (one total vector per target, asserted)")
