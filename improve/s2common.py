"""Shared code for S3-S5 of PROTOCOL_V21.md (written before any S3-S5 number). Scoring is the S1 definition (s1_audit.py)
with Amendment 4 (DC hourly sums of predicted half-hour counts at the archived strict totals). XGBoost allocator settings
copied from xgb_save.py. Neural predictions are the saved eh/eo 10-run ensembles (no retraining)."""
import os, io, sys, contextlib, numpy as np, xgboost as xgb
from datetime import date, timedelta
from pandas.tseries.holiday import USFederalHolidayCalendar
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
B, MC = f"{HERE}/../bench77/data", f"{HERE}/../multicity/data"
norm = lambda p: p / p.sum(1, keepdims=True)
_src = open("coarse_eval.py", encoding="utf-8").read(); _ns = {"__file__": f"{HERE}/coarse_eval.py"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(_src[:_src.index("def boot")], _ns)
totals, SHARE = _ns["totals"], _ns["SHARE"]; SHARE.update({"chicago": ["nyc", "sf"], "nyc": ["chicago", "sf"]})
YP = {"chicago": f"{B}/chicago_2021_ca_30min.npy", "nyc": f"{B}/nyc_2021_zone_30min.npy", "sf": f"{MC}/sf_2023_tract_30min.npy",
      "dc": f"{MC}/dc_2021_tract_30min.npy", "sf_zcta": f"{MC}/sf_zcta_30min.npy", "dc_cluster": f"{MC}/dc_cluster_30min.npy",
      "austin": f"{MC}/austin_2016_cell_30min.npy"}
SP = {"chicago": f"{B}/region_static_chicago.npz", "nyc": f"{B}/region_static_nyc.npz", "sf": f"{MC}/region_static_sf.npz",
      "dc": f"{MC}/region_static_dc.npz", "austin": f"{MC}/region_static_austin.npz",
      "sf_zcta": f"{MC}/region_static_sf_zcta.npz", "dc_cluster": f"{MC}/region_static_dc_cluster.npz"}
START = {"chicago": date(2021, 1, 1), "nyc": date(2021, 1, 1), "sf": date(2023, 1, 1), "dc": date(2021, 1, 1), "austin": date(2016, 6, 4)}
HELP = {"sf": ["chicago", "nyc"], "dc": ["chicago", "nyc", "sf"], "chicago": ["nyc", "sf"], "nyc": ["chicago", "sf"],
        "austin": ["chicago", "nyc", "sf"]}
CITY = {"chicago": "chicago", "nyc": "nyc", "sf": "sf", "dc": "dc", "sf_zcta": "sf", "dc_cluster": "dc", "austin": "austin"}
COMP = ["food", "retail", "office", "transit", "education", "health", "leisure", "civic", "jobs", "residents", "rail", "area", "enplanements"]


def slots_totals(tag):
    """di, si, strict slot totals Tt, hourly flag: exactly the archived scorers."""
    if tag == "austin":
        asrc = open("austin_eval.py", encoding="utf-8").read(); ans = {"__file__": f"{HERE}/austin_eval.py"}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(asrc[:asrc.index("Y = np.load(f\"{MC}/austin_2016")], ans)
        return ans["di"], ans["si"], ans["Tt"], False
    with contextlib.redirect_stdout(io.StringIO()):
        di, si, Tt, _u, _l = totals(CITY[tag], tag)
    return di, si, Tt, CITY[tag] == "dc"


def evaluate(Y, di, si, Tt, hourly, p):
    """Fully strict MAE / RMSE and demand-weighted TV (per-day parts kept for the block bootstrap)."""
    nd, R = Y.shape[0], Y.shape[2]
    F = np.full(Y.shape, np.nan); F[di, si] = p * Tt[:, None]
    if hourly: F, Yh = F.reshape(nd, 24, 2, R).sum(2), Y.reshape(nd, 24, 2, R).sum(2)
    else: Yh = Y
    E = F - Yh; ok = ~np.isnan(E)
    w = Yh.sum(2); keep = np.isfinite(F).all(2) & (w > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = Yh / w[..., None]; pp = F / F.sum(2, keepdims=True); tv = 0.5 * np.abs(q - pp).sum(2)
    num = np.where(keep, w * np.nan_to_num(tv), 0).sum(1); den = np.where(keep, w, 0).sum(1)
    return dict(MAE=np.abs(E[ok]).mean(), RMSE=np.sqrt((E[ok] ** 2).mean()), TV=num.sum() / den.sum(), num=num, den=den)


def boot_idx(nd, n=1000, seed=0):
    rng = np.random.default_rng(seed); nb = nd // 7
    return [np.concatenate([np.arange(k, k + 7) for k in rng.integers(0, nd - 7, nb)]) for _ in range(n)]


def tv_of(r, idx=None):
    return r["num"].sum() / r["den"].sum() if idx is None else r["num"][idx].sum() / r["den"][idx].sum()


def ci(vals): return np.percentile(vals, [2.5, 97.5])


def components(tag):
    """Zone x 13 component totals for an official target (POI counts from features, LODES, rail, area, enplanements)."""
    S = np.load(SP[tag]); E = np.load(f"data/extra_{tag}.npz")
    cnt = np.expm1(S["X"][:, :8].astype(np.float64)) * S["area_km2"][:, None]
    return np.column_stack([cnt, E["jobs"], E["res"], E["rail"], S["area_km2"], np.load(f"data/enpl_{tag}.npy").astype(np.float64)])


# ---------------- XGBoost allocator (xgb_save.py settings), native helpers ----------------
def cal(start):
    hol = set(USFederalHolidayCalendar().holidays(start=str(start), end=str(start + timedelta(days=400))).date)
    def f(d, s):
        dd = start + timedelta(days=int(d)); w = dd.weekday()
        return [np.sin(2*np.pi*s/48), np.cos(2*np.pi*s/48), np.sin(2*np.pi*w/7), np.cos(2*np.pi*w/7), float(w >= 5), float(dd in hol),
                np.sin(2*np.pi*dd.month/12), np.cos(2*np.pi*dd.month/12), float(s // 2 in (7, 8, 9, 16, 17, 18))]
    return f


def helper(name):
    Y, S = np.load(YP[name]).astype(np.float64), np.load(SP[name]); tot = Y.sum(2); di, si = np.nonzero(tot > 0)
    return dict(X=S["X"][:, :18].astype(np.float64), di=di, si=si, Sh=Y[di, si] / tot[di, si][:, None], st=START[name])


def xgb_fit(helpers, seeds=range(5)):
    hs = [helper(h) for h in helpers]; runs = []
    for s in seeds:
        pool = np.concatenate([h["X"] for h in hs]); q25, med, q75 = np.percentile(pool, [25, 50, 75], 0); scl = np.where(q75 - q25 < 1e-5, 1, q75 - q25)
        Xs, ys = [], []; rng = np.random.default_rng(s)
        for h in hs:
            Xc = np.clip((h["X"] - med) / scl, -8, 8); f = cal(h["st"]); Rc = Xc.shape[0]
            for k in rng.choice(len(h["di"]), 800, replace=False):
                Xs.append(np.hstack([Xc, np.repeat(np.array(f(h["di"][k], h["si"][k]))[None], Rc, 0)])); ys.append(h["Sh"][k] * Rc)
        mdl = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                               objective="reg:tweedie", n_jobs=4, random_state=s).fit(np.vstack(Xs), np.concatenate(ys))
        runs.append((mdl, med, scl))
    return runs


def xgb_shares(runs, Xlist, start, di, si, chunk=60):
    """Ensemble-mean shares for several zonings of one city at once. Xlist: list of (R_z, >=18) feature arrays."""
    ft = cal(start); keys = {}
    for k in range(len(di)): keys.setdefault(tuple(ft(di[k], si[k])), []).append(k)
    K = list(keys); KF = np.array(K); Xall = np.vstack([x[:, :18] for x in Xlist]).astype(np.float64)
    off = np.concatenate([[0], np.cumsum([len(x) for x in Xlist])]); out = [np.zeros((len(di), len(x))) for x in Xlist]
    for mdl, med, scl in runs:
        Xs = np.clip((Xall - med) / scl, -8, 8)
        for a in range(0, len(K), chunk):
            kk = KF[a:a + chunk]
            M = np.hstack([np.tile(Xs, (len(kk), 1)), np.repeat(kk, len(Xs), 0)])
            pr = np.clip(mdl.predict(M), 1e-9, None).reshape(len(kk), len(Xs))
            for z in range(len(Xlist)):
                pz = pr[:, off[z]:off[z + 1]]; pz = pz / pz.sum(1, keepdims=True)
                for j in range(len(kk)): out[z][keys[K[a + j]]] += pz[j] / len(runs)
    return out


# ---------------- saved neural predictions (final method = equal mean of eh and eo 10-run ensembles) ----------------
def _ens(fs): return norm(np.mean([np.load(f) for f in fs], 0).astype(np.float64))
def _fin(fe, fo): return 0.5 * _ens(fe) + 0.5 * _ens(fo)
def _F(pat): return [pat.format(r=r, s=r - 1) for r in range(1, 11)]


def neural(tag, cond):
    """cond 'N' (native helpers) or 'M' (scale-matched). Returns None if not saved."""
    O = "out_cal"
    if tag == "chicago":
        return _fin(*[_F("out/multi_chicago_from_nyc_for_chicago_p{r}+sf_for_chicago_p{r}_v" + h + "_seed{s}.npy") for h in ("eh", "eo")]) if cond == "M" else None
    if tag == "nyc":
        return _fin(*[_F("out/multi_nyc_from_chicago+sf_for_nyc_p{r}_v" + h + "_seed{s}.npy") for h in ("eh", "eo")]) if cond == "M" else None
    if tag == "sf":
        return _fin(*[[f"{O}/multi_sf_from_chicago+nyc_v{h}_seed{s}.npy" for s in range(10)] for h in ("eh", "eo")]) if cond == "N" else None
    nat = {"dc": "chicago+nyc+sf", "sf_zcta": "chicago+nyc", "dc_cluster": "chicago+nyc+sf", "austin": "chicago+nyc+sf"}[tag]
    mat = {"dc": "chicago+nyc+sf_for_dc_p{r}", "sf_zcta": "chicago+nyc_for_sf_zcta_p{r}",
           "dc_cluster": "chicago+nyc_for_dc_cluster_p{r}+sf_for_dc_cluster_p{r}", "austin": "chicago+nyc+sf_for_austin_p{r}"}[tag]
    if cond == "N": return _fin(*[[f"{O}/multi_{tag}_from_{nat}_v{h}_seed{s}.npy" for s in range(10)] for h in ("eh", "eo")])
    return _fin(*[_F(f"{O}/multi_{tag}_from_{mat}_v{h}_seed{{s}}.npy") for h in ("eh", "eo")])


def neural_final(tag):
    """The paper's final learned version at a target: scale-matched M where it exists, else native N."""
    m = neural(tag, "M"); return m if m is not None else neural(tag, "N")


def chi(tag): return np.mean([norm(np.load(f"out_cal/chi_{tag}_seed{s}.npy").astype(np.float64)) for s in range(10)], 0)


def coarse_membership(city, name):
    import geopandas as gpd
    src = open("s0_hetero.py", encoding="utf-8").read(); ns = {"np": np, "gpd": gpd, "MC": "../multicity/data",
        "SP": {k: v.replace(f"{HERE}/", "") for k, v in SP.items()}}
    exec(src[src.index("def coarse_membership"):src.index("def partitions")], ns)
    with contextlib.redirect_stdout(io.StringIO()):
        return ns["coarse_membership"](city, name)
