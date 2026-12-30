"""S0 (PROTOCOL_V20.md, frozen before this script ran): heterogeneity statistic on the six old scale-matching cases.
Descriptive only. Uses map grids, public polygons, helper demand (for the reference density g0 and nothing else) and the
archived gains from results/scale_gain.txt. No target demand is read.
Usage (from improve/): python s0_hetero.py"""
import os, sys, numpy as np, geopandas as gpd
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
from shapely.geometry import box
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from scipy.optimize import minimize
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
B, MC, G = "../bench77/data", "../multicity/data", "../grid/data"
SP = {"chicago": f"{B}/region_static_chicago.npz", "nyc": f"{B}/region_static_nyc.npz", "sf": f"{MC}/region_static_sf.npz",
      "dc": f"{MC}/region_static_dc.npz", "austin": f"{MC}/region_static_austin.npz",
      "sf_zcta": f"{MC}/region_static_sf_zcta.npz", "dc_cluster": f"{MC}/region_static_dc_cluster.npz"}
YP = {"chicago": f"{B}/chicago_2021_ca_30min.npy", "nyc": f"{B}/nyc_2021_zone_30min.npy", "sf": f"{MC}/sf_2023_tract_30min.npy"}
GAIN = {"Chicago": 11.32, "DC clusters": 4.32, "NYC": 1.96, "Austin": 0.57, "SF ZIP": 4.06, "DC tracts": 1.47}
RATIO = {"Chicago": 20.97, "DC clusters": 9.69, "NYC": 6.07, "Austin": 3.02, "SF ZIP": 2.20, "DC tracts": 1.47}
# case: (target tag, target city grid, helpers, helpers re-aggregated in the M condition)
CASES = {"Chicago": ("chicago", "chicago", ["nyc", "sf"], ["nyc", "sf"]),
         "DC clusters": ("dc_cluster", "dc", ["chicago", "nyc", "sf"], ["nyc", "sf"]),
         "NYC": ("nyc", "nyc", ["chicago", "sf"], ["sf"]),
         "Austin": ("austin", "austin", ["chicago", "nyc", "sf"], ["sf"]),
         "SF ZIP": ("sf_zcta", "sf", ["chicago", "nyc"], ["nyc"]),
         "DC tracts": ("dc", "dc", ["chicago", "nyc", "sf"], ["sf"])}


def austin_grid():
    cache = "data/s0_grid_austin.npz"
    if os.path.exists(cache): return dict(np.load(cache))
    z = np.load(f"{MC}/austin_fine_static.npz"); st, la, lo = z["static"], z["lat_edges"], z["lon_edges"]; R, C = st.shape[:2]
    cells = gpd.GeoDataFrame({"cell": np.arange(R * C)}, geometry=[box(lo[j], la[i], lo[j + 1], la[i + 1]) for i in range(R) for j in range(C)], crs="EPSG:4326")
    reg = gpd.read_file(f"{MC}/austin_regions.geojson").sort_values("rid").reset_index(drop=True)
    utm = reg.estimate_utm_crs(); rp, cp = reg.to_crs(utm), cells.to_crs(utm)
    inter = gpd.overlay(cp, rp[["rid", "geometry"]], how="intersection"); ca = cp.area.values
    frac = np.zeros((len(reg), R * C), np.float32)
    np.add.at(frac, (inter.rid.values, inter.cell.values), (inter.area.values / ca[inter.cell.values]).astype(np.float32))
    out = {"X": st.reshape(R * C, -1).astype(np.float32), "frac": frac, "cell_km2": (ca / 1e6).astype(np.float32)}
    chk = (frac * out["cell_km2"]).sum(1) / np.load(SP["austin"])["area_km2"]
    print(f"austin grid built: zone area check median {np.median(chk):.3f} (min {chk.min():.3f})"); np.savez(cache, **out); return out


def grid(city):
    return austin_grid() if city == "austin" else dict(np.load(f"{G}/grid_{city}.npz"))


def coarse_membership(city, name):                       # same assignment as build_coarse_targets.py build_target
    src = open("build_coarse_targets.py", encoding="utf-8").read(); ns = {"np": np, "gpd": gpd, "M": MC}
    exec(src[src.index("def tracts"):src.index("def build_target")], ns)
    tr = ns["tracts"](city); area = np.load(SP[city])["area_km2"]; utm = tr.estimate_utm_crs(); trp = tr.to_crs(utm)
    U = ns["units"](city, tr, utm); ov = np.zeros((len(tr), len(U)))
    for j, geom in enumerate(U.geometry): ov[:, j] = trp.intersection(geom).area.values
    lab = ov.argmax(1); none = ov.max(1) <= 0
    if none.any():
        uc = np.stack([U.centroid.x, U.centroid.y], 1); tc = np.stack([trp.centroid.x, trp.centroid.y], 1)
        lab[none] = np.argmin(np.linalg.norm(tc[none][:, None] - uc[None], axis=2), 1)
    used = np.unique(lab); lab = np.searchsorted(used, lab); Mm = np.zeros((len(used), len(area))); Mm[lab, np.arange(len(area))] = 1
    a2 = Mm @ area; ref = np.load(SP[name])["area_km2"]; d = np.abs(a2 - ref).max()
    print(f"{name}: membership rebuilt, {len(used)} units, max area difference vs archived {d:.2e} km2 -> {'OK' if d < 1e-6 else 'FLAG'}")
    return Mm


def partitions(H, tag):                                  # same KMeans as aggregate_multi*.py / build_coarse_targets.py
    S = np.load(SP[H]); area, cen = S["area_km2"], S["centroid_km"]; out, flags = [], 0
    for r in range(1, 11):
        ref = np.load(f"data/agg/{H}_for_{tag}_p{r}_static.npz")["area_km2"]; K = len(ref)
        lab = KMeans(K, n_init=4, random_state=r).fit(cen, sample_weight=area).labels_
        Mm = np.zeros((lab.max() + 1, len(area))); Mm[lab, np.arange(len(area))] = 1; Mm = Mm[Mm.sum(1) > 0]
        a2 = Mm @ area; ok = len(a2) == len(ref) and np.abs(np.sort(a2) - np.sort(ref)).max() < 1e-6
        flags += not ok; out.append(Mm)
    print(f"{H}_for_{tag}: 10 partitions rebuilt, {10 - flags} of 10 match the saved block areas{'' if not flags else '  FLAG'}")
    return out


def zone_stats(A, Xs, beta):
    """A: zones x cells (frac * km2); Xs: standardised cell features. Returns J, D, zone mean features, log area, g0 mass."""
    keep = A.sum(1) > 0; A = A[keep]; W = A / A.sum(1, keepdims=True); g = Xs @ beta
    m = g.max(); J = np.log(W @ np.exp(g - m)) + m - W @ g
    xb = W @ Xs; D = (W @ (Xs ** 2) - xb ** 2).sum(1)
    mass = A @ np.exp(g - m)
    return J, np.maximum(D, 0), xb, np.log(A.sum(1)), mass / mass.sum()


def fit_g0(As, qs, Xs):
    """Multinomial likelihood of helper year-total shares; shares proportional to A exp(beta'x); helpers weighted equally."""
    def f(beta):
        g = Xs @ beta; m = g.max(); e = np.exp(g - m); L, grad = 0.01 * beta @ beta, 0.02 * beta
        for A, q in zip(As, qs):
            mu = A @ e; Mx = A @ (e[:, None] * Xs); tot = mu.sum()
            L += (-(q * np.log(np.maximum(mu, 1e-300))).sum() + np.log(tot)) / len(As)
            grad += (-(q[:, None] * Mx / np.maximum(mu, 1e-300)[:, None]).sum(0) + Mx.sum(0) / tot) / len(As)
        return L, grad
    r = minimize(f, np.zeros(Xs.shape[1]), jac=True, method="L-BFGS-B"); return r.x, r.fun


print("S0: heterogeneity statistic (PROTOCOL_V20). dS > 0 means scale matching should reduce the aggregation error.\n")
rows = {}
for case, (tag, city, helpers, merged) in CASES.items():
    cities = [city] + helpers; GR = {c: grid(c) for c in cities}
    cov = np.concatenate([GR[c]["X"][GR[c]["frac"].sum(0) > 0] for c in cities]).astype(np.float64)
    mu_, sd_ = cov.mean(0), np.where(cov.std(0) < 1e-9, 1, cov.std(0))
    Xs = {c: (GR[c]["X"].astype(np.float64) - mu_) / sd_ for c in cities}
    Anat = {c: GR[c]["frac"].astype(np.float64) * GR[c]["cell_km2"][None] for c in cities}
    # reference density g0 on the helpers' native zones (helper demand only)
    allX = np.concatenate([Xs[h] for h in helpers]); off = np.cumsum([0] + [Xs[h].shape[0] for h in helpers])
    As = []; qs = []
    for k, h in enumerate(helpers):
        A = np.zeros((Anat[h].shape[0], allX.shape[0])); A[:, off[k]:off[k + 1]] = Anat[h]; As.append(A)
        y = np.load(YP[h]).astype(np.float64).sum((0, 1)); qs.append(y / y.sum())
    beta, loss = fit_g0(As, qs, allX)
    # target zoning
    if tag in ("sf_zcta", "dc_cluster"): AT = coarse_membership(city, tag) @ Anat[city]
    else: AT = Anat[city]
    JT, DT, xT, laT, pT = zone_stats(AT, Xs[city], beta)
    # helper zonings per condition
    part = {h: partitions(h, tag) for h in merged}
    res = {}
    for cond in ("N", "M"):
        Js, Ds, Xr = [], [], []
        for h in helpers:
            zs = [Anat[h]] if (cond == "N" or h not in merged) else [Mm @ Anat[h] for Mm in part[h]]
            for A in zs:
                J, D, xb, la, _ = zone_stats(A, Xs[h], beta); Js.append(J); Ds.append(D); Xr.append(np.hstack([xb, la[:, None]]))
        Xr, Js, Ds = np.vstack(Xr), np.concatenate(Js), np.concatenate(Ds); XT = np.hstack([xT, laT[:, None]])
        Jh = Ridge(alpha=1.0).fit(Xr, Js).predict(XT); Dh = Ridge(alpha=1.0).fit(Xr, Ds).predict(XT)
        b = Jh - JT; S = np.log((pT * np.exp(b - b.max())).sum()) + b.max() - (pT * b).sum()
        e = DT - Dh; SD = 0.5 * ((pT * e ** 2).sum() - (pT * e).sum() ** 2)
        res[cond] = (S, SD, Js.mean(), Ds.mean())
    rows[case] = {"dS": res["N"][0] - res["M"][0], "dSD": res["N"][1] - res["M"][1]}
    print(f"{case:12s} g0 helper loss {loss:.4f} | target zones: mean J {JT.mean():.4f}, mean D {DT.mean():.3f} | "
          f"helper zones mean J N {res['N'][2]:.4f} M {res['M'][2]:.4f} | S_N {res['N'][0]:.5f} S_M {res['M'][0]:.5f} dS {rows[case]['dS']:+.5f} | "
          f"S_D N {res['N'][1]:.4f} M {res['M'][1]:.4f} dS_D {rows[case]['dSD']:+.4f}\n")

names = list(CASES); g = [GAIN[c] for c in names]
print("===== READING (descriptive; six cases cannot decide anything) =====")
print(f"{'case':12s} {'gain %':>7s} {'area ratio':>10s} {'dS (model)':>11s} {'dS_D (dispersion)':>18s}")
for c in names: print(f"{c:12s} {GAIN[c]:7.2f} {RATIO[c]:10.2f} {rows[c]['dS']:+11.5f} {rows[c]['dSD']:+18.4f}")
for lab, key in (("area ratio", None), ("dS (model-based)", "dS"), ("dS_D (model-free)", "dSD")):
    v = [RATIO[c] for c in names] if key is None else [rows[c][key] for c in names]
    rho = spearmanr(v, g).correlation; pos = sum(x > 0 for x in v) if key else 6
    print(f"   Spearman rho with gain: {lab:20s} {rho:+.2f}   positive in {pos} of 6")
pos = sum(rows[c]["dS"] > 0 for c in names); rho = spearmanr([rows[c]["dS"] for c in names], g).correlation
print(f"Protocol reading (primary dS): {'SUPPORTIVE' if pos >= 5 and rho >= 0.71 else 'NOT SUPPORTIVE'} (needs dS > 0 in >= 5 of 6 and rho >= +0.71)")
