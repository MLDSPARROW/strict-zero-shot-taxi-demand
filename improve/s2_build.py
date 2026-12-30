"""S2 of PROTOCOL_V21.md (frozen before this script ran): nested development zonings of SF and DC (area-weighted KMeans of
tract centroids, K = R/2, R/4, R/8, R/16, random_state 0-4) and held-out Austin merged squares (2x2, 3x3, 4x4 cells).
Zone features = `feats` of aggregate.py on Mm @ frac; components (POI counts, jobs, residents, rail, area, enplanements) are
exact sums over member units. Austin trips are NOT read here (only inside S5). Run from improve/. Output: data/s2/*.npz."""
import os, sys, numpy as np, geopandas as gpd
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
from sklearn.cluster import KMeans
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
src = open("aggregate.py", encoding="utf-8").read(); ns = {}
exec(src[:src.index("# check: the formula")], ns); feats, SP, G = ns["feats"], ns["SP"], ns["G"]
MC = "../multicity/data"; SP.setdefault("dc", f"{MC}/region_static_dc.npz"); SP["austin"] = f"{MC}/region_static_austin.npz"
YP = {"sf": f"{MC}/sf_2023_tract_30min.npy", "dc": f"{MC}/dc_2021_tract_30min.npy"}
os.makedirs("data/s2", exist_ok=True)
COMP = ["food", "retail", "office", "transit", "education", "health", "leisure", "civic", "jobs", "residents", "rail", "area", "enplanements"]


def components(city):
    S = np.load(SP[city]); E = np.load(f"data/extra_{city}.npz")
    cnt = np.expm1(S["X"][:, :8].astype(np.float64)) * S["area_km2"][:, None]
    return np.column_stack([cnt, E["jobs"], E["res"], E["rail"], S["area_km2"], np.load(f"data/enpl_{city}.npy").astype(np.float64)])


def grid(city):
    if city == "austin":
        g = np.load("data/s0_grid_austin.npz"); return g["frac"], g["cell_km2"], g["X"]
    g = np.load(f"{G}/grid_{city}.npz"); return g["frac"], g["cell_km2"], g["X"]


def save(name, city, Mm, kind, level, fam):
    S = np.load(SP[city]); area = S["area_km2"]; frac, ckm, Xg = grid(city)
    a2 = Mm @ area; cen = (Mm @ (S["centroid_km"] * area[:, None])) / a2[:, None]
    X2 = feats(Mm @ frac, ckm, Xg, a2, cen); C2 = Mm @ components(city)
    np.savez(f"data/s2/{name}.npz", Mm=Mm, X=X2, area_km2=a2, centroid_km=cen, comp=C2, city=city, kind=kind, level=level, fam=fam)
    return len(a2), np.median(a2)


log = open("../results/s2_build.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")


say("S2 BUILD (PROTOCOL_V21). Identity checks: features of the identity zoning vs the archived region features (first 18).")
for city in ["sf", "dc", "austin"]:
    S = np.load(SP[city]); R = len(S["area_km2"]); frac, ckm, Xg = grid(city)
    Xi = feats(frac, ckm, Xg, S["area_km2"], S["centroid_km"]); d = np.abs(Xi[:, :18] - S["X"][:, :18])
    say(f"{city}: {R} units, identity feature max abs diff {d.max():.4f} (median {np.median(d):.5f})")

for city in ["sf", "dc"]:                                   # Amendment 1: true hierarchies (each level merges the level below)
    S = np.load(SP[city]); area, cen0 = S["area_km2"], S["centroid_km"]; R = len(area)
    Y = np.load(YP[city]).astype(np.float64); tot = Y.sum()
    for fam in range(5):
        Mm_prev = np.eye(R)
        for lev, div in enumerate([2, 4, 8, 16], 1):
            K = int(round(R / div)); a_prev = Mm_prev @ area; c_prev = (Mm_prev @ (cen0 * area[:, None])) / a_prev[:, None]
            lab = KMeans(K, n_init=4, random_state=fam).fit(c_prev, sample_weight=a_prev).labels_
            used = np.unique(lab); lab = np.searchsorted(used, lab); P = np.zeros((len(used), len(a_prev))); P[lab, np.arange(len(a_prev))] = 1
            Mm = P @ Mm_prev; assert np.allclose(Mm.sum(0), 1)
            n, med = save(f"{city}_L{lev}_f{fam}", city, Mm, "nested", lev, fam)
            kept = (Y.reshape(-1, R) @ Mm.T).sum() / tot
            say(f"{city} family {fam} level R/{div}: {n} zones, median area {med:.2f} km2, trips kept {kept:.6f}")
            Mm_prev = Mm

g = gpd.read_file(f"{MC}/austin_regions.geojson").sort_values("rid").reset_index(drop=True)
S = np.load(SP["austin"]); assert len(g) == len(S["area_km2"]) and (g["rid"].values == S["rid"]).all()
row = np.round((g["cell_lat"].values - g["cell_lat"].min()) / 0.01).astype(int)
col = np.round((g["cell_lon"].values - g["cell_lon"].min()) / 0.01).astype(int)
for k in (2, 3, 4):
    key = (row // k) * 10000 + (col // k); used, lab = np.unique(key, return_inverse=True)
    Mm = np.zeros((len(used), len(key))); Mm[lab, np.arange(len(key))] = 1
    n, med = save(f"austin_sq{k}", "austin", Mm, "heldout", k, 0)
    say(f"austin merged {k}x{k}: {n} zones (from {len(key)} cells), median area {med:.2f} km2; trips not read (held out)")
say("done")
