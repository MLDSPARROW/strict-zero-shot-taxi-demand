"""Austin as a new TARGET city (see improve/PROTOCOL_MORE_CITIES.md, written before this script ran).
  demand : RideAustin ride-hailing trips, 2016-06-04 to 2017-02-07 (Kaggle mexwell/rideaustin-data,
           911,057 rows; the original data.world source is gone). Pickup coordinates are already rounded
           to 0.01 degrees; each distinct (lat, lon) pair is a cell. A cell is kept as a region only if it
           received at least one trip per week on average (36 trips over 35.4 weeks), per the protocol
           addendum, giving 684 regions.
  map    : the notebook's build_static_features() on a 40x50 grid over the kept cells' bounding box,
           same OSM-retry logic as bench77/build_fine_features.py.
  regions: each kept cell is its own square region, side length derived from its lat/lon rounding step.
Output: multicity/data/austin_regions.geojson, austin_2016_cell_30min.npy, region_static_austin.npz
"""
import os, re, json, time
import numpy as np
import pandas as pd
import geopandas as gpd
import requests
from shapely.geometry import box

HERE = os.path.dirname(os.path.abspath(__file__))
D = f"{HERE}/data"
RAW = f"{D}/rideaustin/RideAustin_Weather.csv"
MIN_TRIPS_PER_WEEK = 1
STEP = 0.01  # degrees, matches the data's own coordinate rounding

# ---------------- trips ----------------
df = pd.read_csv(RAW, usecols=["started_on", "start_location_lat", "start_location_long"]).dropna()
t = pd.to_datetime(df["started_on"])
lat, lon = df["start_location_lat"].values, df["start_location_long"].values
in_austin = (lat > 29.5) & (lat < 30.9) & (lon > -98.3) & (lon < -97.0)
print(f"rows: {len(df)}, inside Austin bbox: {int(in_austin.sum())} (rest are GPS noise, dropped)", flush=True)
df, t, lat, lon = df[in_austin], t[in_austin], lat[in_austin], lon[in_austin]

t0 = t.min().normalize()
n_days = (t.max().normalize() - t0).days + 1
weeks = (t.max() - t.min()).days / 7
min_trips = int(np.ceil(weeks / MIN_TRIPS_PER_WEEK))
print(f"active span {t.min()} to {t.max()}, {weeks:.1f} weeks, cell threshold {min_trips} trips", flush=True)

lat_r, lon_r = np.round(lat, 2), np.round(lon, 2)
cell_key = pd.Series(list(zip(lat_r, lon_r)))
counts = cell_key.value_counts()
kept = sorted(counts[counts >= min_trips].index.tolist())
print(f"cells with >=1 trip: {counts.shape[0]}, kept (>= {min_trips} trips): {len(kept)}", flush=True)

idx = {k: i for i, k in enumerate(kept)}
keep_mask = cell_key.isin(idx).values
day = (t.dt.normalize() - t0).dt.days.values
slot = (t.dt.hour.values * 2 + (t.dt.minute.values >= 30)).astype(int)
rid = cell_key.map(idx).fillna(-1).astype(int).values
ok = keep_mask & (day >= 0) & (day < n_days) & (rid >= 0)
Y = np.zeros((n_days, 48, len(kept)), dtype=np.float32)
np.add.at(Y, (day[ok], slot[ok], rid[ok]), 1)
np.save(f"{D}/austin_2016_cell_30min.npy", Y)
print(f"Austin demand array {Y.shape}, trips kept: {int(Y.sum())} of {int(ok.sum())} in-grid rows", flush=True)

# ---------------- region polygons (each cell is its own STEP x STEP square, centred on its rounded coord) ----------------
half = STEP / 2
polys = [box(lo - half, la - half, lo + half, la + half) for (la, lo) in kept]
regions = gpd.GeoDataFrame({"rid": np.arange(len(kept)), "cell_lat": [k[0] for k in kept], "cell_lon": [k[1] for k in kept]},
                            geometry=polys, crs="EPSG:4326")
regions.to_file(f"{D}/austin_regions.geojson", driver="GeoJSON")
print(f"Austin regions geojson: {len(regions)} squares, side {STEP} deg", flush=True)

# ---------------- fine-grid map features (same notebook code as every other city) ----------------
fine_path = f"{D}/austin_fine_static.npz"
if not os.path.exists(fine_path):
    import osmnx as ox
    NB = json.load(open(os.path.join(HERE, "..", "kaggle-fix", "notebook.ipynb"), encoding="utf-8"))
    ns = {"np": np, "ox": ox, "GRID_ROWS": 40, "GRID_COLS": 50}
    c2 = "".join(NB["cells"][2]["source"])
    exec(re.search(r"def assign_cell\(.*?(?=\ndef |\Z)", c2, re.S).group(0), ns)
    c17 = "".join(NB["cells"][17]["source"]).replace("!pip -q install osmnx xgboost", "")
    c17 = c17[:c17.index("# Querying OSM for 8 POI categories")] if "# Querying OSM for 8 POI categories" in c17 else c17
    exec(c17, ns)
    ns["DOWNTOWN_QUERY"]["austin"] = "Downtown Austin, Austin, TX, USA"
    orig = ns["fetch_points"]
    DEFAULT_URL, DEFAULT_TIMEOUT = ox.settings.overpass_url, ox.settings.requests_timeout
    # overpass-api.de refuses requests without an identifying User-Agent/referer (HTTP 406); osmnx sends one.
    # overpass.osm.ch was dropped: it serves Switzerland only, which is why it returned empty results here.
    ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
                 "https://overpass.kumi.systems/api/interpreter"]
    HEADERS = {"User-Agent": ox.settings.http_user_agent, "referer": ox.settings.http_referer, "Accept-Language": "en"}

    def direct_fetch_one(north, south, east, west, tags, label, url):
        bb = f"({south},{west},{north},{east})"
        parts = []
        for k, v in tags.items():
            vals = [v] if isinstance(v, str) else v
            flt = f'["{k}"]' if v is True else f'["{k}"~"^({"|".join(vals)})$"]'
            parts += [f"node{flt}{bb};", f"way{flt}{bb};", f"relation{flt}{bb};"]
        q = f"[out:json][timeout:240];({''.join(parts)});out center;"
        r = requests.post(url, data={"data": q}, headers=HEADERS, timeout=300); r.raise_for_status()
        pts = [(e.get("lat", e.get("center", {}).get("lat")), e.get("lon", e.get("center", {}).get("lon"))) for e in r.json()["elements"]]
        return np.array([p for p in pts if p[0] is not None], dtype=np.float32).reshape(-1, 2)

    def direct_fetch(north, south, east, west, tags, label, url, tile=1):
        if tile == 1:
            out = direct_fetch_one(north, south, east, west, tags, label, url)
        else:
            lat_e, lon_e = np.linspace(south, north, tile + 1), np.linspace(west, east, tile + 1)
            parts = []
            for i in range(tile):
                for j in range(tile):
                    parts.append(direct_fetch_one(lat_e[i + 1], lat_e[i], lon_e[j + 1], lon_e[j], tags, f"{label}[{i},{j}]", url))
                    time.sleep(3)
            out = np.concatenate(parts, axis=0) if parts else np.empty((0, 2), dtype=np.float32)
        print(f"  {label}: {len(out)} features (direct Overpass query, tile={tile})", flush=True)
        return out

    CACHE_DIR = f"{HERE}/../osm_cache"; os.makedirs(CACHE_DIR, exist_ok=True)

    def strict_fetch(north, south, east, west, tags, label):
        cache_path = f"{CACHE_DIR}/{label.replace('/', '_')}.npy"
        if os.path.exists(cache_path):
            p = np.load(cache_path)
            print(f"  {label}: {len(p)} features (from local cache, no network used)", flush=True)
            return p
        for attempt in range(10):
            if attempt == 0:
                ox.settings.overpass_url, ox.settings.requests_timeout = DEFAULT_URL, DEFAULT_TIMEOUT
                try:
                    p = orig(north, south, east, west, tags, label)
                except Exception as e:
                    print(f"  {label}: osmnx default failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
                    p = np.empty((0, 2), dtype=np.float32)
            else:
                url = ENDPOINTS[(attempt - 1) % len(ENDPOINTS)]
                tile = 1 if attempt <= len(ENDPOINTS) else 2
                try:
                    p = direct_fetch(north, south, east, west, tags, label, url, tile=tile)
                except Exception as e:
                    print(f"  {label}: direct query via {url} (tile={tile}) failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
                    p = np.empty((0, 2), dtype=np.float32)
            if len(p):
                np.save(cache_path, p)
                return p
            wait = 60 * (1 + attempt // len(ENDPOINTS))
            print(f"  {label}: empty on attempt {attempt + 1}, waiting {wait}s before retry", flush=True)
            time.sleep(wait)
        raise RuntimeError(f"OSM layer {label} still empty after retries, refusing to build incomplete features")

    ns["fetch_points"] = strict_fetch
    ox.geocode(ns["DOWNTOWN_QUERY"]["austin"])
    minx, miny, maxx, maxy = regions.total_bounds
    lat_e, lon_e = np.linspace(miny, maxy, 41), np.linspace(minx, maxx, 51)
    static = ns["build_static_features"]("austin", lat_e, lon_e)
    assert static.shape == (40, 50, 16), f"unexpected shape {static.shape}"
    np.savez(fine_path, static=static, lat_edges=lat_e, lon_edges=lon_e)
fz = np.load(fine_path); static, lat_e, lon_e = fz["static"], fz["lat_edges"], fz["lon_edges"]
print("Austin fine static:", static.shape, flush=True)

# ---------------- region features (same recipe as every other city) ----------------
R, C = 40, 50
cells = gpd.GeoDataFrame({"cell": np.arange(R * C)}, geometry=[box(lon_e[j], lat_e[i], lon_e[j + 1], lat_e[i + 1])
                          for i in range(R) for j in range(C)], crs="EPSG:4326")
utm = regions.estimate_utm_crs()
reg_p, cells_p = regions[["rid", "geometry"]].to_crs(utm), cells.to_crs(utm)
inter = gpd.overlay(cells_p, reg_p, how="intersection"); inter["a"] = inter.geometry.area
W = np.zeros((len(regions), R * C)); np.add.at(W, (inter["rid"].values, inter["cell"].values), inter["a"].values)
area = reg_p.geometry.area.values; cover = W.sum(axis=1) / area
f = static.reshape(R * C, 16).astype(np.float64)
Wn = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-9)
dens = Wn @ np.expm1(f[:, :8]); other = Wn @ f[:, 8:]
busy = dens.sum(axis=1)
props = dens / np.clip(busy[:, None], 1e-9, None)
mix = -np.sum(np.where(props > 0, props * np.log(props + 1e-9), 0.0), axis=1)
feats = np.concatenate([np.log1p(dens), other[:, 0:3], np.log1p(busy)[:, None], mix[:, None], other[:, 5:8]], axis=1)
cen_km = np.stack([reg_p.geometry.centroid.x.values, reg_p.geometry.centroid.y.values], axis=1) / 1000.0
nbr = np.argsort(np.linalg.norm(cen_km[:, None] - cen_km[None], axis=2), axis=1)[:, 1:7]
contrast = feats[:, 11] - feats[:, 11][nbr].mean(axis=1)
X = np.concatenate([feats, np.log(area / np.median(area))[:, None], contrast[:, None], np.clip(cover, 0, 1)[:, None]], axis=1).astype(np.float32)
np.savez(f"{D}/region_static_austin.npz", X=X, rid=regions["rid"].values, centroid_km=cen_km, area_km2=area / 1e6, cover=cover)
print(f"Austin region features {X.shape}, median area {np.median(area)/1e6:.4f} km2, min cover {cover.min():.2f}", flush=True)
print("done", flush=True)
