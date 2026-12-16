# -*- coding: utf-8 -*-
import argparse
import json
import math
import re
import sqlite3
import struct
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import skew

# define
DEFAULT_BASE = Path(__file__).resolve().parent
RANDOM_STATE = 42
FACILITY_TYPES = ["hospital", "clinic", "school"]
KOTA_LIST = ["Jakarta Barat", "Jakarta Pusat", "Jakarta Selatan", "Jakarta Timur", "Jakarta Utara"]
KOTA_KEYS = {"jakartabarat": "Jakarta Barat", "jakartapusat": "Jakarta Pusat",
             "jakartaselatan": "Jakarta Selatan", "jakartatimur": "Jakarta Timur",
             "jakartautara": "Jakarta Utara"}
LABELS_3 = ["Baik", "Menengah", "Tinjau"]          # aksesibilitas tinggi → rendah
GRID_FILE = "pop_grid_dki_jakarta.parquet"
SIM_SUBDIR = "simulasi_sparse"

# Router 
REGIME_HD, REGIME_SP = "HIGH_DENSITY", "SPARSE_DISPERSED"
DENSITY_THRESHOLD = 3000.0          # jiwa/km² (effective_pop_density)
ROAD_DENSITY_MIN = 5.0              # km/km²
ROAD_REACH_MIN = 0.95               # proporsi penduduk yang bisa reach ketiga jenis fasilitas lewat road network
SDI_THRESHOLD = 0.65
SDI_K = 8                           # rata-rata jarak ke 8 nearest neighbor antar pixel berpenghuni
SDI_ISO_SCALE_KM = 0.60             # kalau rata-rata jarak 8-NN sampai 0,6 km → dianggap terisolasi penuh (iso = 1)
INHABITED_MIN_POP = 1.0             # pixel 100 m dengan ≥ 1 jiwa baru dihitung "pixel berpenghuni" (sisanya dianggap kosong)
PIXEL_AREA_KM2 = 0.01               # definisinya sama dengan effective_area_km2 di Data_Test_2.py

# E2SFCA 
D0_URBAN = {"school": 1.0, "clinic": 2.0, "hospital": 5.0}      # km
D0_SPARSE = {"school": 3.0, "clinic": 6.0, "hospital": 15.0}    # km
CAPACITY = {"hospital": 10.0, "clinic": 3.0, "school": 1.0}
E2SFCA_WEIGHTS = {"hospital": 1 / 3, "clinic": 1 / 3, "school": 1 / 3}
E2SFCA_CHUNK = 256

COVERAGE_RADII_KM = {"school": 0.5, "clinic": 1.0, "hospital": 2.5}
SPARSE_RADIUS_FACTOR = 3.0          # sama dengan rasio D0_SPARSE / D0_URBAN
COVERAGE_RULE = "all"
DIST_COLS = {"school": "dist_sekolah_km", "clinic": "dist_klinik_km", "hospital": "dist_rs_km"}

# network
SPEED_PRIMARY, SPEED_SECONDARY, SPEED_LOCAL = 40.0, 30.0, 20.0          # km/h
HW_PRIMARY = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"}
HW_SECONDARY = {"secondary", "secondary_link", "tertiary", "tertiary_link"}
SNAP_SPEED_KMH = 20.0               # kecepatan akses dari grid/fasilitas ke node jalan terdekat
DETOUR_FACTOR = 1.30                # grid yang terputus dari road network utama: jarak lurus × faktor detour
FALLBACK_SPEED_KMH = 25.0           # grid yang terputus dari road network utama: kecepatan rata-rata
SEG_MAX_KM = 0.05                   # untuk road density, jalan dipotong jadi segmen ≤50 m lalu dimasukkan ke Kelurahan

# evaluation
DEFAULT_K = 3
N_STABILITY_SEEDS = 10
BOOTSTRAP_FRAC = 0.9
HD_FEATURES = {"e2sfca_score": +1, "nearest_network_dist_km": -1, "blind_share_pct": -1}
HDB_MIN_CLUSTER_SIZE, HDB_MIN_SAMPLES = 15, 5
LISA_K, LISA_PERMUTATIONS, LISA_ALPHA, LISA_MIN_UNITS = 6, 999, 0.05, 5
LISA_TO_LABEL = {"HH": "Baik", "HL": "Menengah", "LH": "Menengah", "LL": "Tinjau"}
IF_CONTAMINATION, N_PRIORITY = 0.1, 5

# --simulate-sparse 
SIM_DEFAULT_FRAC = 0.15
SIM_CELLS_PER_SETTLEMENT = 90       # tiap 90 pixel disisakan 1 seed permukiman
SIM_SETTLE_R_KM = 0.25
SIM_ISOLATED_SHARE = 0.04
SIM_TARGET_CELL_POP = 18.0          # rata-rata penduduk per pixel permukiman → effective density ≈1.800 jiwa/km² (<3.000)
SIM_FACILITY_KEEP = {"hospital": 0.5, "clinic": 0.25, "school": 0.25}   # proporsi fasilitas yang dipertahankan di area sparse sintetis


def banner(t):
    print("\n" + "=" * 76 + f"\n{t}\n" + "=" * 76, flush=True)


def kota_of(v):
    k = re.sub(r"[^a-z0-9]", "", str(v).lower())
    for key, name in KOTA_KEYS.items():
        if k.endswith(key):
            return name
    return None


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def _num(s, default=np.nan):
    return pd.to_numeric(s, errors="coerce").fillna(default) if isinstance(s, pd.Series) else s




_ENV_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


def _parse_wkb(buf, off=0):
    bo = "<" if buf[off] == 1 else ">" 
    off += 1 
    # tuple
    (gtype,) = struct.unpack_from(bo + "I", buf, off)
    off += 4
    has_z = bool(gtype & 0x80000000) or (1000 <= gtype % 4000 < 2000) or gtype % 4000 >= 3000
    has_m = bool(gtype & 0x40000000) or (2000 <= gtype % 4000 < 3000) or gtype % 4000 >= 3000
    base = (gtype & 0x0FFFFFFF) % 1000
    nd = 2 + has_z + has_m 

    def pt():
        nonlocal off
        v = struct.unpack_from(bo + "d" * nd, buf, off)
        off += 8 * nd
        return [v[0], v[1]]

    def seq():
        nonlocal off
        (n,) = struct.unpack_from(bo + "I", buf, off)
        off += 4
        return [pt() for _ in range(n)]

    def rings():
        nonlocal off
        (n,) = struct.unpack_from(bo + "I", buf, off)
        off += 4
        return [seq() for _ in range(n)]

    if base == 1:
        return {"type": "Point", "coordinates": pt()}, off
    if base == 2:
        return {"type": "LineString", "coordinates": seq()}, off
    if base == 3:
        return {"type": "Polygon", "coordinates": rings()}, off
    if base in (4, 5, 6):
        (n,) = struct.unpack_from(bo + "I", buf, off)
        off += 4
        parts = []
        for _ in range(n):
            g, off = _parse_wkb(buf, off)
            parts.append(g["coordinates"])
        return {"type": {4: "MultiPoint", 5: "MultiLineString", 6: "MultiPolygon"}[base], "coordinates": parts}, off
    raise ValueError(f"Not Support WKB : {gtype}")


def gpkg_blob_to_geojson(blob):
    if blob is None:
        return None
    b = bytes(blob)
    if b[:2] != b"GP":
        raise ValueError("bukan GeoPackage geometry binary")
    flags = b[3]
    if (flags >> 4) & 1:
        return None
    geom, _ = _parse_wkb(b, 8 + _ENV_BYTES[(flags >> 1) & 0b111])
    return geom


def read_gpkg_layer(path: Path, layer=None):
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        if layer is None:
            layer = con.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features'").fetchone()[0]
        row = con.execute("SELECT column_name, srs_id FROM gpkg_geometry_columns WHERE table_name=?",
                          (layer,)).fetchone()
        if row is None:
            raise ValueError(f"{path.name} tidak ada layer '{layer}'")
        gcol, srs = row
        df = pd.read_sql_query(f'SELECT * FROM "{layer}"', con)
    finally:
        con.close()
    geoms = [gpkg_blob_to_geojson(b) for b in df[gcol]]
    df = df.drop(columns=[gcol] + (["fid"] if "fid" in df.columns else []))
    return df, geoms, srs


def gpkg_layers(path: Path):
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        return [r[0] for r in con.execute("SELECT table_name FROM gpkg_contents")]
    finally:
        con.close()


def _clean_json_value(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if v is pd.NA or v is pd.NaT:
        return None
    return v


def write_geojson(path: Path, df: pd.DataFrame, geoms):
    feats = [{"type": "Feature", "properties": {k: _clean_json_value(v) for k, v in rec.items()}, "geometry": g}
             for rec, g in zip(df.to_dict(orient="records"), geoms)]
    fc = {"type": "FeatureCollection", "name": path.stem,
          "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}}, "features": feats}
    path.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [to_jsonable(v) for v in o.tolist()]
    return _clean_json_value(o)



# Read Dataset
def load_inputs(base: Path):
    banner("[1] Read Dataset (Data_test.py / Data_Test_2.py / Data_test_3.py)")
    bpath = base / "Data" / "jakarta_barat_2026.geojson"
    ppath = base / "Output" / "02_population.gpkg"
    pcsv = base / "Output" / "02_population.csv"
    fpath = base / "Output" / "dki_facilities_clean.gpkg"
    cpath = base / "Output" / "dki_facility_counts.csv"
    for p in (bpath, fpath):
        if not p.exists():
            sys.exit(f"Not found input: {p}")
    if not ppath.exists() and not pcsv.exists():
        sys.exit(f"Not found populations: {ppath} / {pcsv}")

    fc = json.loads(bpath.read_text(encoding="utf-8"))
    props = pd.DataFrame([f.get("properties") or {} for f in fc["features"]])
    geoms = [f.get("geometry") for f in fc["features"]]
    props["area_id"] = [None if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v).strip()
                        for v in props.get("KDEPUM", pd.Series([None] * len(props)))]
    props["kota"] = props.get("WADMKK", pd.Series([None] * len(props))).map(kota_of)
    ok = props["area_id"].notna() & (props["area_id"] != "") & props["kota"].notna() & pd.Series(
        [g is not None for g in geoms])
    dropped = props.loc[~ok, "NAMOBJ"].tolist() if "NAMOBJ" in props else []
    if dropped:
        print(f" dropped{len(dropped)} KDEPUM / buka 5 kota polygon: {dropped}")
    keep_idx = np.flatnonzero(ok.to_numpy())
    kel = props.iloc[keep_idx].reset_index(drop=True)
    kel_geom = [geoms[i] for i in keep_idx]
    if kel["area_id"].duplicated().any():
        dup = kel["area_id"].duplicated(keep="first").to_numpy()
        print(f" area_id duplikat {int(dup.sum())}, simpan satu aja")
        kel_geom = [g for g, d in zip(kel_geom, dup) if not d]
        kel = kel[~dup].reset_index(drop=True)
    kel["kelurahan"] = kel.get("NAMOBJ", kel["area_id"]).fillna(kel["area_id"]).astype(str)
    kel["kecamatan"] = kel.get("WADMKC", pd.Series([""] * len(kel))).fillna("").astype(str)

    if ppath.exists():
        pop, _pg, srs = read_gpkg_layer(ppath, "population" if "population" in gpkg_layers(ppath) else None)
    else:
        pop = pd.read_csv(pcsv, dtype={"area_id": str}, encoding="utf-8-sig")
    pop["area_id"] = pop["area_id"].map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v))
                                        else str(v).strip())
    pcols = ["area_id", "P_i", "n_valid_px", "area_km2", "effective_area_km2", "pop_density_per_km2",
             "effective_pop_density", "cen_lon", "cen_lat", "pw_lon", "pw_lat"]
    miss = [c for c in pcols if c not in pop.columns]
    if miss:
        sys.exit(f"02_population kurang field: {miss}")
    pop = pop[pop["area_id"].notna()][pcols].drop_duplicates("area_id")
    kel = kel.merge(pop, on="area_id", how="left")
    for c in pcols[1:]:
        kel[c] = pd.to_numeric(kel[c], errors="coerce")
    if kel["area_km2"].isna().any():
        kel["area_km2"] = kel["area_km2"].fillna(pd.to_numeric(kel.get("LUASWH"), errors="coerce"))
    kel["P_i"] = kel["P_i"].fillna(0.0)
    kel["effective_pop_density"] = kel["effective_pop_density"].fillna(0.0)
    for a, b in (("pw_lon", "cen_lon"), ("pw_lat", "cen_lat")):
        kel[a] = kel[a].fillna(kel[b])

    # Fasilitas
    fac, fgeom, fsrs = read_gpkg_layer(fpath, "facilities" if "facilities" in gpkg_layers(fpath) else None)
    if fsrs not in (4326, None):
        sys.exit(f"layer fasilitas harusnya EPSG:4326, tapi srs_id={fsrs}")
    keep = [i for i, g in enumerate(fgeom) if g and g["type"] == "Point"]
    fac = fac.iloc[keep].reset_index(drop=True)
    fac["lon"] = [fgeom[i]["coordinates"][0] for i in keep]
    fac["lat"] = [fgeom[i]["coordinates"][1] for i in keep]
    fac["category"] = fac["category"].astype(str).str.lower()
    fac = fac[fac["category"].isin(FACILITY_TYPES)].reset_index(drop=True)
    fac["merged_count"] = pd.to_numeric(fac.get("merged_count", 1), errors="coerce").fillna(1).clip(lower=1)
    fac["area_id"] = fac["area_id"].map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v))
                                        else str(v).strip())
    if "name" not in fac.columns:
        fac["name"] = None

    if cpath.exists():
        cnt = pd.read_csv(cpath, dtype={"area_id": str}, encoding="utf-8-sig")
        cnt = cnt[cnt["area_id"].notna()].drop_duplicates("area_id")
    else:
        cnt = (fac.groupby(["area_id", "category"]).size().unstack(fill_value=0)
               .reindex(columns=FACILITY_TYPES, fill_value=0).add_prefix("n_").reset_index())
    kel = kel.merge(cnt[["area_id"] + [f"n_{c}" for c in FACILITY_TYPES if f"n_{c}" in cnt.columns]],
                    on="area_id", how="left")
    for c in FACILITY_TYPES:
        kel[f"n_{c}"] = pd.to_numeric(kel.get(f"n_{c}", 0), errors="coerce").fillna(0).astype(int)
    kel["n_facilities"] = kel[[f"n_{c}" for c in FACILITY_TYPES]].sum(axis=1)

    print(f" Kelurahan: {len(kel)} (kota: {kel['kota'].value_counts().to_dict()})")
    print(f" population ΣP_i = {kel['P_i'].sum():,.0f}; median effective_pop_density "
          f"{kel['effective_pop_density'].median():,.0f} people/km²")
    print(f" Fasilitas: {len(fac)} ({fac['category'].value_counts().to_dict()}); merged_count>1: "
          f"{int((fac['merged_count'] > 1).sum())}")
    return kel, kel_geom, fac



# WorldPop 100 m 
def _geom_bounds(geoms):
    xs, ys = [], []

    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for p in c:
                walk(p)

    for g in geoms:
        if g:
            walk(g["coordinates"])
    return min(xs), min(ys), max(xs), max(ys)


def read_worldpop_window(path: Path, bounds, pad_deg=0.002):
    try:
        import rasterio
        from rasterio.windows import Window, from_bounds
    except ImportError:
        sys.exit("Butuh rasterio buat baca raster WorldPop: pip install rasterio")
    with rasterio.open(path) as src:
        if src.crs is not None and src.crs.to_epsg() not in (None, 4326):
            sys.exit(f"Grid WorldPop harusnya EPSG:4326, aktualnya {src.crs}")
        minx, miny, maxx, maxy = bounds
        win = from_bounds(minx - pad_deg, miny - pad_deg, maxx + pad_deg, maxy + pad_deg, transform=src.transform)
        win = win.round_offsets().round_lengths().intersection(Window(0, 0, src.width, src.height))
        arr = src.read(1, window=win).astype("float64")
        tr = src.window_transform(win)
        return arr, (tr.a, tr.b, tr.c, tr.d, tr.e, tr.f), src.nodata


def rasterize_ids(geoms, shape, transform):
    from rasterio import features
    from rasterio.transform import Affine
    shapes = [(g, i + 1) for i, g in enumerate(geoms) if g]
    return features.rasterize(shapes, out_shape=shape, transform=Affine(*transform),
                              fill=0, all_touched=False, dtype="int32")


def local_xy(lon, lat, proj):
    lon = np.asarray(lon, dtype="float64")
    lat = np.asarray(lat, dtype="float64")
    return np.c_[(lon - proj["lon0"]) * proj["kx"], (lat - proj["lat0"]) * proj["ky"]]


def xy_to_lonlat(x, y, proj):
    return proj["lon0"] + np.asarray(x) / proj["kx"], proj["lat0"] + np.asarray(y) / proj["ky"]


def build_pop_grid(kel, kel_geom, worldpop: Path, reader=None):
    banner("WorldPop 100 m population network")
    reader = reader or read_worldpop_window
    bounds = _geom_bounds(kel_geom)
    arr, tr, nodata = reader(worldpop, bounds)
    ids = rasterize_ids(kel_geom, arr.shape, tr)
    n_px_all = np.bincount(ids.ravel(), minlength=len(kel) + 1)[1:]
    valid = (ids > 0) & np.isfinite(arr) & (arr > 0)
    if nodata is not None:
        valid &= arr != nodata
    rr, cc = np.nonzero(valid)
    a, _, c0, _, e, f0 = tr
    lon = c0 + (cc + 0.5) * a
    lat = f0 + (rr + 0.5) * e
    pop = arr[rr, cc]
    owner = ids[rr, cc] - 1
    proj = {"lon0": float(lon.mean()), "lat0": float(lat.mean()),
            "kx": float(111.320 * np.cos(np.radians(lat.mean()))), "ky": 110.574}
    P = local_xy(lon, lat, proj)
    grid = pd.DataFrame({
        "lat": np.round(lat, 6), "lon": np.round(lon, 6),
        "x_km": P[:, 0], "y_km": P[:, 1], "pop_val": pop,
        "kelurahan_id": kel["area_id"].to_numpy()[owner],
        "kelurahan": kel["kelurahan"].to_numpy()[owner],
        "kota": kel["kota"].to_numpy()[owner],
    })
    print(f"  Raster window {arr.shape[1]}×{arr.shape[0]}, resolusi {a:.6f}°; pixel berpenghuni {len(grid):,}; "
          f"total penduduk grid {pop.sum():,.0f} (ΣP_i = {kel['P_i'].sum():,.0f})")
    raster = {"ids": ids, "transform": tr, "n_px_all": n_px_all, "pixel_deg": float(a)}
    return grid, proj, raster


# 3b. --simulate-sparse: sintesis permukiman sparse/dispersed ala pinggiran kota
def simulate_sparse(grid, kel, proj, frac, seed):
    banner(f"[2b] --simulate-sparse: {frac:.0%} Kelurahan paling pinggir disintesis jadi permukiman sparse/dispersed")
    rng = np.random.default_rng(seed)
    w = grid["pop_val"].to_numpy()
    cx, cy = np.average(grid["x_km"], weights=w), np.average(grid["y_km"], weights=w)
    k_xy = local_xy(kel["pw_lon"], kel["pw_lat"], proj)
    dist = np.hypot(k_xy[:, 0] - cx, k_xy[:, 1] - cy)
    n_sel = max(1, int(round(frac * len(kel))))
    sel_ids = set(kel["area_id"].to_numpy()[np.argsort(-dist)[:n_sel]])
    keep = np.ones(len(grid), dtype=bool)
    newpop = w.copy()
    for aid, sub in grid[grid["kelurahan_id"].isin(sel_ids)].groupby("kelurahan_id"):
        idx = sub.index.to_numpy()
        xy = sub[["x_km", "y_km"]].to_numpy()
        p = sub["pop_val"].to_numpy()
        n_seeds = max(1, int(round(len(idx) / SIM_CELLS_PER_SETTLEMENT)))
        seeds = rng.choice(len(idx), size=min(n_seeds, len(idx)), replace=False, p=p / p.sum())
        d = np.min(np.hypot(xy[:, None, 0] - xy[None, seeds, 0], xy[:, None, 1] - xy[None, seeds, 1]), axis=1)
        settle = d <= SIM_SETTLE_R_KM
        rest = np.flatnonzero(~settle)
        iso = rng.choice(rest, size=int(round(SIM_ISOLATED_SHARE * len(idx))), replace=False) if len(rest) else []
        scale = min(1.0, SIM_TARGET_CELL_POP / max(np.median(p[settle]), 1e-9))
        newpop[idx[settle]] = p[settle] * scale
        newpop[idx[iso]] = rng.uniform(1.0, 6.0, size=len(iso))
        drop = np.ones(len(idx), dtype=bool)
        drop[settle] = False
        drop[np.asarray(iso, dtype=int)] = False
        keep[idx[drop]] = False
    out = grid.assign(pop_val=newpop)[keep].reset_index(drop=True)
    print(f"  Area sparse sintetis: {len(sel_ids)} Kelurahan; grid {len(grid):,} → {len(out):,} pixel berpenghuni; "
          f"penduduk {w.sum():,.0f} → {out['pop_val'].sum():,.0f}")
    return out, sorted(sel_ids)


def thin_facilities(fac, kel, sim_ids, seed):
    rng = np.random.default_rng(seed + 1)
    inside = fac["area_id"].isin(set(sim_ids)).to_numpy()
    keep_p = fac["category"].map(SIM_FACILITY_KEEP).fillna(1.0).to_numpy()
    keep = ~inside | (rng.random(len(fac)) < keep_p)
    out = fac[keep].reset_index(drop=True)
    cnt = out[out["area_id"].isin(set(sim_ids))].groupby(["area_id", "category"]).size().unstack(fill_value=0)
    m = kel["area_id"].isin(set(sim_ids))
    for c in FACILITY_TYPES:
        kel.loc[m, f"n_{c}"] = kel.loc[m, "area_id"].map(cnt[c] if c in cnt.columns else {}).fillna(0).astype(int)
    kel["n_facilities"] = kel[[f"n_{c}" for c in FACILITY_TYPES]].sum(axis=1)
    print(f"  Fasilitas di area sparse sintetis: {int(inside.sum())} → {int((inside & keep).sum())} (rasio dipertahankan {SIM_FACILITY_KEEP})")
    return out, kel


# 4. network
def highway_speed(hw):
    if hw is None or (isinstance(hw, float) and np.isnan(hw)):
        return SPEED_LOCAL
    tags = hw if isinstance(hw, (list, tuple, set)) else re.findall(r"[a-z_]+", str(hw).lower())
    tags = {str(t).lower() for t in tags}
    if tags & HW_PRIMARY:
        return SPEED_PRIMARY
    if tags & HW_SECONDARY:
        return SPEED_SECONDARY
    return SPEED_LOCAL


def _to_float(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None

# -? mungkin ada - misal -100 \d+ bagian int (?:\.\d) artinya mungkin ada desimal 
# (?:[eE][-+]?\d+) misalkan 1.06e02
_WKT_NUM = re.compile(r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


def _edge_coords(geom):
    if geom is None:
        return None
    if hasattr(geom, "coords"):
        try:
            return np.asarray(geom.coords, dtype=float)[:, :2]
        except Exception:
            return None
    if isinstance(geom, str) and "(" in geom:
        pts = _WKT_NUM.findall(geom)
        return np.asarray(pts, dtype=float) if len(pts) >= 2 else None
    return None


def graph_to_arrays(G):
    nodes = list(G.nodes())
    index = {n: i for i, n in enumerate(nodes)}
    lon = np.array([_to_float(G.nodes[n].get("x")) or np.nan for n in nodes], dtype=float)
    lat = np.array([_to_float(G.nodes[n].get("y")) or np.nan for n in nodes], dtype=float)
    best = {}
    for u, v, d in G.edges(data=True):
        a, b = index[u], index[v]
        if a == b:
            continue
        key = (a, b) if a < b else (b, a)
        L = _to_float(d.get("length"))
        L_km = None if L is None else L / 1000.0
        spd = highway_speed(d.get("highway"))
        prev = best.get(key)
        if prev is None or (L_km is not None and (prev[0] is None or L_km < prev[0])):
            best[key] = (L_km, spd, _edge_coords(d.get("geometry")))
    keys = np.array(list(best.keys()), dtype=np.int64).reshape(-1, 2)
    vals = list(best.values())
    length = np.array([np.nan if v[0] is None else v[0] for v in vals], dtype=float)
    speed = np.array([v[1] for v in vals], dtype=float)
    coords = [v[2] for v in vals]
    return {"lon": lon, "lat": lat, "u": keys[:, 0], "v": keys[:, 1], "length_km": length,
            "speed": speed, "coords": coords}


def _load_graphml(path: Path):
    try:
        import osmnx as ox
        return ox.load_graphml(path)
    except ImportError:
        import networkx as nx
        return nx.read_graphml(path)


def _save_graphml(G, path: Path):
    try:
        import osmnx as ox
        ox.save_graphml(G, path)
    except ImportError:
        import networkx as nx
        nx.write_graphml(G, path)

#  regex
_PART_RE = re.compile(r"^dki_(?P<kota>.+)_drive_(?P<fp>[0-9a-f]+)\.graphml$")


def city_graph_files(net_dir: Path):
    best = {}
    #                 file wildcard search semua file di net_dir jika file tidak ada kasih [] /empty list
    for p in net_dir.glob("dki_*_drive_*.graphml") if net_dir.exists() else []:
        m = _PART_RE.match(p.name)
        if m and (m["kota"] not in best or p.stat().st_mtime > best[m["kota"]].stat().st_mtime):
            best[m["kota"]] = p
    return best


def load_road_network(base: Path):
    out_dir = base / "Output"
    merged = out_dir / "road_network.graphml"
    parts = city_graph_files(out_dir / "network")
    missing = [k for k in KOTA_LIST if slug(k) not in parts]
    if parts and missing:
        print(f"Output/network/ masih kurang road network kota: {missing} (jalankan python Data_test_4.py dulu)")
    newest_part = max((p.stat().st_mtime for p in parts.values()), default=0.0)
    info = {"graphml": str(merged), "parts": sorted(p.name for p in parts.values()), "missing_kota": missing}

    if merged.exists() and merged.stat().st_mtime >= newest_part:
        print(f"  Baca cache gabungan {merged.name}" + ("" if parts else " (di Output/network/ tidak ada file per kota)"))
        G = _load_graphml(merged)
        info["source"] = "merged_cache"
    elif parts:
        import networkx as nx
        print(f"  Merge {len(parts)} road network per kota (Data_test_4.py): " + ", ".join(p.name for p in parts.values()))
        G = nx.compose_all([_load_graphml(p) for p in parts.values()])
        _save_graphml(G, merged)
        print(f"Telah masuk ke dalam merged berkas {merged.name}")
        info["source"] = "merged_from_city_files"
    else:
        sys.exit("Road network tidak ditemukan: Output/road_network.graphml maupun Output/network/dki_*_drive_*.graphml.\n"
                 "Jalankan dulu: python Data_test_4.py")
    arrs = graph_to_arrays(G)
    info.update(n_nodes=int(len(arrs["lon"])), n_edges=int(len(arrs["u"])))
    return arrs, info

# Dedup
def _dedupe_min(rows, cols, w, n):
    key = rows.astype(np.int64) * n + cols
    order = np.lexsort((w, key))
    key, rows, cols, w = key[order], rows[order], cols[order], w[order]
    first = np.r_[True, key[1:] != key[:-1]]
    return rows[first], cols[first], w[first]


def _multi_source_dijkstra(n, u, v, w, src_nodes, src_w):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    S = np.full(len(src_nodes), n, dtype=np.int64)
    rows = np.r_[u, v, S]
    cols = np.r_[v, u, src_nodes]
    ww = np.r_[w, w, np.maximum(src_w, 1e-9)]
    rows, cols, ww = _dedupe_min(rows, cols, np.maximum(ww, 1e-9), n + 1)
    A = csr_matrix((ww, (rows, cols)), shape=(n + 1, n + 1))
    return dijkstra(A, directed=True, indices=n)[:n]


def network_access(arrs, grid, fac, proj, raster, kel):
    lon, lat = arrs["lon"], arrs["lat"]
    ok_node = np.isfinite(lon) & np.isfinite(lat)
    #                       np.where(kondisi, nilai kalau True, nilai kalau False)
    nxy = local_xy(np.where(ok_node, lon, proj["lon0"]), np.where(ok_node, lat, proj["lat0"]), proj)
    nxy[~ok_node] = 1e6
    u, v = arrs["u"], arrs["v"]
    # Pythagorean theorem
    seg_len = np.hypot(*(nxy[u] - nxy[v]).T)
    L = np.where(np.isfinite(arrs["length_km"]), arrs["length_km"], seg_len)
    # berapa menit buat lewatin ruas jalan ini
    T = L / arrs["speed"] * 60.0
    n = len(lon)

    xs0, ys0, xs1, ys1 = [], [], [], []
    for k, c in enumerate(arrs["coords"]):
        if c is not None and len(c) >= 2:
            p = local_xy(c[:, 0], c[:, 1], proj)
        else:
            p = np.vstack([nxy[u[k]], nxy[v[k]]])
        xs0.append(p[:-1, 0]); ys0.append(p[:-1, 1]); xs1.append(p[1:, 0]); ys1.append(p[1:, 1])
    x0, y0, x1, y1 = (np.concatenate(a) if a else np.zeros(0) for a in (xs0, ys0, xs1, ys1))
    sl = np.hypot(x1 - x0, y1 - y0)
    good = np.isfinite(sl) & (sl > 0) & (sl < 50)
    x0, y0, x1, y1, sl = x0[good], y0[good], x1[good], y1[good], sl[good]
    npc = np.maximum(1, np.ceil(sl / SEG_MAX_KM)).astype(np.int64)
    rep = np.repeat(np.arange(len(sl)), npc)
    kk = np.arange(len(rep)) - np.repeat(np.cumsum(npc) - npc, npc)
    t = (kk + 0.5) / npc[rep]
    # Rumus Pembagian Ruas Garis
    mx = x0[rep] + t * (x1[rep] - x0[rep])
    my = y0[rep] + t * (y1[rep] - y0[rep])
    # Piece Length
    plen = (sl / npc)[rep]
    mlon, mlat = xy_to_lonlat(mx, my, proj)
    # geotransform: lon kiri-atas, _, lat kiri-atas, _, lebar pixel, tinggi pixel
    a, _, c0, _, e, f0 = raster["transform"]
    col = np.floor((mlon - c0) / a).astype(np.int64)
    row = np.floor((mlat - f0) / e).astype(np.int64)
    ids = raster["ids"]
    inside = (row >= 0) & (row < ids.shape[0]) & (col >= 0) & (col < ids.shape[1])
    owner = np.zeros(len(row), dtype=np.int64)
    owner[inside] = ids[row[inside], col[inside]]
    road_len = np.bincount(owner, weights=plen, minlength=len(kel) + 1)[1:]

    ntree = cKDTree(nxy)
    gxy = grid[["x_km", "y_km"]].to_numpy()
    g_snap, g_node = ntree.query(gxy)
    fxy = local_xy(fac["lon"], fac["lat"], proj)
    f_snap, f_node = ntree.query(fxy)
    out = {"road_snap_km": g_snap}
    reach_all = np.ones(len(grid), dtype=bool)
    for c in FACILITY_TYPES:
        m = (fac["category"] == c).to_numpy()
        if not m.any():
            out[f"net_{c}_km"] = np.full(len(grid), np.nan)
            out[f"tt_{c}_min"] = np.full(len(grid), np.nan)
            reach_all &= False
            continue
        dL = _multi_source_dijkstra(n, u, v, L, f_node[m], f_snap[m])
        dT = _multi_source_dijkstra(n, u, v, T, f_node[m], f_snap[m] / SNAP_SPEED_KMH * 60.0)
        D = dL[g_node] + g_snap
        TT = dT[g_node] + g_snap / SNAP_SPEED_KMH * 60.0
        reach = np.isfinite(D)
        reach_all &= reach
        if (~reach).any():          # subgraph terisolasi: diisi pakai jarak lurus × faktor detour
            eu = cKDTree(fxy[m]).query(gxy[~reach])[0] * DETOUR_FACTOR
            D[~reach] = eu
            TT[~reach] = eu / FALLBACK_SPEED_KMH * 60.0
        out[f"net_{c}_km"] = D
        out[f"tt_{c}_min"] = TT
        print(f"    {c:<9} Median road network distance {np.median(D):.2f} km · Median travel time {np.median(TT):.1f} min · "
              f"unreachable grid {int((~reach).sum()):,}")
    out["net_reachable"] = reach_all
    return out, road_len


def road_features(base, kel, grid, fac, proj, raster):
    banner("[3] Impedansi jaringan jalan: road_density / jarak network terpendek / travel time riil (arteri 40 · kolektor 30 · lokal 20 km/h)")
    t0 = time.time()
    arrs, info = load_road_network(base)
    acc, road_len = network_access(arrs, grid, fac, proj, raster, kel)
    kel = kel.assign(road_len_km=road_len)
    kel["road_density"] = kel["road_len_km"] / kel["area_km2"].where(kel["area_km2"] > 0)
    info["speed_kmh"] = {"primary": SPEED_PRIMARY, "secondary": SPEED_SECONDARY, "local": SPEED_LOCAL}
    # hitung persentase tiap kelas jalan
    info["edge_speed_share"] = {str(int(s)): float((arrs["speed"] == s).mean())
                                for s in (SPEED_PRIMARY, SPEED_SECONDARY, SPEED_LOCAL)}
    for k, a in acc.items():
        grid[k] = a
    grid["tt_min"] = np.nanmean(np.column_stack([acc[f"tt_{c}_min"] for c in FACILITY_TYPES]), axis=1)

    w = grid["pop_val"].to_numpy()
    gid = grid["kelurahan_id"]
    wsum = pd.Series(w).groupby(gid.to_numpy()).sum()

    def pw(col):
        return (pd.Series(grid[col].to_numpy() * w).groupby(gid.to_numpy()).sum() / wsum)

    agg = pd.DataFrame({"area_id": wsum.index})
    for c in FACILITY_TYPES:
        agg[f"D_{c}_km"] = pw(f"net_{c}_km").to_numpy()
        agg[f"T_{c}_min"] = pw(f"tt_{c}_min").to_numpy()
    agg["reachable_share"] = (pd.Series(w * grid["net_reachable"].to_numpy()).groupby(gid.to_numpy()).sum()
                              / wsum).to_numpy()
    kel = kel.merge(agg, on="area_id", how="left")
    dcols = [f"D_{c}_km" for c in FACILITY_TYPES]
    tcols = [f"T_{c}_min" for c in FACILITY_TYPES]
    for cols in (dcols, tcols):
        if kel[cols].isna().any().any():
            kel[cols] = kel[cols].fillna(kel[cols].max())
    kel["nearest_network_dist_km"] = kel[dcols].mean(axis=1)
    kel["nearest_any_dist_km"] = kel[dcols].min(axis=1)
    kel["travel_time_min"] = kel[tcols].mean(axis=1)
    kel["reachable_share"] = kel["reachable_share"].fillna(0.0)
    info["elapsed_s"] = round(time.time() - t0, 1)
    info["road_density_median"] = float(np.nanmedian(kel["road_density"])) if kel["road_density"].notna().any() \
        else None
    info["travel_time_median_min"] = float(kel["travel_time_min"].median())
    print(f"  Sumber {info['source']} · median road density "
          f"{info['road_density_median'] if info['road_density_median'] is not None else float('nan'):.2f} km/km² · "
          f"median travel time {info['travel_time_median_min']:.1f} min · waktu {info['elapsed_s']} s")
    return kel, grid, info


# Dual-Regime Adaptive Router
def spatial_dispersion(grid, kel, raster, sim_ids=()):
    res_km = raster["pixel_deg"] * 110.574
    inh = grid["pop_val"].to_numpy() >= INHABITED_MIN_POP
    xy = grid.loc[inh, ["x_km", "y_km"]].to_numpy()
    d8_full = (4 * res_km + 4 * res_km * math.sqrt(2)) / 8
    if len(xy) > SDI_K:
        d, _ = cKDTree(xy).query(xy, k=SDI_K + 1)
        d8 = d[:, 1:].mean(axis=1)
    else:
        d8 = np.full(len(xy), SDI_ISO_SCALE_KM)
    # Min-Max Normalization
    iso_cell = np.clip((d8 - d8_full) / (SDI_ISO_SCALE_KM - d8_full), 0, 1)
    g = grid.loc[inh, ["kelurahan_id", "pop_val"]].assign(iso=iso_cell, d8=d8)
    g["wiso"] = g["iso"] * g["pop_val"]
    g["wd8"] = g["d8"] * g["pop_val"]
    s = g.groupby("kelurahan_id").agg(n_inh=("pop_val", "size"), w=("pop_val", "sum"),
                                      wiso=("wiso", "sum"), wd8=("wd8", "sum"))
    n_all = pd.Series(raster["n_px_all"], index=kel["area_id"].to_numpy())
    out = pd.DataFrame({"area_id": kel["area_id"]})
    out["n_px_all"] = out["area_id"].map(n_all).fillna(0).to_numpy()
    out["n_inhabited_px"] = out["area_id"].map(s["n_inh"]).fillna(0).to_numpy()
    out["void_share"] = np.where(out["n_px_all"] > 0, 1 - out["n_inhabited_px"] / out["n_px_all"].clip(lower=1), 1.0)
    out["void_share"] = out["void_share"].clip(0, 1)
    out["iso_index"] = out["area_id"].map(s["wiso"] / s["w"]).fillna(1.0).clip(0, 1).to_numpy()
    out["pw_nn8_km"] = out["area_id"].map(s["wd8"] / s["w"]).to_numpy()
    out["sdi"] = 1 - (1 - out["void_share"]) * (1 - out["iso_index"])
    return out


def route_rule(eff_density, sdi, road_density, reachable_share):
    road_ok = True if (road_density is None or not np.isfinite(road_density)) else \
        (road_density >= ROAD_DENSITY_MIN and (reachable_share is None or reachable_share >= ROAD_REACH_MIN))
    if eff_density > DENSITY_THRESHOLD and road_ok and sdi <= SDI_THRESHOLD:
        return REGIME_HD, "density>3000 & road ok & SDI≤0.65"
    reasons = []
    if eff_density <= DENSITY_THRESHOLD:
        reasons.append("density≤3000")
    if sdi > SDI_THRESHOLD:
        reasons.append("SDI>0.65")
    if not road_ok:
        reasons.append("road-limited")
    return REGIME_SP, " & ".join(reasons) or "fallback"


def scope_indicators(df):
    P = df["population"].astype(float)
    eff = float(P.sum() / df["effective_area_km2"].clip(lower=1e-9).sum()) if df["effective_area_km2"].sum() > 0 \
        else 0.0
    w = P if P.sum() > 0 else pd.Series(np.ones(len(df)), index=df.index)
    sdi = float(np.average(df["sdi"], weights=w))
    if df["road_len_km"].notna().any():
        rd = float(df["road_len_km"].sum() / df["area_km2"].sum())
    elif df["road_density"].notna().any():
        ok = df["road_density"].notna()
        rd = float(np.average(df.loc[ok, "road_density"], weights=df.loc[ok, "area_km2"].clip(lower=1e-9)))
    else:
        rd = None
    reach = float(np.average(df["reachable_share"], weights=w))
    regime, why = route_rule(eff, sdi, rd, reach)
    return {"regime": regime, "reason": why, "effective_pop_density": eff, "sdi": sdi, "road_density": rd,
            "reachable_share": reach, "n_kelurahan": int(len(df)),
            "n_high_density": int((df["regime"] == REGIME_HD).sum()),
            "n_sparse": int((df["regime"] == REGIME_SP).sum()),
            "population": float(P.sum())}


# Kelurahan-kelurahan di kota dibagi menjadi dua kategori: 
# high-density areas (kawasan padat penduduk) dan 
# low-density / sparse areas (kawasan renggang atau tersebar).
def apply_router(kel, grid, raster, sim_ids):
    banner("[4] Modul A · Dual-Regime Adaptive Router (effective pop. density × SDI × konektivitas jalan)")
    disp = spatial_dispersion(grid, kel, raster, sim_ids)
    kel = kel.merge(disp, on="area_id", how="left")
    if sim_ids:            # area sparse sintetis: penduduk / luas efektif / densitas efektif dihitung ulang dari grid sintetis
        sset = set(sim_ids)
        gg = grid[grid["kelurahan_id"].isin(sset)].groupby("kelurahan_id")["pop_val"].agg(["sum", "size"])
        m = kel["area_id"].isin(sset)
        kel.loc[m, "P_i"] = kel.loc[m, "area_id"].map(gg["sum"]).fillna(0).to_numpy()
        kel.loc[m, "n_valid_px"] = kel.loc[m, "area_id"].map(gg["size"]).fillna(0).to_numpy()
        kel.loc[m, "effective_area_km2"] = kel.loc[m, "n_valid_px"] * PIXEL_AREA_KM2
        kel.loc[m, "effective_pop_density"] = np.where(kel.loc[m, "effective_area_km2"] > 0,
                                                       kel.loc[m, "P_i"] / kel.loc[m, "effective_area_km2"], 0.0)
        kel.loc[m, "pop_density_per_km2"] = kel.loc[m, "P_i"] / kel.loc[m, "area_km2"]
    kel["simulated_sparse"] = kel["area_id"].isin(set(sim_ids))
    kel["population"] = kel["P_i"].where(kel["P_i"] > 0, np.nan).fillna(1.0)
    kel["effective_area_km2"] = kel["effective_area_km2"].fillna(0.0)
    routed = [route_rule(r.effective_pop_density, r.sdi, r.road_density, r.reachable_share)
              for r in kel.itertuples(index=False)]
    kel["regime"] = [r[0] for r in routed]
    kel["regime_reason"] = [r[1] for r in routed]
    scopes = {"DKI Jakarta": scope_indicators(kel)}
    for k in KOTA_LIST:
        sub = kel[kel["kota"] == k]
        if len(sub):
            scopes[k] = scope_indicators(sub)
    vc = kel["regime"].value_counts().to_dict()
    print(f"  Routing level Kelurahan: {vc}")
    print(f"  Median SDI {kel['sdi'].median():.3f} (void {kel['void_share'].median():.3f} · "
          f"iso {kel['iso_index'].median():.3f}); SDI>0.65: {int((kel['sdi'] > SDI_THRESHOLD).sum())}")
    for k, s in scopes.items():
        rd = "–" if s["road_density"] is None else f"{s['road_density']:.1f}"
        print(f"  {k:<16} → {s['regime']:<17} eff_density {s['effective_pop_density']:>8,.0f} · SDI "
              f"{s['sdi']:.3f} · road {rd} km/km² · HD {s['n_high_density']} / SP {s['n_sparse']}")
    grid["regime"] = grid["kelurahan_id"].map(dict(zip(kel["area_id"], (kel["regime"] == REGIME_SP).astype(int)))) \
        .fillna(0).astype("int8")
    meta = {"thresholds": {"effective_pop_density": DENSITY_THRESHOLD, "road_density_min": ROAD_DENSITY_MIN,
                           "reachable_share_min": ROAD_REACH_MIN, "sdi": SDI_THRESHOLD},
            "sdi_definition": ("SDI = 1-(1-void)(1-iso); void = 1 - inhabited/all pixels in polygon; iso = "
                               "pop-weighted mean distance to 8 nearest inhabited pixels, normalised to "
                               f"[contiguous-raster baseline, {SDI_ISO_SCALE_KM} km]; inhabited = pop ≥ "
                               f"{INHABITED_MIN_POP}/pixel; neighbours searched across kelurahan borders"),
            "rule": ("HIGH_DENSITY if effective_pop_density > 3000 and road_density ≥ 5 km/km² and ≥95% of "
                     "population network-reachable and SDI ≤ 0.65; otherwise SPARSE_DISPERSED"),
            "counts": {k: int(v) for k, v in vc.items()}, "scopes": scopes}
    return kel, grid, meta



# 6. E2SFCA
# d <= d0 maka e^(-0.5(d/d0)^2 - e^-0.5 / 1-e^-0.5 jika d > d0 maka 0
def gaussian_weight(d, d0):
    d = np.asarray(d, dtype=float)
    e5 = math.exp(-0.5)
    w = (np.exp(-0.5 * (d / d0) ** 2) - e5) / (1 - e5)
    return np.where(d <= d0, np.clip(w, 0, 1), 0.0)


def _pairs(tree, fxy, d0, lo, hi):
    lists = tree.query_ball_point(fxy[lo:hi], r=d0)
    lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
    if lens.sum() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    
    fi = np.repeat(np.arange(lo, hi), lens)
    gi = np.fromiter((i for x in lists for i in x), dtype=np.int64, count=int(lens.sum()))
    return fi, gi

# Enhanced Two-Step Floating Catchment Area
def e2sfca_category(gxy, gpop, fxy, S, d0, tree=None):
    tree = tree or cKDTree(gxy)
    J = len(fxy)
    demand = np.zeros(J)
    for lo in range(0, J, E2SFCA_CHUNK):
        hi = min(J, lo + E2SFCA_CHUNK)
        fi, gi = _pairs(tree, fxy, d0, lo, hi)
        if len(fi):
            w = gaussian_weight(np.hypot(*(gxy[gi] - fxy[fi]).T), d0)
            demand += np.bincount(fi, weights=gpop[gi] * w, minlength=J)
    R = np.where(demand > 0, S / np.where(demand > 0, demand, 1.0), 0.0)
    A = np.zeros(len(gxy))
    for lo in range(0, J, E2SFCA_CHUNK):
        hi = min(J, lo + E2SFCA_CHUNK)
        fi, gi = _pairs(tree, fxy, d0, lo, hi)
        if len(fi):
            w = gaussian_weight(np.hypot(*(gxy[gi] - fxy[fi]).T), d0)
            A += np.bincount(gi, weights=R[fi] * w, minlength=len(gxy))
    return A, R, demand


def compute_e2sfca(kel, grid, fac, proj):
    banner("[5] Modul B · E2SFCA (Gaussian decay · kompetisi supply-demand lintas batas Kelurahan)")
    gxy = grid[["x_km", "y_km"]].to_numpy()
    gpop = grid["pop_val"].to_numpy()
    tree = cKDTree(gxy)
    fxy_all = local_xy(fac["lon"], fac["lat"], proj)
    meta = {"d0_urban_km": D0_URBAN, "d0_sparse_km": D0_SPARSE, "capacity": CAPACITY,
            "capacity_modifier": "S_j = capacity[category] × (1 + ln(merged_count))",
            "weights": E2SFCA_WEIGHTS,
            "normalisation": "A_i / population-weighted DKI mean of A (per category, per radius set); "
                             "score 1.0 = DKI average"}
    fac_R = {}
    for tag, D0 in (("", D0_URBAN), ("_sparse", D0_SPARSE)):
        score = np.zeros(len(grid))
        for c in FACILITY_TYPES:
            m = (fac["category"] == c).to_numpy()
            if not m.any():
                grid[f"A_{c}{tag}"] = 0.0
                continue
            S = CAPACITY[c] * (1 + np.log(fac.loc[m, "merged_count"].to_numpy(float)))
            A, R, dem = e2sfca_category(gxy, gpop, fxy_all[m], S, D0[c], tree)
            ref = np.average(A, weights=gpop) if gpop.sum() > 0 else 0.0
            An = A / ref if ref > 0 else np.zeros_like(A)
            grid[f"A_{c}{tag}"] = An
            score += E2SFCA_WEIGHTS[c] * An
            if tag == "":
                fac_R.setdefault("R_j", np.zeros(len(fac)))[m] = R * 1e4
                fac_R.setdefault("demand_pop", np.zeros(len(fac)))[m] = dem
            meta[f"ref_mean_A_per10k_{c}{tag}"] = float(ref * 1e4)
            print(f"  {('sparse' if tag else 'urban'):<6} {c:<9} d0={D0[c]:>4.1f} km · fasilitas {int(m.sum()):>4} · "
                  f"fasilitas tanpa demand {int((dem <= 0).sum())} · grid dengan A>0 {(A > 0).mean():.1%}")
        grid[f"e2sfca{tag}"] = score
    # Agregasi ke Kelurahan (weighted by penduduk grid)
    gid = grid["kelurahan_id"].to_numpy()
    wsum = pd.Series(gpop).groupby(gid).sum()
    cols = ["e2sfca", "e2sfca_sparse"] + [f"A_{c}" for c in FACILITY_TYPES] + [f"A_{c}_sparse" for c in
                                                                                  FACILITY_TYPES]
    agg = pd.DataFrame({"area_id": wsum.index})
    for ccol in cols:
        agg[ccol] = (pd.Series(grid[ccol].to_numpy() * gpop).groupby(gid).sum() / wsum).to_numpy()
    agg = agg.rename(columns={"e2sfca": "e2sfca_score", "e2sfca_sparse": "e2sfca_score_sparse",
                              **{f"A_{c}": f"e2sfca_{c}" for c in FACILITY_TYPES},
                              **{f"A_{c}_sparse": f"e2sfca_{c}_sparse" for c in FACILITY_TYPES}})
    kel = kel.merge(agg, on="area_id", how="left")
    for ccol in agg.columns[1:]:
        kel[ccol] = kel[ccol].fillna(0.0)
    kel["e2sfca_regime_score"] = np.where(kel["regime"] == REGIME_SP, kel["e2sfca_score_sparse"],
                                          kel["e2sfca_score"])
    kel["cross_boundary_served"] = (kel["n_facilities"] == 0) & (kel["e2sfca_score"] > 0)
    zero_local = kel["n_facilities"] == 0
    meta.update({
        "n_kelurahan_zero_local_facilities": int(zero_local.sum()),
        "n_zero_local_but_positive_e2sfca": int(kel["cross_boundary_served"].sum()),
        "score_mean_pw": float(np.average(kel["e2sfca_score"], weights=kel["population"])),
        "score_sparse_mean_pw": float(np.average(kel["e2sfca_score_sparse"], weights=kel["population"])),
        "corr_with_local_count_per10k": float(np.corrcoef(
            kel["e2sfca_score"], kel["n_facilities"] / kel["population"] * 1e4)[0, 1]) if len(kel) > 2 else None,
    })
    print(f"  Kelurahan tanpa fasilitas lokal: {int(zero_local.sum())}, yang E2SFCA>0 (tetap dapat layanan lintas wilayah):"
          f" {meta['n_zero_local_but_positive_e2sfca']}")
    print(f"  rata-rata e2sfca_score (pop-weighted) {meta['score_mean_pw']:.3f} (=1 berarti rata-rata DKI); korelasi dengan fasilitas lokal per 10rb jiwa "
          f"r = {meta['corr_with_local_count_per10k'] if meta['corr_with_local_count_per10k'] is not None else 0:.3f}")
    return kel, grid, meta, fac_R


# Coverage / blind spot (jarak lurus; radius area sparse × SPARSE_RADIUS_FACTOR)
def cell_radii(regime_arr, base_radii, factor=SPARSE_RADIUS_FACTOR):
    scale = np.where(np.asarray(regime_arr) == 1, factor, 1.0)
    return {c: base_radii[c] * scale for c in base_radii}


def covered_mask(dist, radii_cells, rule, active=None):
    active = active or FACILITY_TYPES
    flags = [np.nan_to_num(dist[c], nan=np.inf) <= radii_cells[c] for c in active]
    if len(flags) == 1:
        return flags[0]
    return np.logical_and.reduce(flags) if rule == "all" else np.logical_or.reduce(flags)


def compute_coverage(kel, grid, fac, proj):
    banner("[6] Coverage & blind spot (high-density: 0,5/1,0/2,5 km; sparse ×3)")
    gxy = grid[["x_km", "y_km"]].to_numpy()
    dist = {}
    for c in FACILITY_TYPES:
        m = (fac["category"] == c).to_numpy()
        dist[c] = cKDTree(local_xy(fac.loc[m, "lon"], fac.loc[m, "lat"], proj)).query(gxy)[0] if m.any() \
            else np.full(len(grid), np.nan)
        grid[DIST_COLS[c]] = dist[c]
    rc = cell_radii(grid["regime"].to_numpy(), COVERAGE_RADII_KM)
    cov = covered_mask(dist, rc, COVERAGE_RULE)
    grid["covered"] = cov
    w = grid["pop_val"].to_numpy()
    g = pd.DataFrame({"area_id": grid["kelurahan_id"], "w": w, "cw": np.where(cov, w, 0.0)})
    agg = g.groupby("area_id").agg(grid_pop=("w", "sum"), covered_pop=("cw", "sum")).reset_index()
    agg["coverage_rate"] = (agg["covered_pop"] / agg["grid_pop"]).fillna(1.0)
    agg["blind_pop"] = (agg["grid_pop"] - agg["covered_pop"]).clip(lower=0.0)
    for c in FACILITY_TYPES:
        agg[f"pw_{DIST_COLS[c]}"] = (pd.Series(dist[c] * w).groupby(grid["kelurahan_id"].to_numpy()).sum()
                                     / pd.Series(w).groupby(grid["kelurahan_id"].to_numpy()).sum()).reindex(
            agg["area_id"]).to_numpy()
    kel = kel.merge(agg, on="area_id", how="left")
    kel["grid_pop"] = kel["grid_pop"].fillna(0.0)
    kel["covered_pop"] = kel["covered_pop"].fillna(0.0)
    kel["blind_pop"] = kel["blind_pop"].fillna(0.0)
    kel["coverage_rate"] = kel["coverage_rate"].fillna(1.0)
    kel["blind_share_pct"] = 100.0 * (1.0 - kel["coverage_rate"])
    kel["blind_density_per_km2"] = kel["blind_pop"] / kel["area_km2"].clip(lower=1e-6)
    per_type = {}
    for c in FACILITY_TYPES:
        per_type[c] = float(w[np.nan_to_num(dist[c], nan=np.inf) <= rc[c]].sum() / w.sum())
    tot = float(w.sum())
    summary = {"file": None, "n_points": int(len(grid)), "total_pop": tot, "rule": COVERAGE_RULE,
               "radii_km": COVERAGE_RADII_KM, "sparse_radius_factor": SPARSE_RADIUS_FACTOR,
               "dist_columns": DIST_COLS, "coverage_total": float(w[cov].sum() / tot),
               "blind_pop_total": float(w[~cov].sum()), "coverage_by_type": per_type,
               "kelurahan_below_90pct": int((kel["coverage_rate"] < 0.9).sum())}
    print(f"  Coverage total {summary['coverage_total']:.1%}, penduduk blind spot {summary['blind_pop_total']:,.0f}; "
          + " · ".join(f"{c} {v:.1%}" for c, v in per_type.items()))
    return kel, grid, summary


# 8. K-means k=3
def kmeans_fit_predict(X, k, seed):
    from sklearn.cluster import KMeans
    m = KMeans(n_clusters=k, n_init=10, random_state=seed)
    return m, m.fit_predict(X)


def internal_metrics(X, lab):
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
    if len(np.unique(lab)) < 2 or len(np.unique(lab)) >= len(X):
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    return {"silhouette": float(silhouette_score(X, lab)), "davies_bouldin": float(davies_bouldin_score(X, lab)),
            "calinski_harabasz": float(calinski_harabasz_score(X, lab))}


def stability(X, k, base_seed=RANDOM_STATE):
    from sklearn.metrics import adjusted_rand_score
    seeds = [base_seed + i for i in range(N_STABILITY_SEEDS)]
    labs = [kmeans_fit_predict(X, k, s)[1] for s in seeds]
    ari_seed = [adjusted_rand_score(a, b) for a, b in combinations(labs, 2)]
    n = len(X)
    sub = []
    for s in seeds:
        rng = np.random.default_rng(s)
        idx = np.sort(rng.choice(n, size=max(k + 1, int(round(BOOTSTRAP_FRAC * n))), replace=False))
        _, l = kmeans_fit_predict(X[idx], k, s)
        full = np.full(n, -1)
        full[idx] = l
        sub.append(full)
    ari_sub = []
    for a, b in combinations(sub, 2):
        m = (a >= 0) & (b >= 0)
        ari_sub.append(adjusted_rand_score(a[m], b[m]))
    return {"seeds": seeds, "seed_refit_ari_mean": float(np.mean(ari_seed)),
            "seed_refit_ari_min": float(np.min(ari_seed)), "subsample_ari_mean": float(np.mean(ari_sub)),
            "subsample_ari_std": float(np.std(ari_sub)), "subsample_fraction": BOOTSTRAP_FRAC}


def map_labels(raw, score):
    clusters = np.unique(raw)
    means = {int(c): float(score[raw == c].mean()) for c in clusters}
    order = sorted(means, key=means.get, reverse=True)
    mapping = {}
    for rank, c in enumerate(order):
        if len(order) == 1:
            mapping[c] = LABELS_3[1]
        else:
            pos = rank / (len(order) - 1)
            mapping[c] = LABELS_3[0] if pos < 1 / 3 else (LABELS_3[1] if pos <= 2 / 3 else LABELS_3[2])
    return mapping, {c: i for i, c in enumerate(order)}, means


def tertile_labels(score):
    if len(score) == 0:
        return np.array([], dtype=object)
    if len(score) < 3 or np.ptp(score) < 1e-12:
        return np.array([LABELS_3[1]] * len(score), dtype=object)
    q1, q2 = np.quantile(score, [1 / 3, 2 / 3])
    return np.where(score > q2, LABELS_3[0], np.where(score <= q1, LABELS_3[2], LABELS_3[1])).astype(object)


def high_density_engine(kel, k):
    banner(f"[7] Modul C-1 · HIGH_DENSITY: 3 fitur gradien kontinu (log1p + StandardScaler) → K-Means(k={k})")
    from sklearn.preprocessing import StandardScaler
    hd = kel.index[kel["regime"] == REGIME_HD].to_numpy()
    out = {"n_units": int(len(hd)), "features": list(HD_FEATURES), "directions": HD_FEATURES,
           "transform": "log1p (all three)", "scaler": "StandardScaler", "k": k,
           "model": f"KMeans(n_clusters={k}, n_init=10, random_state={RANDOM_STATE})", "models": {}}
    kel["kmeans_cluster"] = np.nan
    kel["access_score_hd"] = np.nan
    if len(hd) == 0:
        print("  (nggak ada area HIGH_DENSITY, skip)")
        out["note"] = "no HIGH_DENSITY units"
        return kel, out
    Xraw = np.column_stack([np.log1p(kel.loc[hd, c].astype(float).clip(lower=0).to_numpy()) for c in HD_FEATURES])
    out["transforms"] = {c: {"skew_before": float(skew(kel.loc[hd, c].astype(float))) if len(hd) > 2 else None,
                             "skew_after": float(skew(Xraw[:, i])) if len(hd) > 2 else None}
                         for i, c in enumerate(HD_FEATURES)}
    sd = Xraw.std(axis=0)
    X = StandardScaler().fit_transform(Xraw) if len(hd) > 1 else np.zeros_like(Xraw)
    X[:, sd < 1e-12] = 0.0
    dirs = np.array(list(HD_FEATURES.values()), dtype=float)
    score = X @ dirs
    kel.loc[hd, "access_score_hd"] = score
    for i, c in enumerate(HD_FEATURES):
        kel.loc[hd, f"z_{c}"] = X[:, i]
    if len(hd) < max(6, k + 3):
        kel.loc[hd, "kmeans_label"] = tertile_labels(score)
        out["note"] = f"only {len(hd)} HIGH_DENSITY units → score tertiles instead of clustering"
        print(f"  {out['note']}")
        return kel, out
    _m, raw = kmeans_fit_predict(X, k, RANDOM_STATE)
    mapping, ordered, means = map_labels(raw, score)
    kel.loc[hd, "kmeans_label"] = [mapping[int(c)] for c in raw]
    kel.loc[hd, "kmeans_cluster"] = [ordered[int(c)] for c in raw]
    res = {"name": "K-Means", **internal_metrics(X, raw), "stability": stability(X, k),
           "cluster_mean_access_score": {mapping[c]: round(v, 4) for c, v in means.items()}}
    sub = kel.loc[hd]
    prof = (sub.groupby("kmeans_label").agg(n=("area_id", "size"), e2sfca_score=("e2sfca_score", "mean"),
                                            nearest_network_dist_km=("nearest_network_dist_km", "mean"),
                                            blind_share_pct=("blind_share_pct", "mean"),
                                            travel_time_min=("travel_time_min", "mean"),
                                            population=("population", "sum"))
            .reindex(LABELS_3).dropna(how="all"))
    res["label_counts"] = {l: int(prof.loc[l, "n"]) if l in prof.index else 0 for l in LABELS_3}
    res["cluster_profiles"] = {l: {c: round(float(v), 4) for c, v in r.items()} for l, r in prof.iterrows()}
    res["e2sfca_mean"] = float(sub["e2sfca_score"].mean())
    res["e2sfca_mean_pw"] = float(np.average(sub["e2sfca_score"], weights=sub["population"]))
    res["label_counts_by_kota"] = {kt: {l: int(((sub["kota"] == kt) & (sub["kmeans_label"] == l)).sum())
                                        for l in LABELS_3} for kt in sorted(sub["kota"].unique())}
    out["models"]["kmeans"] = res
    st_ = res["stability"]
    print(f"  ▶ K-Means  Sil {res['silhouette']:.3f} · DB {res['davies_bouldin']:.3f} · "
          f"CH {res['calinski_harabasz']:.1f} · ARI(subsample) {st_['subsample_ari_mean']:.3f} · "
          f"ARI(seed) {st_['seed_refit_ari_mean']:.3f} · {res['label_counts']}")
    return kel, out


# HDBSCAN + LISA
def hdbscan_labels(xy, min_cluster_size=HDB_MIN_CLUSTER_SIZE, min_samples=HDB_MIN_SAMPLES):
    n = len(xy)
    if n < max(min_cluster_size, min_samples + 1):
        return np.full(n, -1, dtype=int), "too_few_points"
    try:
        from sklearn.cluster import HDBSCAN
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            lab = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples).fit_predict(xy)
        return lab.astype(int), "sklearn.cluster.HDBSCAN"
    except ImportError:
        from sklearn.cluster import DBSCAN
        lab = DBSCAN(eps=0.25, min_samples=min_samples).fit_predict(xy)
        sizes = np.bincount(lab[lab >= 0]) if (lab >= 0).any() else np.zeros(0, int)
        small = np.isin(lab, np.flatnonzero(sizes < min_cluster_size))
        lab[small] = -1
        return lab.astype(int), "DBSCAN(eps=0.25 km) fallback (sklearn<1.3)"


def knn_weights(xy, k):
    n = len(xy)
    k = int(min(k, n - 1))
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    nb = np.zeros((n, k), dtype=int)
    for i in range(n):          # buang diri sendiri (kalau ada titik yang overlap, dirinya belum tentu di kolom 0)
        row = [j for j in idx[i] if j != i][:k]
        while len(row) < k:
            row.append(row[-1] if row else (i + 1) % n)
        nb[i] = row
    return nb, k


def local_moran(x, xy, k=LISA_K, permutations=LISA_PERMUTATIONS, seed=RANDOM_STATE):
    x = np.asarray(x, dtype=float)
    n = len(x)
    z = x - x.mean()
    m2 = (z ** 2).sum() / n
    if n < 3 or m2 <= 1e-15:
        return None
    nb, k = knn_weights(xy, k)
    lag = z[nb].mean(axis=1)
    I = z / m2 * lag
    rng = np.random.default_rng(seed)
    p = np.ones(n)
    for i in range(n):
        others = np.r_[0:i, i + 1:n]
        draws = np.argpartition(rng.random((permutations, n - 1)), k - 1, axis=1)[:, :k]
        lag_p = z[others][draws].mean(axis=1)
        Ip = z[i] / m2 * lag_p
        larger = int((Ip >= I[i]).sum())
        if permutations - larger < larger:
            larger = permutations - larger
        p[i] = (larger + 1) / (permutations + 1)
    q = np.where(z >= 0, np.where(lag >= 0, "HH", "HL"), np.where(lag >= 0, "LH", "LL"))
    gI = float((z * lag).sum() / (z ** 2).sum())
    gp = []
    for _ in range(permutations):
        zp = rng.permutation(z)
        gp.append((zp * zp[nb].mean(axis=1)).sum() / (zp ** 2).sum())
    gp = np.asarray(gp)
    ei = -1.0 / (n - 1)
    gpv = (min((gp >= gI).sum(), (gp <= gI).sum()) + 1) / (permutations + 1)
    return {"I": I, "p": p, "lag": lag, "z": z, "quadrant": q, "k": k, "global_I": gI, "global_p": float(gpv),
            "global_E_I": ei}


def zstd(v):
    v = np.asarray(v, dtype=float)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def sparse_engine(kel, grid, proj):
    banner("[8] Modul C-2 · SPARSE_DISPERSED: HDBSCAN pisahkan rumah tersebar → LISA Local Moran's I (999 permutasi)")
    grid["settlement"] = np.int32(-2)                    # -2 = tidak ikut (area high-density atau pixel kosong)
    sp_ids = set(kel.loc[kel["regime"] == REGIME_SP, "area_id"])
    out = {"n_units": int(len(sp_ids))}
    for c in ("noise_pop_share", "noise_pop", "n_settlements", "lisa_I", "lisa_p", "lisa_lag"):
        kel[c] = np.nan
    kel["lisa_quadrant"] = None
    kel["lisa_sig"] = False
    kel["sparse_label"] = None
    kel["access_score_sparse"] = np.nan
    if not sp_ids:
        print("  (nggak ada area SPARSE_DISPERSED; pakai --simulate-sparse buat eksperimen pembanding)")
        out["note"] = "no SPARSE_DISPERSED units"
        return kel, grid, out
    # --- Step 1: HDBSCAN (semua pixel berpenghuni di area sparse di-cluster bareng → permukiman bisa lintas batas)
    m = grid["kelurahan_id"].isin(sp_ids).to_numpy() & (grid["pop_val"].to_numpy() >= INHABITED_MIN_POP)
    xy = grid.loc[m, ["x_km", "y_km"]].to_numpy()
    t0 = time.time()
    lab, method = hdbscan_labels(xy)
    grid.loc[m, "settlement"] = lab.astype(np.int32)
    g = grid.loc[m, ["kelurahan_id", "kota", "pop_val"]].assign(lab=lab)
    g["noise_w"] = np.where(g["lab"] < 0, g["pop_val"], 0.0)
    s = g.groupby("kelurahan_id").agg(w=("pop_val", "sum"), nw=("noise_w", "sum"))
    kel["noise_pop_share"] = kel["area_id"].map(s["nw"] / s["w"])
    kel["noise_pop"] = kel["area_id"].map(s["nw"]).fillna(0.0)
    kel["n_settlements"] = kel["area_id"].map(g[g["lab"] >= 0].groupby("kelurahan_id")["lab"].nunique())
    kel.loc[kel["area_id"].isin(sp_ids), "n_settlements"] = \
        kel.loc[kel["area_id"].isin(sp_ids), "n_settlements"].fillna(0)
    n_set = int(len(np.unique(lab[lab >= 0])))
    noise_pop = float(g["noise_w"].sum())
    by_kota = {}
    for kt, sub in g.groupby("kota"):
        by_kota[kt] = {"n_settlements": int(sub.loc[sub["lab"] >= 0, "lab"].nunique()),
                       "noise_pop": float(sub["noise_w"].sum()),
                       "noise_share": float(sub["noise_w"].sum() / sub["pop_val"].sum()) if sub["pop_val"].sum() else 0}
    out["hdbscan"] = {"method": method, "min_cluster_size": HDB_MIN_CLUSTER_SIZE, "min_samples": HDB_MIN_SAMPLES,
                      "n_points": int(len(xy)), "n_settlements": n_set, "n_noise_points": int((lab < 0).sum()),
                      "noise_pop": noise_pop, "noise_share": float(noise_pop / max(g["pop_val"].sum(), 1e-9)),
                      "inhabited_min_pop": INHABITED_MIN_POP, "by_kota": by_kota,
                      "elapsed_s": round(time.time() - t0, 1)}
    print(f"  HDBSCAN ({method}): {len(xy):,} pixel berpenghuni → {n_set} permukiman, pixel noise (rumah tersebar) "
          f"{int((lab < 0).sum()):,} (penduduk {noise_pop:,.0f}, {out['hdbscan']['noise_share']:.1%})")

    # --- Step 2: LISA (setelah area kosong dibuang, di Kelurahan sparse, KNN row-standardized)
    units = kel.index[kel["area_id"].isin(sp_ids) & (kel["grid_pop"] > 0)].to_numpy()
    comp = zstd(np.log1p(kel.loc[units, "e2sfca_score_sparse"].clip(lower=0))) - \
        zstd(kel.loc[units, "travel_time_min"])
    kel.loc[units, "access_score_sparse"] = comp
    uxy = local_xy(kel.loc[units, "pw_lon"], kel.loc[units, "pw_lat"], proj)
    res = local_moran(comp, uxy) if len(units) >= LISA_MIN_UNITS else None
    if res is None:
        lab_s = tertile_labels(comp)
        kel.loc[units, "sparse_label"] = lab_s
        kel.loc[units, "lisa_quadrant"] = "n/a"
        out["lisa"] = {"note": f"{len(units)} sparse units (< {LISA_MIN_UNITS}) or zero variance → score tertiles",
                       "n_units": int(len(units))}
        print(f"  LISA di-downgrade: {out['lisa']['note']}")
    else:
        kel.loc[units, "lisa_I"] = res["I"]
        kel.loc[units, "lisa_p"] = res["p"]
        kel.loc[units, "lisa_lag"] = res["lag"]
        kel.loc[units, "lisa_quadrant"] = res["quadrant"]
        kel.loc[units, "lisa_sig"] = res["p"] < LISA_ALPHA
        kel.loc[units, "sparse_label"] = [LISA_TO_LABEL[q] for q in res["quadrant"]]
        qc = pd.Series(res["quadrant"]).value_counts().to_dict()
        sig = pd.Series(res["quadrant"][res["p"] < LISA_ALPHA]).value_counts().to_dict()
        out["lisa"] = {"variable": "z(log1p e2sfca_score_sparse) − z(travel_time_min)",
                       "weights": f"KNN k={res['k']} (row-standardised) on pop-weighted centres",
                       "permutations": LISA_PERMUTATIONS, "alpha": LISA_ALPHA, "n_units": int(len(units)),
                       "global_I": res["global_I"], "global_p": res["global_p"], "global_E_I": res["global_E_I"],
                       "quadrant_counts": {k: int(v) for k, v in qc.items()},
                       "significant_counts": {k: int(v) for k, v in sig.items()},
                       "ll_significant": int(sig.get("LL", 0)), "hh_significant": int(sig.get("HH", 0)),
                       "mapping": LISA_TO_LABEL}
        print(f"  LISA: n={len(units)}, k={res['k']} · Global Moran's I = {res['global_I']:.3f} "
              f"(p={res['global_p']:.3f}) · kuadran {qc} · signifikan {sig}")
    # area sparse yang nggak cukup buat LISA (grid_pop=0)
    rest = kel.index[kel["area_id"].isin(sp_ids) & kel["sparse_label"].isna()]
    kel.loc[rest, "sparse_label"] = LABELS_3[2]
    kel.loc[rest, "lisa_quadrant"] = "n/a"
    lc = kel.loc[kel["area_id"].isin(sp_ids), "sparse_label"].value_counts().reindex(LABELS_3, fill_value=0)
    out["label_counts"] = {k: int(v) for k, v in lc.items()}
    out["e2sfca_sparse_mean_pw"] = float(np.average(kel.loc[kel["area_id"].isin(sp_ids), "e2sfca_score_sparse"],
                                                    weights=kel.loc[kel["area_id"].isin(sp_ids), "population"]))
    out["travel_time_mean"] = float(kel.loc[kel["area_id"].isin(sp_ids), "travel_time_min"].mean())
    out["noise_pop_share_mean"] = float(kel.loc[kel["area_id"].isin(sp_ids), "noise_pop_share"].mean())
    return kel, grid, out


def lisa_all_areas(kel, proj):
    units = kel.index[kel["grid_pop"] > 0].to_numpy()
    kel["lisa_all_quadrant"] = None
    kel["lisa_all_p"] = np.nan
    kel["lisa_all_sig"] = False
    if len(units) < LISA_MIN_UNITS:
        return kel, {"note": "too few units"}
    v = zstd(np.log1p(kel.loc[units, "e2sfca_score"].clip(lower=0)))
    res = local_moran(v, local_xy(kel.loc[units, "pw_lon"], kel.loc[units, "pw_lat"], proj))
    if res is None:
        return kel, {"note": "zero variance"}
    kel.loc[units, "lisa_all_quadrant"] = res["quadrant"]
    kel.loc[units, "lisa_all_p"] = res["p"]
    kel.loc[units, "lisa_all_sig"] = res["p"] < LISA_ALPHA
    sig = pd.Series(res["quadrant"][res["p"] < LISA_ALPHA]).value_counts().to_dict()
    print(f"  LISA deskriptif (semua {len(units)} area, log1p e2sfca_score): Global I = {res['global_I']:.3f} "
          f"(p={res['global_p']:.3f}) · signifikan {sig}")
    return kel, {"variable": "z(log1p e2sfca_score)", "n_units": int(len(units)), "k": res["k"],
                 "global_I": res["global_I"], "global_p": res["global_p"],
                 "significant_counts": {k: int(v) for k, v in sig.items()}}


# Isolation Forest: Prioritas Intervensi
def priority_anomalies(df):
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    # Dua fitur dipakai untuk mencari area dengan kepadatan blind spot dan jarak jaringan yang tidak lazim.
    feats = np.c_[np.log1p(df["blind_density_per_km2"].astype(float)), df["nearest_network_dist_km"].astype(float)]
    # Standardisasi menyetarakan skala fitur sebelum model mendeteksi anomali.
    Z = StandardScaler().fit_transform(feats)
    iso = IsolationForest(n_estimators=300, contamination=IF_CONTAMINATION, random_state=RANDOM_STATE).fit(Z)
    # Skor dibalik agar nilai yang lebih tinggi menunjukkan observasi yang lebih anomali.
    score = -iso.score_samples(Z)
    is_anom = iso.predict(Z) == -1
    # Sisi positif indeks gap menjadi syarat kandidat untuk prioritas intervensi.
    gap = Z.sum(axis=1)
    # Dahulukan anomali di sisi gap positif, lalu urutkan berdasarkan skor anomali tertinggi.
    order = np.lexsort((-score, ~(is_anom & (gap > 0))))
    blind = df["blind_pop"].to_numpy(float) > 0
    # Hanya area dengan blind spot yang masuk daftar, dibatasi sesuai jumlah prioritas.
    cand = [i for i in order if gap[i] > 0 and blind[i]][:N_PRIORITY]
    prio = np.full(len(df), np.nan)
    for r, i in enumerate(cand, 1):
        prio[i] = r
    return score, is_anom, gap, prio, {
        "features": ["log1p(blind_density_per_km2)", "nearest_network_dist_km"], "n_estimators": 300,
        "contamination": IF_CONTAMINATION, "n_anomalies": int(is_anom.sum()),
        "selection_rule": "gap side (z_blind_density + z_distance > 0) and blind_pop > 0; anomalies first, "
                          "then by anomaly score",
        "n_anomalies_gap_side": int((is_anom & (gap > 0)).sum())}


# Validasi benchmark eksternal SNI 03-1733-2004 (post-hoc, tidak ikut training apa pun)
# Sumber: SNI 03-1733-2004 "Tata cara perencanaan lingkungan perumahan di perkotaan"
#   school   ← Tabel 8 no.2  Sekolah Dasar: penduduk pendukung 1.600 jiwa, radius pencapaian 1.000 m
#   clinic   ← Tabel 12 no.4 Puskesmas Pembantu dan Balai Pengobatan Lingkungan: 30.000 jiwa, 1.500 m
#   hospital ← Tabel 12 no.5 Puskesmas dan Balai Pengobatan (level kecamatan): 120.000 jiwa, 3.000 m
#              Catatan: SNI 03-1733-2004 tidak punya entri "rumah sakit"; di sini dipakai fasilitas kesehatan level tertinggi sebagai proxy.
SNI_POP_PER_UNIT = {"school": 1600, "clinic": 30000, "hospital": 120000}
SNI_MAX_RADIUS_KM = {"school": 1.0, "clinic": 1.5, "hospital": 3.0}
SNI_SOURCE = {
    "school": "SNI 03-1733-2004 Tabel 8 no.2 (Sekolah Dasar: 1.600 jiwa, radius 1.000 m)",
    "clinic": "SNI 03-1733-2004 Tabel 12 no.4 (Puskesmas Pembantu & Balai Pengobatan Lingkungan: 30.000 jiwa, 1.500 m)",
    "hospital": "SNI 03-1733-2004 Tabel 12 no.5 (Puskesmas & Balai Pengobatan: 120.000 jiwa, 3.000 m) — "
                "proksi: SNI tidak mengatur rumah sakit",
}
SNI_LABEL_THRESHOLD = 2.0 / 3.0       # label utama: ≥ 2/3 kategori memenuhi (warga kota biasa berobat lintas wilayah); versi strict = 3/3


def binary_metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    n = int(len(y))
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    div = lambda a, b: float(a / b) if b else None
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    spec = div(tn, tn + fp)
    f1 = div(2 * prec * rec, prec + rec) if (prec is not None and rec is not None and prec + rec) else None
    bal = (rec + spec) / 2 if (rec is not None and spec is not None) else None
    acc = div(tp + tn, n)
    pos = div(int((y == 1).sum()), n)
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n) if n else None   # expected agreement untuk Cohen's kappa
    kappa = (acc - pe) / (1 - pe) if (acc is not None and pe is not None and pe < 1) else None
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else None
    return {"n": n, "accuracy": acc, "precision": prec, "recall": rec, "specificity": spec, "f1": f1,
            "balanced_accuracy": bal, "cohen_kappa": kappa, "mcc": mcc,
            "prevalence_memenuhi": pos,
            "majority_baseline_accuracy": (max(pos, 1 - pos) if pos is not None else None),
            "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn}}


def evaluate_sni_benchmark(kel):
    banner("[9] Validasi benchmark eksternal SNI 03-1733-2004 (evaluasi post-hoc, tidak ikut training)")
    kel = kel.copy()
    pop = pd.to_numeric(kel["population"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
    ok_all, ok_strict = [], []
    params = []
    for c in FACILITY_TYPES:
        need_n = np.floor(pop / SNI_POP_PER_UNIT[c])
        n_have = (pd.to_numeric(kel[f"n_{c}"], errors="coerce").fillna(0.0).to_numpy()
                  if f"n_{c}" in kel.columns else np.zeros(len(kel)))
        D = (pd.to_numeric(kel[f"D_{c}_km"], errors="coerce").to_numpy()
             if f"D_{c}_km" in kel.columns else np.full(len(kel), np.nan))
        dist_ok = np.nan_to_num(D, nan=np.inf) <= SNI_MAX_RADIUS_KM[c]
        # kalau penduduk belum sampai ambang 1 unit fasilitas, akses lintas wilayah (jarak memenuhi) dianggap jumlahnya memenuhi
        cap_ok = (n_have >= need_n) | ((pop < SNI_POP_PER_UNIT[c]) & dist_ok)
        kel[f"sni_dist_{c}_ok"] = dist_ok
        kel[f"sni_cap_{c}_ok"] = cap_ok
        ok_all.append(dist_ok & cap_ok)
        params.append({"category": c, "pop_per_unit": SNI_POP_PER_UNIT[c], "max_radius_km": SNI_MAX_RADIUS_KM[c],
                       "source": SNI_SOURCE[c], "dist_ok_share": float(dist_ok.mean()),
                       "cap_ok_share": float(cap_ok.mean()), "both_ok_share": float((dist_ok & cap_ok).mean())})
    score = np.mean(np.column_stack(ok_all), axis=1)
    kel["sni_compliance_score"] = np.round(score, 4)
    kel["sni_label"] = (score >= SNI_LABEL_THRESHOLD - 1e-9).astype(int)
    kel["sni_label_strict"] = (score >= 1.0 - 1e-9).astype(int)

    lab = kel["final_label"].astype(str)
    pred = (lab != "Tinjau").astype(int).to_numpy()          # Baik/Menengah → 1, Tinjau → 0 (mapping semantik domain)
    kel["sni_pred_binary"] = pred
    kel["sni_aligned_match"] = pred == kel["sni_label"].to_numpy()

    def scope_metrics(mask):
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return None
        out = binary_metrics(kel["sni_label"].to_numpy()[m], pred[m])
        out["strict_3of3"] = binary_metrics(kel["sni_label_strict"].to_numpy()[m], pred[m])
        core = m & lab.isin(["Baik", "Tinjau"]).to_numpy()
        out["core_baik_vs_tinjau"] = (binary_metrics(kel["sni_label"].to_numpy()[core],
                                                     (lab.to_numpy()[core] == "Baik").astype(int))
                                      if core.any() else None)
        out["core_accuracy"] = out["core_baik_vs_tinjau"]["accuracy"] if out["core_baik_vs_tinjau"] else None
        out["crosstab"] = {l: {"memenuhi": int(((lab == l).to_numpy() & m & (kel["sni_label"] == 1).to_numpy()).sum()),
                               "belum": int(((lab == l).to_numpy() & m & (kel["sni_label"] == 0).to_numpy()).sum())}
                           for l in LABELS_3}
        return out

    hd = (kel["regime"] == REGIME_HD).to_numpy()
    res_hd, res_all = scope_metrics(hd), scope_metrics(np.ones(len(kel), dtype=bool))
    by_kota = {}
    for k in KOTA_LIST:
        r = scope_metrics((kel["kota"] == k).to_numpy())
        if r:
            by_kota[k] = {key: r[key] for key in ("n", "accuracy", "core_accuracy", "balanced_accuracy",
                                                  "cohen_kappa", "prevalence_memenuhi", "confusion_matrix")}
    main_scope = res_hd if res_hd else res_all

    # ---- Laporan di terminal
    print(f"  {'Kategori':<10}{'Jiwa/unit':>12}{'Radius km':>10}{'Jarak OK':>10}{'Jumlah OK':>10}{'Dua-duanya':>11}")
    for r in params:
        print(f"  {r['category']:<10}{r['pop_per_unit']:>12,}{r['max_radius_km']:>9.1f}"
              f"{r['dist_ok_share']:>10.1%}{r['cap_ok_share']:>10.1%}{r['both_ok_share']:>8.1%}")
    print(f"  Proporsi sni_label=1 (≥2/3 kategori memenuhi) {kel['sni_label'].mean():.1%} · proporsi strict 3/3 "
          f"{kel['sni_label_strict'].mean():.1%}")
    fmt = lambda v: "–" if v is None else f"{v:.3f}"
    for name, r in (("HIGH_DENSITY (K-Means)", res_hd), ("Seluruh DKI", res_all)):
        if not r:
            continue
        cm = r["confusion_matrix"]
        print(f"\n  [{name}] n={r['n']}  Accuracy {fmt(r['accuracy'])} · Core(Baik vs Tinjau) {fmt(r['core_accuracy'])}"
              f" · Balanced {fmt(r['balanced_accuracy'])} · Kappa {fmt(r['cohen_kappa'])} · MCC {fmt(r['mcc'])}")
        print(f"      Precision {fmt(r['precision'])} · Recall {fmt(r['recall'])} · F1 {fmt(r['f1'])} · "
              f"Baseline kelas mayoritas {fmt(r['majority_baseline_accuracy'])} · Accuracy strict 3/3 {fmt(r['strict_3of3']['accuracy'])}")
        print(f"      Confusion matrix (kelas positif = Memenuhi SNI): TP {cm['TP']} · FN {cm['FN']} · FP {cm['FP']} · TN {cm['TN']}")
    print("\n  Accuracy per kota: " + " · ".join(f"{k} {fmt(v['accuracy'])}" for k, v in by_kota.items()))
    if main_scope and main_scope["majority_baseline_accuracy"] is not None and main_scope["accuracy"] is not None \
            and main_scope["accuracy"] <= main_scope["majority_baseline_accuracy"]:
        print("  Accuracy tidak lebih tinggi dari baseline kelas mayoritas: kelasnya sangat imbalanced, laporkan juga Balanced Accuracy / Kappa / MCC")

    meta = {
        "standard": "SNI 03-1733-2004 — Tata cara perencanaan lingkungan perumahan di perkotaan",
        "role": "post-hoc external domain benchmark; not used in any model training",
        "parameters": params,
        "category_rule": ("dist_ok = D_{cat}_km ≤ max_radius_km; cap_ok = n_{cat} ≥ floor(population / pop_per_unit) "
                          "OR (population < pop_per_unit AND dist_ok); category_ok = dist_ok AND cap_ok"),
        "label_rule": "sni_label = 1 if sni_compliance_score ≥ 2/3 else 0; strict = 3/3",
        "mapping_rule": ("Semantic (no Hungarian): Baik/Menengah → 1 (Memenuhi), Tinjau → 0 (Belum Memenuhi). "
                         "Core: Baik → 1 vs Tinjau → 0 only (Menengah excluded)."),
        "label_share": {"sni_label": float(kel["sni_label"].mean()),
                        "sni_label_strict": float(kel["sni_label_strict"].mean())},
        "main_scope": "HIGH_DENSITY" if res_hd else "ALL",
        "accuracy": main_scope["accuracy"] if main_scope else None,
        "core_accuracy": main_scope["core_accuracy"] if main_scope else None,
        "accuracy_pct": round(100 * main_scope["accuracy"], 1) if main_scope and main_scope["accuracy"] is not None
        else None,
        "core_accuracy_pct": round(100 * main_scope["core_accuracy"], 1)
        if main_scope and main_scope["core_accuracy"] is not None else None,
        "high_density": res_hd, "all_dki": res_all, "by_kota": by_kota,
        "caveats": ["SNI labels reuse D_{cat}_km, which is related to the clustering feature nearest_network_dist_km "
                    "(partial overlap, not a fully independent ground truth).",
                    "SNI 03-1733-2004 has no hospital entry; the kecamatan-level Puskesmas row is used as proxy.",
                    "Report balanced accuracy / Cohen's kappa / MCC alongside accuracy when classes are imbalanced."],
    }
    return kel, meta

# Main flow
def main(argv=None, raster_reader=None):
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Aksesibilitas fasilitas publik DKI Jakarta · pipeline pemodelan dual-regime adaptif")
    ap.add_argument("--base", default=str(DEFAULT_BASE), help="Root folder project (berisi Data/ dan Output/)")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--worldpop", default=None, help="Raster WorldPop (default <BASE>/Data/worldpop.tif)")
    ap.add_argument("--simulate-sparse", nargs="?", const=SIM_DEFAULT_FRAC, default=None, type=float,
                    metavar="FRAC", help="Sintesis FRAC (default 0.15) Kelurahan paling pinggir jadi permukiman sparse/dispersed untuk eksperimen pembanding")
    ap.add_argument("--sim-seed", type=int, default=RANDOM_STATE)
    ap.add_argument("--out", default=None, help="Folder output (default <BASE>/Output; saat simulasi <BASE>/Output/simulasi_sparse)")
    args = ap.parse_args(argv)
    t_start = time.time()
    # Siapkan lokasi input/output dan validasi parameter simulasi sebelum membaca data.
    base = Path(args.base)
    sim = args.simulate_sparse is not None
    if sim and not (0 < args.simulate_sparse < 1):
        sys.exit("Nilai --simulate-sparse harus di antara (0, 1)")
    out_dir = Path(args.out) if args.out else (base / "Output" / SIM_SUBDIR if sim else base / "Output")
    out_dir.mkdir(parents=True, exist_ok=True)
    worldpop = Path(args.worldpop) if args.worldpop else base / "Data" / "worldpop.tif"
    if raster_reader is None and not worldpop.exists():
        sys.exit(f"Raster WorldPop tidak ditemukan: {worldpop} (bisa diatur pakai --worldpop)")

    # Muat data wilayah, raster populasi, lalu bentuk grid analisis.
    kel, kel_geom, fac = load_inputs(base)
    grid, proj, raster = build_pop_grid(kel, kel_geom, worldpop, raster_reader)
    sim_ids = []
    # Jika diminta, buat skenario permukiman sparse dan sesuaikan fasilitasnya.
    if sim:
        grid, sim_ids = simulate_sparse(grid, kel, proj, args.simulate_sparse, args.sim_seed)
        fac, kel = thin_facilities(fac, kel, sim_ids, args.sim_seed)
    # Hitung fitur jaringan jalan, tentukan rezim wilayah, dan ukur aksesibilitas serta cakupan.
    kel, grid, road_info = road_features(base, kel, grid, fac, proj, raster)
    kel, grid, regime_meta = apply_router(kel, grid, raster, sim_ids)
    kel, grid, e2_meta, fac_R = compute_e2sfca(kel, grid, fac, proj)
    kel, grid, cov_meta = compute_coverage(kel, grid, fac, proj)
    kel["population"] = kel["P_i"].where(kel["P_i"] > 0, np.nan).fillna(kel["grid_pop"]).clip(lower=1.0)
    for c in FACILITY_TYPES:
        kel[f"{c}_per_10k"] = kel[f"n_{c}"] / kel["population"] * 1e4
    kel["facilities_per_10k"] = kel["n_facilities"] / kel["population"] * 1e4

    # Jalankan mesin analisis untuk wilayah padat, wilayah sparse, dan pola spasial keseluruhan.
    kel, hd_meta = high_density_engine(kel, args.k)
    kel, grid, sp_meta = sparse_engine(kel, grid, proj)
    kel, lisa_all_meta = lisa_all_areas(kel, proj)

    # Label final: area HIGH_DENSITY pakai K-Means, area SPARSE pakai hasil HDBSCAN+LISA
    sp = kel["regime"] == REGIME_SP
    if "kmeans_label" not in kel.columns:
        kel["kmeans_label"] = None
    kel.loc[sp, "kmeans_label"] = kel.loc[sp, "sparse_label"]
    kel["kmeans_label"] = kel["kmeans_label"].fillna(LABELS_3[1])
    kel["final_label"] = kel["kmeans_label"]
    kel["model_engine"] = np.where(sp, "HDBSCAN + LISA", "K-Means (k=3)")
    kel["access_score"] = kel["access_score_hd"].fillna(kel["access_score_sparse"]).fillna(0.0)
    kel["lisa_quadrant_display"] = np.where(sp, kel["lisa_quadrant"], kel["lisa_all_quadrant"])

    # Tambahkan skor anomali dan pilih area dengan blind spot sebagai kandidat intervensi.
    banner("[8b] Isolation Forest — Prioritas Intervensi (Top 5 seluruh DKI)")
    if_score, if_anom, gap, prio, if_meta = priority_anomalies(kel)
    kel["if_score"], kel["if_anomaly"], kel["gap_index"], kel["if_priority"] = if_score, if_anom, gap, prio
    top = kel[kel["if_priority"].notna()].sort_values("if_priority")
    if_meta["top"] = [{"rank": int(r.if_priority), "area_id": r.area_id, "kelurahan": r.kelurahan,
                       "kecamatan": r.kecamatan, "kota": r.kota, "anomaly_score": round(float(r.if_score), 4),
                       "is_anomaly": bool(r.if_anomaly), "blind_pop": round(float(r.blind_pop), 1),
                       "blind_density_per_km2": round(float(r.blind_density_per_km2), 1),
                       "coverage_rate": round(float(r.coverage_rate), 4),
                       "nearest_network_dist_km": round(float(r.nearest_network_dist_km), 3),
                       "regime": r.regime, "kmeans_label": r.kmeans_label} for r in top.itertuples(index=False)]
    for t in if_meta["top"]:
        print(f"  #{t['rank']} {t['kelurahan']:<24} blind spot {t['blind_pop']:>8,.0f} jiwa · coverage "
              f"{t['coverage_rate']:.0%} · jarak network {t['nearest_network_dist_km']:.2f} km [{t['regime']}]")

    # Validasi hasil terhadap benchmark eksternal SNI tanpa memasukkannya ke proses pelatihan.
    kel, sni_meta = evaluate_sni_benchmark(kel)

    # ---------- Eksperimen pembanding (HIGH_DENSITY vs SPARSE_DISPERSED) ----------
    # Ringkas metrik tiap rezim untuk membandingkan hasil model.
    comp_rows = []
    for reg, sub in kel.groupby("regime"):
        comp_rows.append({
            "regime": reg, "n_kelurahan": len(sub), "population": float(sub["population"].sum()),
            "effective_pop_density_mean": float(sub["effective_pop_density"].mean()),
            "sdi_mean": float(sub["sdi"].mean()), "road_density_mean": float(sub["road_density"].mean())
            if sub["road_density"].notna().any() else None,
            "travel_time_min_mean": float(sub["travel_time_min"].mean()),
            "e2sfca_score_pw": float(np.average(sub["e2sfca_score"], weights=sub["population"])),
            "e2sfca_score_sparse_pw": float(np.average(sub["e2sfca_score_sparse"], weights=sub["population"])),
            "coverage_rate_pw": float(np.average(sub["coverage_rate"], weights=sub["population"])),
            "noise_pop_share_mean": float(sub["noise_pop_share"].mean()) if sub["noise_pop_share"].notna().any()
            else None,
            "label_Baik": int((sub["final_label"] == "Baik").sum()),
            "label_Menengah": int((sub["final_label"] == "Menengah").sum()),
            "label_Tinjau": int((sub["final_label"] == "Tinjau").sum()),
            "engine": "K-Means (k=3)" if reg == REGIME_HD else "HDBSCAN + LISA",
            "simulated_units": int(sub["simulated_sparse"].sum())})
    comp = pd.DataFrame(comp_rows)

    # Simpan tabel spasial, fitur, perbandingan, grid populasi, dan ringkasan metrik.
    banner(f"[10] Tulis hasil → {out_dir}")
    kel_out = kel.drop(columns=[c for c in ("LUASWH_x",) if c in kel.columns])
    geoms_out = kel_geom
    write_geojson(out_dir / "processed_areas.geojson", kel_out, geoms_out)
    f = fac.copy()
    f = f.drop(columns=[c for c in ("kota",) if c in f.columns]).merge(
        kel[["area_id", "kelurahan", "kecamatan", "kota", "regime"]], on="area_id", how="left")
    f["R_j_per10k"] = fac_R.get("R_j", np.zeros(len(f)))
    f["demand_pop_weighted"] = fac_R.get("demand_pop", np.zeros(len(f)))
    lead = [c for c in ["name", "category", "merged_count", "area_id", "kelurahan", "kecamatan", "kota", "regime"]
            if c in f.columns]
    f = f[lead + [c for c in f.columns if c not in lead]]
    write_geojson(out_dir / "processed_facilities.geojson", f,
                  [{"type": "Point", "coordinates": [float(x), float(y)]} for x, y in zip(f["lon"], f["lat"])])
    kel_out.to_csv(out_dir / "features.csv", index=False, encoding="utf-8-sig")
    comp.to_csv(out_dir / "comparison_report.csv", index=False, encoding="utf-8-sig")

    gcols = ["lat", "lon", "x_km", "y_km", "pop_val", "kelurahan_id", "kelurahan", "kota",
             *DIST_COLS.values(), "covered", "regime", "settlement", "road_snap_km", "tt_min",
             "e2sfca", "e2sfca_sparse"]
    gout = grid[gcols].copy()
    for c in ("x_km", "y_km", "pop_val", *DIST_COLS.values(), "road_snap_km", "tt_min", "e2sfca", "e2sfca_sparse"):
        gout[c] = gout[c].astype("float32")
    try:
        gout.to_parquet(out_dir / GRID_FILE, index=False)
        grid_name = GRID_FILE
    except ImportError:
        grid_name = GRID_FILE.replace(".parquet", ".csv.gz")
        gout.to_csv(out_dir / grid_name, index=False)
        print(f"  pyarrow belum ke-install, grid penduduk disimpan sebagai {grid_name}")
    stale = out_dir / (GRID_FILE.replace(".parquet", ".csv.gz") if grid_name == GRID_FILE else GRID_FILE)
    if stale.exists():
        stale.unlink()

    cov_meta.update(file=grid_name, projection=proj, pixel_size_deg=raster["pixel_deg"])
    by = kel.groupby("kota").agg(kelurahan=("area_id", "size"), grid_pop=("grid_pop", "sum"),
                                 covered_pop=("covered_pop", "sum"), blind_pop=("blind_pop", "sum"),
                                 area_km2=("area_km2", "sum"))
    by["coverage"] = by["covered_pop"] / by["grid_pop"].clip(lower=1e-9)
    cov_meta["by_kota"] = {k: {c: float(v) for c, v in r.items()} for k, r in by.iterrows()}
    metrics = {
        "meta": {"pipeline": "dual-regime adaptive (E2SFCA + router)", "n_areas": int(len(kel)), "k": args.k,
                 "random_state": RANDOM_STATE, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "features": list(HD_FEATURES), "sparse_features": ["e2sfca_score_sparse", "travel_time_min"],
                 "label_rule": ("HIGH_DENSITY: cluster mean of access_score = +z(log1p e2sfca_score) "
                                "− z(log1p nearest_network_dist_km) − z(log1p blind_share_pct); highest→Baik. "
                                "SPARSE_DISPERSED: LISA quadrant HH→Baik, HL/LH→Menengah, LL→Tinjau"),
                 "elapsed_s": round(time.time() - t_start, 1)},
        "regime": regime_meta,
        "road_network": road_info,
        "e2sfca": e2_meta,
        "models": hd_meta.get("models", {}),
        "high_density_engine": {k: v for k, v in hd_meta.items() if k != "models"},
        "sparse_engine": sp_meta,
        "lisa_all": lisa_all_meta,
        "isolation_forest": if_meta,
        "coverage": cov_meta,
        "sni_validation": sni_meta,
        "comparison": comp.to_dict(orient="records"),
        "simulation": {"enabled": sim, "fraction": args.simulate_sparse, "seed": args.sim_seed,
                       "simulated_area_ids": sim_ids,
                       "method": ("most peripheral kelurahan (distance of pop-weighted centre from DKI centre); "
                                  f"keep settlement blobs r={SIM_SETTLE_R_KM} km around 1 seed / "
                                  f"{SIM_CELLS_PER_SETTLEMENT} px, rescale to ≈{SIM_TARGET_CELL_POP:.0f} pop/px, "
                                  f"plus {SIM_ISOLATED_SHARE:.0%} isolated households (1–6 pop); facilities inside "
                                  f"kept with probability {SIM_FACILITY_KEEP}") if sim else None},
    }
    (out_dir / "metrics.json").write_text(json.dumps(to_jsonable(metrics), ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    for p in ["processed_areas.geojson", "processed_facilities.geojson", grid_name, "features.csv",
              "comparison_report.csv", "metrics.json"]:
        print(f"  {out_dir / p}  ({(out_dir / p).stat().st_size / 1024:,.1f} KB)")

    banner("[12] Eksperimen pembanding · HIGH_DENSITY vs SPARSE_DISPERSED")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(comp.set_index("regime").T.to_string())
    print(f"\nTotal waktu {time.time() - t_start:.1f} s")
    return metrics


if __name__ == "__main__":
    main()
