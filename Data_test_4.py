# -*- coding: utf-8 -*-
import argparse
import hashlib
import re
import sys
import time
from pathlib import Path

import geopandas as gpd

BASE_DIR = Path(__file__).resolve().parent
BOUNDARY_PATH = BASE_DIR / "Data" / "jakarta_barat_2026.geojson"
NET_DIR = BASE_DIR / "Output" / "network"          # semua output disimpan di sini
OSMNX_CACHE = NET_DIR / "osmnx_cache"

GEO_CRS = "EPSG:4326"
METRIC_CRS = "EPSG:32748"            # WGS 84 / UTM 48S (proyeksi metrik untuk Jakarta)
OUT_PREFIX = "dki"
NETWORK_TYPE = "drive"
CITY_NETWORK_BUFFER_M = 1500         # buffer 1,5 km: warga di perbatasan tetap bisa akses fasilitas di kota tetangga
NETWORK_RETRIES = 3
REQUEST_TIMEOUT_S = 300

KOTA_LIST = ["Jakarta Barat", "Jakarta Pusat", "Jakarta Selatan", "Jakarta Timur", "Jakarta Utara"]
KOTA_KEYS = {"jakartabarat": "Jakarta Barat", "jakartapusat": "Jakarta Pusat",
             "jakartaselatan": "Jakarta Selatan", "jakartatimur": "Jakarta Timur",
             "jakartautara": "Jakarta Utara"}


def kota_of(v):
    k = re.sub(r"[^a-z0-9]", "", str(v).lower())
    for key, name in KOTA_KEYS.items():
        if k.endswith(key):
            return name
    return None


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def banner(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def city_polygons():
    if not BOUNDARY_PATH.exists():
        sys.exit(f"File batas wilayah tidak ditemukan: {BOUNDARY_PATH}")
    kel = gpd.read_file(BOUNDARY_PATH).to_crs(GEO_CRS)
    for c in ("KDEPUM", "WADMKK"):
        if c not in kel.columns:
            sys.exit(f"{BOUNDARY_PATH.name} tidak punya field {c}")
    kel["kota"] = kel["WADMKK"].map(kota_of)
    ok = kel["KDEPUM"].notna() & (kel["KDEPUM"].astype(str).str.strip() != "") & kel["kota"].notna() \
        & kel.geometry.notna() & ~kel.geometry.is_empty
    if (~ok).any():
        print(f"  ⚠ Skip {int((~ok).sum())} poligon tanpa KDEPUM / di luar 5 kota")
    kel = kel[ok]
    kel["geometry"] = kel.geometry.buffer(0)          # fix self-intersection
    out = {}
    for kota in KOTA_LIST:
        kk = kel[kel["kota"] == kota]
        if kk.empty:
            print(f"  ⚠ {kota} tidak ada di data batas wilayah")
            continue
        union = kk.geometry.union_all() if hasattr(kk.geometry, "union_all") else kk.unary_union
        poly = (gpd.GeoSeries([union], crs=GEO_CRS).to_crs(METRIC_CRS)
                .buffer(CITY_NETWORK_BUFFER_M).to_crs(GEO_CRS).iloc[0])
        out[kota] = (poly, len(kk))
    return out


def setup_osmnx():
    try:
        import osmnx as ox
    except ImportError:
        sys.exit("Butuh osmnx: pip install osmnx")
    OSMNX_CACHE.mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(OSMNX_CACHE)
    ox.settings.log_console = False
    if hasattr(ox.settings, "requests_timeout"):
        ox.settings.requests_timeout = REQUEST_TIMEOUT_S
    return ox


def target_path(kota: str, poly) -> Path:
    fp = hashlib.md5(poly.wkb).hexdigest()[:8]
    return NET_DIR / f"{OUT_PREFIX}_{slug(kota)}_{NETWORK_TYPE}_{fp}.graphml"


def download_city(ox, kota: str, poly, path: Path):
    last = None
    for attempt in range(1, NETWORK_RETRIES + 1):
        try:
            print(f"    Download road network (percobaan ke-{attempt}) bounds {tuple(round(v, 4) for v in poly.bounds)} …", flush=True)
            G = ox.graph_from_polygon(poly, network_type=NETWORK_TYPE, simplify=True,
                                      retain_all=False, truncate_by_edge=True)
            tmp = path.with_suffix(".graphml.part")       # tulis ke file sementara dulu, biar kalau terputus nggak ninggalin file setengah jadi
            ox.save_graphml(G, tmp)
            tmp.replace(path)
            print(f"    ✔ Node {G.number_of_nodes():,} · edge {G.number_of_edges():,} → {path.name}")
            return True
        except Exception as e:
            last = e
            print(f"    ⚠ Gagal: {e}")
            time.sleep(20 * attempt)
    print(f"    ✖ Download road network {kota} gagal: {last}")
    return False


def main():
    ap = argparse.ArgumentParser(description="Download road network (drive) DKI Jakarta per kota → Output/network/")
    ap.add_argument("--kota", action="append", choices=KOTA_LIST, help="Proses kota tertentu saja (boleh diulang)")
    ap.add_argument("--refresh", action="store_true", help="Abaikan file yang sudah ada, download ulang")
    ap.add_argument("--no-adopt", action="store_true",
                    help="Jangan pakai ulang file lama Output/network/road_<kota>.graphml (road network versi lama dari build_pipeline dengan cakupan yang sama)")
    args = ap.parse_args()

    NET_DIR.mkdir(parents=True, exist_ok=True)
    banner(f"[1] Batas kota ({BOUNDARY_PATH.name}, buffer {CITY_NETWORK_BUFFER_M} m)")
    polys = city_polygons()
    todo = args.kota or KOTA_LIST

    banner(f"[2] Download road network per kota (network_type='{NETWORK_TYPE}') → {NET_DIR}")
    ox = None
    done, failed = [], []
    for kota in todo:
        if kota not in polys:
            continue
        poly, n_kel = polys[kota]
        path = target_path(kota, poly)
        print(f"\n  ▶ {kota}: {n_kel} Kelurahan")
        stale = [p for p in NET_DIR.glob(f"{OUT_PREFIX}_{slug(kota)}_{NETWORK_TYPE}_*.graphml") if p != path]
        if stale:
            print(f"    ℹ Ada file fingerprint lama (batas atau jarak buffer berubah): {[p.name for p in stale]}; "
                  "build_pipeline cuma pakai yang terbaru, yang lama boleh dihapus manual")
        if path.exists() and not args.refresh:
            print(f"    Sudah ada, skip: {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
            done.append(kota)
            continue
        legacy = NET_DIR / f"road_{slug(kota)}.graphml"
        if legacy.exists() and not args.refresh and not args.no_adopt:
            legacy.replace(path)              # kota sama & sama-sama road network drive dengan buffer ±1,5 km → langsung dipakai ulang
            print(f"    Pakai ulang file lama {legacy.name} → {path.name} (kalau nggak mau, tambahkan --no-adopt)")
            done.append(kota)
            continue
        ox = ox or setup_osmnx()
        t0 = time.time()
        if download_city(ox, kota, poly, path):
            done.append(kota)
            print(f"    Waktu {time.time() - t0:.0f} s")
        else:
            failed.append(kota)

    banner("[3] Ringkasan")
    for p in sorted(NET_DIR.glob(f"{OUT_PREFIX}_*_{NETWORK_TYPE}_*.graphml")):
        print(f"  {p.name:<48} {p.stat().st_size / 1e6:>7.1f} MB")
    if failed:
        sys.exit(f"\nKota berikut belum selesai: {failed}. Kota yang sudah selesai tetap tersimpan; jalankan ulang script ini untuk lanjut (resume).")
    print(f"\nSelesai {len(done)} kota. Langkah berikutnya: python build_pipeline.py")


if __name__ == "__main__":
    main()
