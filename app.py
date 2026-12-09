# -*- coding: utf-8 -*-
"""
Peta Akses Fasilitas Publik — DKI Jakarta (5 kota administrasi daratan, 261 Kelurahan)
AoL Project · Streamlit + Folium

Jalankan:  streamlit run app.py
Data dicari otomatis di  <folder app.py>/Output/  lalu  <folder app.py>/  (juga cwd),
sehingga sama-sama jalan di Windows lokal maupun Streamlit Community Cloud.

Catatan performa
- GeoJSON kelurahan (per model) dan fasilitas (per filter) di-cache dengan @st.cache_data.
- Fasilitas digambar sebagai SATU lapisan GeoJSON (bukan ribuan CircleMarker).
- Koordinat poligon dibulatkan 5 desimal (~1 m) + penyederhanaan ringan.
- Key st_folium TETAP dan HTML peta hanya bergantung pada (model, filter fasilitas).
  Pilihan wilayah dikirim lewat elemen tersembunyi .jb-map-state; skrip LiveMap di peta
  membacanya dan menggambar sorotan + flyToBounds di browser → peta tidak digambar ulang (tanpa kedip).
  Ikon fasilitas di kelurahan terpilih 100%, di luar 50% (setOpacity, tanpa menggambar ulang).
  "Reset tampilan" membatalkan pilihan dan terbang kembali ke kota terpilih (atau seluruh DKI).
- Filter Kota: daftar kelurahan & ringkasan atas ikut kota terpilih; peta terbang (flyToBounds) ke kota itu
  tanpa menggambar ulang HTML peta.
- Skala kota: titik grid (~65 rb) & lingkaran layanan digambar PER UBIN di kanvas (L.GridLayer + indeks
  spasial); ikon fasilitas hanya dibuat untuk yang terlihat (zoom ≥ 13), di bawahnya titik kanvas.
- Klik poligon: sorotan + terbang ke batas kelurahan langsung di browser. Klik juga dibaca di awal skrip dari
  st.session_state["main_map"], sehingga satu klik = satu rerun.
- Efek "pudar/Running" bawaan Streamlit saat rerun dimatikan lewat CSS.
- Tambahkan ?debug=1 di URL untuk melihat waktu tiap tahap di Python.

Mode tampilan
- "Analisis Wilayah": warna kelas akses per kelurahan. Mesin adaptif dari build_pipeline.py:
  kelurahan HIGH_DENSITY → K-Means k=3 pada 3 fitur kontinu (E2SFCA · jarak jaringan jalan · % blind spot),
  kelurahan SPARSE_DISPERSED → HDBSCAN + LISA (Local Moran's I); kelurahan sparse diberi garis ungu putus-putus.
- "Cakupan Radius & Populasi": titik grid WorldPop 100 m (biru = tercakup, merah = blind spot,
  ungu putus-putus = blind spot terisolasi / noise HDBSCAN → layanan keliling), lingkaran radius layanan
  (radius × 3 di wilayah sparse) dan Top 5 anomali Isolation Forest. Radius layanan dapat diubah di sidebar.
- Dataset: "Data asli" (Output/) atau "Simulasi sparse" (Output/simulasi_sparse/, dari
  `python build_pipeline.py --simulate-sparse`) untuk membandingkan kedua mesin.
"""

import base64
import html
import json
import sys
import time
import uuid
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import streamlit as st
from branca.element import MacroElement
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:                                    # router wilayah (scope_indicators) dipakai bersama dengan pipeline
    import build_pipeline as BP
    BP_ERROR = None
except Exception as _e:                 # app tetap jalan; indikator router cakupan dinonaktifkan
    BP, BP_ERROR = None, f"{type(_e).__name__}: {_e}"

try:                                    # folium >= 0.16
    from folium.template import Template
except ImportError:                     # folium lama
    from jinja2 import Template

# =====================================================================
# Konfigurasi
# =====================================================================
DATA_FILES = ("processed_areas.geojson", "processed_facilities.geojson", "metrics.json")

LABEL_COL = "kmeans_label"   # satu-satunya model kelas akses (K-Means k=3; kelurahan Sparse: HDBSCAN + LISA)
FEATURE_NAMES = {"e2sfca_score": "Indeks E2SFCA (+)", "nearest_network_dist_km": "Jarak jaringan jalan (−)",
                 "blind_share_pct": "% penduduk blind spot (−)"}
LABEL_ORDER = ["Baik", "Menengah", "Tinjau"]
LABEL_FILL = {"Baik": "#76A89D", "Menengah": "#E8DFB5", "Tinjau": "#E6B8AF"}
LABEL_TEXT = {"Baik": "#2F5F55", "Menengah": "#7A6A2A", "Tinjau": "#8C3B2E"}
LABEL_DESC = {"Baik": "Akses tinggi", "Menengah": "Akses sedang", "Tinjau": "Perlu ditinjau"}

FAC_TYPES = {  # kategori data → (label UI dropdown, nama Indonesia, warna = warna ikon)
    "hospital": ("Hospital", "Rumah sakit", "#F97316"),
    "clinic": ("Clinic / Puskesmas", "Klinik / Puskesmas", "#F59E0B"),
    "school": ("School", "Sekolah", "#2563EB"),
}
FAC_COLORS = {k: v[2] for k, v in FAC_TYPES.items()}
FAC_ALL = "Semua fasilitas"

VIEW_MODES = ["Analisis Wilayah", "Cakupan Radius & Populasi"]
REGIME_HD, REGIME_SP = "HIGH_DENSITY", "SPARSE_DISPERSED"
REGIME_INFO = {  # kode → (nama tampilan, nama singkat, warna latar, warna teks)
    REGIME_HD: ("High-Density Urban Mode", "High-Density", "#DBEAFE", "#1E3A8A"),
    REGIME_SP: ("Sparse / Dispersed Mode", "Sparse", "#EDE9FE", "#5B21B6"),
}
LISA_DESC = {"HH": "HH · klaster akses tinggi", "LL": "LL · cold spot akses rendah",
             "HL": "HL · tinggi dikelilingi rendah", "LH": "LH · rendah dikelilingi tinggi",
             "n/a": "n/a · unit terlalu sedikit"}
MOBILE_NAME = {"hospital": "Mobile Clinic / ambulans keliling", "clinic": "Mobile Clinic (Puskesmas Keliling)",
               "school": "School Bus / kelas jarak jauh"}
DEFAULT_SPARSE_FACTOR = 3.0
DATASETS = [("Data asli", ""), ("Simulasi sparse (--simulate-sparse)", "simulasi_sparse")]
COVER_BLUE = "#2563EB"       # titik grid tercakup (Tercakup)
BLIND_RED = "#EF4444"        # titik grid blind spot (Tidak Tercakup)
NOISE_PURPLE = "#7C3AED"     # blind spot terisolasi (noise HDBSCAN) → layanan keliling
SPARSE_LINE = "#7C3AED"      # garis tepi kelurahan mode sparse
IF_COLOR = "#B91C1C"         # garis Top N anomali Isolation Forest
KOTA_LIST = ["Jakarta Barat", "Jakarta Pusat", "Jakarta Selatan", "Jakarta Timur", "Jakarta Utara"]
KOTA_ALL = "Semua Kota (DKI Jakarta)"
KOTA_SHORT = {"Jakarta Barat": "Jakbar", "Jakarta Pusat": "Jakpus", "Jakarta Selatan": "Jaksel",
              "Jakarta Timur": "Jaktim", "Jakarta Utara": "Jakut"}
# Cadangan bila kolom kota tidak ada: prefiks kode Kemendagri (31.71 Pusat … 31.75 Timur)
KOTA_BY_CODE = {"3171": "Jakarta Pusat", "3172": "Jakarta Utara", "3173": "Jakarta Barat",
                "3174": "Jakarta Selatan", "3175": "Jakarta Timur"}
ICON_MIN_ZOOM = 13          # di bawah zoom ini fasilitas = titik kanvas ringan, bukan ikon
DIST_COLS = {"school": "dist_sekolah_km", "clinic": "dist_klinik_km", "hospital": "dist_rs_km"}
DEFAULT_RADII_KM = {"school": 0.5, "clinic": 1.0, "hospital": 2.5}   # bila metrics.json tidak memuatnya
GRID_FILES = ("pop_grid_dki_jakarta.parquet", "pop_grid_dki_jakarta.csv.gz",
              "pop_grid_jakarta_barat.parquet", "pop_grid_jakarta_barat.csv.gz")   # 2 terakhir: data lama JB

SELECT_STROKE = "#1E293B"
FILL_OPACITY = 0.25          # isian wilayah lain: jalan & nama tempat tetap terbaca
FILL_OPACITY_SEL = 0.45      # isian wilayah terpilih (lapisan sorotan teratas)
SEL_COLOR = "#1D4ED8"        # garis tepi sorotan (biru terang)
FLY_DURATION = 0.7           # detik animasi flyToBounds (pilih wilayah / reset tampilan)
FLY_PADDING = 45             # px tepi saat terbang ke batas kelurahan
FLY_MAX_ZOOM = 16            # batas zoom maksimum saat terbang ke kelurahan kecil
FAC_OPACITY_DEFAULT = 1.0    # ikon fasilitas bila tidak ada kelurahan terpilih
FAC_OPACITY_DIM = 0.45       # ikon fasilitas di luar kelurahan terpilih
GRID_OPACITY_BLUE = (0.18, 0.22)   # isian titik grid tercakup (min, maks menurut jumlah penduduk)
GRID_OPACITY_RED = (0.28, 0.32)    # isian titik grid blind spot
# True  → status pilihan dikirim ke peta lewat elemen tersembunyi di halaman; HTML peta tidak berubah
#         saat memilih wilayah → peta tidak digambar ulang (tanpa kedip).
# False → mode cadangan: status ditulis di HTML peta (peta digambar ulang sekali per pilihan).
#         Gunakan bila konsol browser menampilkan "LiveMap: elemen .jb-map-state tidak ditemukan".
LIVE_CHANNEL = True

COORD_DECIMALS = 5           # ~1 m di khatulistiwa
SIMPLIFY_TOL = 2e-5          # toleransi Douglas-Peucker (derajat, ~2 m) — 261 kelurahan tetap ringan


OSM_ATTR = ('&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">'
            'OpenStreetMap contributors</a>')
# Peta dasar (yang pertama = default). CARTO kini mewajibkan API key gratis
# (tanpa key muncul watermark "API KEY REQUIRED"), jadi Voyager hanya ditambahkan
# bila CARTO_API_KEY tersedia di st.secrets atau variabel lingkungan.
BASEMAPS = [
    ("Google Maps (jalan)", "https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
     f"Peta &copy; Google · Data analisis {OSM_ATTR}", {"max_zoom": 20}),
    ("OpenStreetMap", "https://tile.openstreetmap.org/{z}/{x}/{y}.png", OSM_ATTR, {"max_zoom": 19}),
    ("Esri World Street Map",
     "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
     f"Tiles &copy; Esri · {OSM_ATTR}", {"max_zoom": 19}),
]


@st.cache_resource(show_spinner=False)
def _carto_key():
    import os
    try:
        k = st.secrets.get("CARTO_API_KEY")
    except Exception:
        k = None
    return k or os.environ.get("CARTO_API_KEY")


# Peta polos tanpa label (tanpa nama tempat/landmark komersial): hanya jalan, air, blok.
# CARTO light_nolabels sejak 25-09-2026 TIDAK lagi dilayani tanpa API key (hanya muncul
# pemberitahuan), maka: dengan CARTO_API_KEY → CARTO; tanpa key → Esri World Light Gray Base
# (tanpa label, tanpa key; detail asli s.d. zoom 16, di atasnya tile diperbesar).
PLAIN_NAME = "Peta Polos (Tanpa Label)"
CARTO_ATTR = f"{OSM_ATTR} &copy; <a href='https://carto.com/attributions' target='_blank'>CARTO</a>"


def plain_basemap(carto_key):
    if carto_key:
        return (PLAIN_NAME, "https://{s}.basemaps.cartocdn.com/light_nolabels/{z}/{x}/{y}{r}.png?key=" + carto_key,
                CARTO_ATTR, {"max_zoom": 20, "subdomains": "abcd"})
    return (PLAIN_NAME,
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            f"Tiles &copy; Esri — Esri, HERE, Garmin, {OSM_ATTR}", {"max_zoom": 20, "max_native_zoom": 16})


def basemap_list(mode2: bool, carto_key):
    plain = plain_basemap(carto_key)
    lst = [plain] + list(BASEMAPS) if mode2 else [BASEMAPS[0], plain] + list(BASEMAPS[1:])
    if carto_key:
        lst.append(("CARTO Voyager", "https://basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png?key="
                    + carto_key, CARTO_ATTR, {"max_zoom": 20}))
    return lst


# =====================================================================
# Utilitas
# =====================================================================
def find_data_dir() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [here / "Output", here, Path.cwd() / "Output", Path.cwd()]
    for d in candidates:
        if all((d / f).exists() for f in DATA_FILES):
            return d
    return None


def find_datasets() -> dict:
    main = find_data_dir()
    out = {}
    roots = [main] if main is not None else []
    here = Path(__file__).resolve().parent
    roots += [here / "Output", Path.cwd() / "Output"]
    for label, sub in DATASETS:
        for r in roots:
            d = r / sub if sub else r
            if d is not None and all((d / f).exists() for f in DATA_FILES):
                out.setdefault(label, d)
                break
    return out


def fmt_id(x, decimals=1) -> str:
    if x is None or pd.isna(x):
        return "–"
    s = f"{float(x):,.{decimals}f}"
    return s.replace(",", "\0").replace(".", ",").replace("\0", ".")


def esc(s) -> str:
    return html.escape(str(s if s is not None else ""))


def badge(label: str, small=False) -> str:
    fs = "0.72rem" if small else "0.8rem"
    return (f'<span class="badge" style="background:{LABEL_FILL.get(label, "#CBD5E1")};'
            f'color:{LABEL_TEXT.get(label, "#1E293B")};font-size:{fs}">{esc(label)}</span>')


def regime_badge(regime: str, short=False, small=False) -> str:
    name, sname, bg, fg = REGIME_INFO.get(regime, REGIME_INFO[REGIME_HD])
    fs = "0.72rem" if small else "0.8rem"
    return (f'<span class="badge" style="background:{bg};color:{fg};font-size:{fs};'
            f'border:1px solid {fg}33">{"▦ " if regime == REGIME_HD else "⁘ "}{esc(sname if short else name)}</span>')


def fnum(x, default=np.nan):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


# ---------- Penyederhanaan geometri (tanpa shapely) ----------
def _rdp(pts, tol):
    n = len(pts)
    if n < 3:
        return pts
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    tol2 = tol * tol
    while stack:
        a, b = stack.pop()
        ax, ay = pts[a]
        bx, by = pts[b]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        best, idx = -1.0, -1
        for i in range(a + 1, b):
            px, py = pts[i]
            if L2 == 0:
                d2 = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
                d2 = (px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2
            if d2 > best:
                best, idx = d2, i
        if best > tol2:
            keep[idx] = True
            stack += [(a, idx), (idx, b)]
    return [p for p, k in zip(pts, keep) if k]


def _slim_ring(ring):
    r = [[round(p[0], COORD_DECIMALS), round(p[1], COORD_DECIMALS)] for p in ring]
    dedup = [r[0]] + [p for i, p in enumerate(r[1:], 1) if p != r[i - 1]]
    s = _rdp(dedup, SIMPLIFY_TOL)
    if s[0] != s[-1]:
        s.append(s[0])
    return s if len(s) >= 4 else (dedup if len(dedup) >= 4 else r)


def slim_geom(g):
    if not g:
        return g
    if g["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": [_slim_ring(r) for r in g["coordinates"]]}
    if g["type"] == "MultiPolygon":
        return {"type": "MultiPolygon",
                "coordinates": [[_slim_ring(r) for r in poly] for poly in g["coordinates"]]}
    return g


def geom_bbox(geom):
    xs, ys = [], []
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for rings in polys:
        for ring in rings:
            for pt in ring:
                xs.append(pt[0]); ys.append(pt[1])
    return [[min(ys), min(xs)], [max(ys), max(xs)]]


@st.cache_data(show_spinner=False)
def load_data(data_dir: str):
    d = Path(data_dir)
    areas_fc = json.loads((d / "processed_areas.geojson").read_text(encoding="utf-8"))
    fac_fc = json.loads((d / "processed_facilities.geojson").read_text(encoding="utf-8"))
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))

    # area_id selalu string unik & tidak kosong. Data DKI bisa memuat kelurahan tanpa kode (NaN/None);
    # di pandas ≥ 3 astype(str) MEMPERTAHANKAN NaN → sorted() gagal ('<' antara float dan str).
    seen = set()
    for i, f in enumerate(areas_fc["features"]):
        pr = f.setdefault("properties", {})
        v = pr.get("area_id")
        aid = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
        if aid.lower() in ("", "nan", "none", "<na>"):
            aid = f"KEL-{i + 1:04d}"
        base, k = aid, 2
        while aid in seen:
            aid, k = f"{base}-{k}", k + 1
        seen.add(aid)
        pr["area_id"] = aid
    areas = pd.DataFrame([f["properties"] for f in areas_fc["features"]])
    geoms = {f["properties"]["area_id"]: slim_geom(f["geometry"]) for f in areas_fc["features"]}

    fac = pd.DataFrame([f["properties"] for f in fac_fc["features"]])
    if "lon" not in fac.columns or "lat" not in fac.columns:
        fac["lon"] = [f["geometry"]["coordinates"][0] for f in fac_fc["features"]]
        fac["lat"] = [f["geometry"]["coordinates"][1] for f in fac_fc["features"]]
    fac["lon"] = fac["lon"].astype(float).round(COORD_DECIMALS)
    fac["lat"] = fac["lat"].astype(float).round(COORD_DECIMALS)
    if "category" not in fac.columns:
        fac["category"] = fac.get("amenity")
    fac["name"] = fac.get("name", pd.Series(index=fac.index, dtype=object)).fillna("(tanpa nama)")

    areas["kota"] = [kota_of_row(r) for r in areas.to_dict("records")]
    # Kompatibel dengan keluaran pipeline lama: kolom baru diberi nilai bawaan
    defaults = {"regime": REGIME_HD, "e2sfca_score": np.nan, "e2sfca_score_sparse": np.nan,
                "travel_time_min": np.nan, "sdi": np.nan, "effective_pop_density": np.nan,
                "lisa_quadrant_display": None, "lisa_quadrant": None, "lisa_all_quadrant": None,
                "lisa_p": np.nan, "lisa_all_p": np.nan, "noise_pop_share": np.nan, "n_settlements": np.nan,
                "n_facilities": np.nan, "regime_reason": "", "simulated_sparse": False, "road_density": np.nan,
                "facilities_per_10k": np.nan, "population": np.nan, "access_score": 0.0,
                "nearest_network_dist_km": np.nan}
    for c, v in defaults.items():
        if c not in areas.columns:
            areas[c] = v
    areas["regime"] = areas["regime"].where(areas["regime"].isin([REGIME_HD, REGIME_SP]), REGIME_HD)
    if LABEL_COL not in areas.columns:
        areas[LABEL_COL] = "Menengah"
    areas[LABEL_COL] = areas[LABEL_COL].fillna("Menengah")
    kmap = dict(zip(areas["area_id"], areas["kota"]))
    if "area_id" in fac.columns:
        fac["area_id"] = [str(a).strip() if a is not None and pd.notna(a) else None for a in fac["area_id"]]
        fac["kota"] = [kmap.get(a) if a else None for a in fac["area_id"]]
    else:
        fac["area_id"], fac["kota"] = None, None

    bboxes = {aid: geom_bbox(g) for aid, g in geoms.items() if g}
    bounds = _union_bounds(bboxes.values())
    return areas, geoms, bboxes, fac, metrics, bounds


def _union_bounds(bbs):
    bbs = list(bbs)
    return [[min(b[0][0] for b in bbs), min(b[0][1] for b in bbs)],
            [max(b[1][0] for b in bbs), max(b[1][1] for b in bbs)]]


def kota_of_row(r: dict):
    for c in ("kota", "wadmkk", "WADMKK"):
        v = r.get(c)
        if isinstance(v, str) and v.strip():
            vv = " ".join(v.lower().replace("kota", " ").replace("adm.", " ").replace("administrasi", " ").split())
            for k in KOTA_LIST:
                if vv == k.lower() or ("jakarta" in vv and vv.split()[-1] == k.lower().split()[-1]):
                    return k
    digits = "".join(ch for ch in str(r.get("area_id", "")) if ch.isdigit())
    return KOTA_BY_CODE.get(digits[:4], "Lainnya")


@st.cache_data(show_spinner=False)
def kota_bounds(data_dir: str) -> dict:
    areas, _g, bboxes, *_ = load_data(data_dir)
    out = {KOTA_ALL: _union_bounds(bboxes.values())}
    for k, sub in areas.groupby("kota"):
        bbs = [bboxes[a] for a in sub["area_id"] if a in bboxes]
        if bbs:
            out[k] = _union_bounds(bbs)
    return out


def _center_of(r, geom):
    lat, lon = getattr(r, "cen_lat", None), getattr(r, "cen_lon", None)
    if lat is not None and lon is not None and pd.notna(lat) and pd.notna(lon):
        return [round(float(lat), 6), round(float(lon), 6)]
    (s_, w_), (n_, e_) = geom_bbox(geom)
    return [round((s_ + n_) / 2, 6), round((w_ + e_) / 2, 6)]


@st.cache_data(show_spinner=False)
def areas_fc_for_model(data_dir: str, label_col: str):
    areas, geoms, *_ = load_data(data_dir)
    feats = []
    for r in areas.itertuples(index=False):
        lab = getattr(r, label_col)
        sp = r.regime == REGIME_SP
        feats.append({"type": "Feature", "geometry": geoms[str(r.area_id)],
                      "properties": {"area_id": str(r.area_id), "kelurahan": r.kelurahan,
                                     "kecamatan": r.kecamatan, "kota": r.kota, "status": lab,
                                     "mode": REGIME_INFO[r.regime][1] + (" (HDBSCAN + LISA)" if sp else ""),
                                     "e2sfca": fmt_id(r.e2sfca_score_sparse if sp else r.e2sfca_score, 2),
                                     "jarak": f"{fmt_id(r.nearest_network_dist_km)} km · "
                                              f"{fmt_id(r.travel_time_min, 1)} mnt",
                                     "_fill": LABEL_FILL.get(lab, "#CBD5E1"), "_sp": 1 if sp else 0,
                                     "_c": _center_of(r, geoms[str(r.area_id)])}})
    return {"type": "FeatureCollection", "features": feats}


def _in_ring(x, y, ring):
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-300) + xi:
            inside = not inside
        j = i
    return inside


def point_in_geom(lon, lat, geom) -> bool:
    if not geom:
        return False
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for rings in polys:
        if rings and _in_ring(lon, lat, rings[0]) and not any(_in_ring(lon, lat, h) for h in rings[1:]):
            return True
    return False


def area_at(lon, lat, geoms, bboxes=None):
    for aid, g in geoms.items():
        if bboxes is not None:
            (s, w), (n, e) = bboxes[aid]
            if not (s <= lat <= n and w <= lon <= e):
                continue
        if point_in_geom(lon, lat, g):
            return aid
    return None


class LiveMap(MacroElement):
    """Skrip Leaflet standar (anak dari folium.Map, seperti plugin folium) yang membuat peta
    TIDAK PERLU digambar ulang saat wilayah dipilih:

    - Sorotan wilayah terpilih (halo putih + garis biru) dibuat di browser, bukan di HTML peta.
    - Status pilihan {sel, token, action} dibaca dari elemen tersembunyi di halaman Streamlit
      (.jb-map-state) setiap 120 ms. Karena status itu TIDAK ada di HTML peta, HTML peta identik
      antar-rerun → streamlit-folium tidak menggambar ulang peta (tanpa kedip).
    - Klik poligon: sorotan + flyToBounds ke batas kelurahan langsung di browser, sebelum server menjawab.
    - Ikon fasilitas: di dalam kelurahan terpilih 100%, di luar 50% (window.__jbFacFocus dari
      FacilityIcons; hanya setOpacity pada marker yang sudah ada, tanpa menggambar ulang).
    - Status tanpa pilihan (sel = null, mis. setelah "Reset tampilan"): sorotan dihapus, semua ikon normal.
    - Aksi "kota" (Filter Kota) / "reset": flyToBounds ke st.bounds (batas kota terpilih atau seluruh DKI).
    - Zoom/center pengguna disimpan di sessionStorage, dipulihkan bila peta memang digambar ulang
      (ganti model / filter fasilitas).
    - Bila init_state diberikan (mode cadangan LIVE_CHANNEL=False), status dibaca dari HTML.
    Semua dibungkus try/catch: kegagalan skrip tidak pernah membuat peta kosong."""
    _template = Template("""
{% macro script(this, kwargs) %}
(function () {
  try {
    var map = {{ this._parent.get_name() }};
    var areas = {{ this.areas.get_name() }};
    var fac = {{ this.fac.get_name() if this.fac else "null" }};
    var KEY = "jb_peta_view_v3";
    var full = {{ this.full_js }};
    var dur = {{ this.duration }}, PAD = {{ this.padding }}, MAXZ = {{ this.max_zoom }};
    var HALO = {fill: false, color: "#FFFFFF", weight: 9, opacity: 0.9};
    var SELC = {{ this.color_js }}, SELF = {{ this.fill_sel }};

    var byId = {}, layerById = {};
    areas.eachLayer(function (l) {
      if (l.feature && l.feature.properties) {
        byId[l.feature.properties.area_id] = l.feature;
        layerById[l.feature.properties.area_id] = l;
      }
    });
    // Terbang ke batas kelurahan: zoom menyesuaikan luas wilayah (maks. MAXZ)
    var flyArea = function (id, layer) {
      var l = layer || layerById[id];
      if (!l || !l.getBounds) { return; }
      map.flyToBounds(l.getBounds(), {padding: [PAD, PAD], maxZoom: MAXZ, duration: dur});
    };
    var flyFull = function (b) { map.flyToBounds(b || full, {padding: [20, 20], duration: dur}); };
    // Ikon fasilitas: 100% di kelurahan terpilih, 50% di luar; semua normal bila tidak ada pilihan
    var setFac = function (id) {
      window.__jbFacPending = id;
      if (typeof window.__jbFacFocus === "function") { window.__jbFacFocus(id); }
    };
    var load = function () {
      try { return JSON.parse(window.sessionStorage.getItem(KEY) || "null") || {}; } catch (e) { return {}; }
    };
    var put = function (o) { try { window.sessionStorage.setItem(KEY, JSON.stringify(o)); } catch (e) {} };
    var saveView = function () {
      try { var s = load(); var c = map.getCenter(); s.c = [c.lat, c.lng]; s.z = map.getZoom(); put(s); } catch (e) {}
    };

    // 1) Pulihkan tampilan terakhir pengguna (hanya relevan bila peta digambar ulang)
    var s0 = load();
    if (s0.c && s0.z !== undefined && s0.z !== null) { map.setView(s0.c, s0.z, {animate: false}); }
    else { map.fitBounds(full, {padding: [10, 10], animate: false}); }
    map.on("moveend", saveView);
    map.on("zoomend", saveView);

    // 2) Sorotan di browser
    var hl = null, current = null;
    var highlight = function (id) {
      id = id || null;
      if (id === current) { return; }
      if (hl) { map.removeLayer(hl); hl = null; }
      var f = id ? byId[id] : null;
      current = f ? id : null;
      setFac(current);
      if (!f) { return; }
      hl = L.featureGroup([
        L.geoJSON(f, {interactive: false, style: HALO}),
        L.geoJSON(f, {interactive: false, style: {fillColor: f.properties._fill, fillOpacity: SELF,
                                                  color: SELC, weight: 5, opacity: 1.0}})
      ]).addTo(map);
      if (fac && fac.bringToFront) { fac.bringToFront(); }
    };

    // 3) Terapkan status dari server (sekali per token per tab)
    var apply = function (st) {
      if (!st) { return; }
      highlight(st.sel);
      var s = load();
      if (st.token && st.token !== s.done) {
        if (st.action === "reset" || st.action === "kota") {
          if (st.sel && st.action === "kota") { flyArea(st.sel); }   // pilihan tetap di dalam kota
          else { flyFull(st.bounds); }
        } else if (st.action === "pan" && st.sel && s.pre !== st.sel) {
          flyArea(st.sel);                      // dari tombol "Pilih" di sidebar
        }
        s = load(); s.done = st.token; s.pre = null; put(s);
      }
    };

    // 4) Klik poligon → umpan balik instan (server tetap menerima last_clicked)
    areas.on("click", function (e) {
      try {
        var f = e.layer && e.layer.feature;
        if (!f || !f.properties) { return; }
        var id = f.properties.area_id;
        if (id === current) { return; }
        highlight(id);
        var s = load(); s.pre = id; put(s);     // server tidak perlu terbang lagi
        flyArea(id, e.layer);
      } catch (err) { if (window.console) { console.warn("LiveMap click:", err); } }
    });

    // 5) Sumber status: HTML (mode cadangan) atau elemen tersembunyi di halaman Streamlit
    var init = {{ this.init_js }};
    if (init) { apply(init); return; }
    var findChannel = function () {
      var w = window;
      for (var i = 0; i < 5; i++) {
        try {
          var el = w.document.querySelector(".jb-map-state");
          if (el) { return el; }
        } catch (e) {}
        if (!w.parent || w.parent === w) { break; }
        w = w.parent;
      }
      return null;
    };
    var last = null, warned = false, t0 = Date.now();
    var poll = function () {
      try {
        var el = findChannel();
        if (!el) {
          if (!warned && Date.now() - t0 > 3000 && window.console) {
            console.warn("LiveMap: elemen .jb-map-state tidak ditemukan — set LIVE_CHANNEL = False di app.py");
            warned = true;
          }
          return;
        }
        var txt = el.textContent;
        if (txt === last) { return; }
        last = txt;
        apply(JSON.parse(txt));
      } catch (err) { if (window.console) { console.warn("LiveMap poll:", err); } }
    };
    if (window.__jbLivePoll) { clearInterval(window.__jbLivePoll); }   // peta lama (sebelum digambar ulang)
    poll();
    window.__jbLivePoll = setInterval(poll, 120);
  } catch (err) {
    if (window.console) { console.warn("LiveMap:", err); }
  }
})();
{% endmacro %}
""")

    def __init__(self, areas, fac, full_bounds, init_state=None, duration=FLY_DURATION,
                 padding=FLY_PADDING, max_zoom=FLY_MAX_ZOOM):
        super().__init__()
        self._name = "LiveMap"
        self.areas, self.fac = areas, fac
        self.padding, self.max_zoom = int(padding), int(max_zoom)
        self.full_js = json.dumps(full_bounds)
        self.init_js = json.dumps(init_state)
        self.color_js = json.dumps(SEL_COLOR)
        self.fill_sel = float(FILL_OPACITY_SEL)
        self.duration = float(duration)


# =====================================================================
# Ikon peta gaya "Block" (SVG inline, outline putih + kontur gelap + bayangan)
# =====================================================================
ICON_DEFS = {
    "hospital": {   # oranye: blok membulat dengan potongan salib tebal
        "color": "#F97316",
        "blocks": ['<rect x="5" y="5" width="22" height="22" rx="6"/>'],
        "cuts": ['<path d="M13.5 9.5h5v4h4v5h-4v4h-5v-4h-4v-5h4z"/>'],
    },
    "clinic": {     # amber: kotak P3K (pegangan + badan) dengan salib kecil
        "color": "#F59E0B",
        "blocks": ['<path d="M11.5 6h9a2.5 2.5 0 0 1 2.5 2.5V11h-3V9h-8v2h-3V8.5A2.5 2.5 0 0 1 11.5 6z"/>',
                   '<rect x="4" y="11" width="24" height="16" rx="4.5"/>'],
        "cuts": ['<path d="M14.25 14h3.5v3h3v3.5h-3v3h-3.5v-3h-3V17h3z"/>'],
    },
    "school": {     # biru: topi toga (atas belah ketupat + badan + rumbai)
        "color": "#2563EB",
        "blocks": ['<path d="M16 4.5 29 11 16 17.5 3 11z" stroke-linejoin="round"/>',
                   '<path d="M8.5 15.5 16 19.3l7.5-3.8V22c0 2.2-3.4 4.5-7.5 4.5S8.5 24.2 8.5 22z"/>',
                   '<rect x="25.2" y="12" width="2.8" height="10" rx="1.4"/>'],
        "cuts": ['<circle cx="16" cy="11" r="2.2"/>'],
    },
}


def icon_svg(kind: str, size: int = 28) -> str:
    d = ICON_DEFS[kind]
    blocks, cuts = "".join(d["blocks"]), "".join(d["cuts"])
    ring = f'<g fill="none" stroke="{d["ring"]}" stroke-width="2.6">{blocks}</g>' if d.get("ring") else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="-2 -2 36 36">'
        '<defs><filter id="s" x="-30%" y="-30%" width="160%" height="160%">'
        '<feDropShadow dx="0" dy="2" stdDeviation="1.5" flood-color="#000" flood-opacity="0.3"/>'
        '</filter></defs><g filter="url(#s)">'
        f'<g fill="#0F172A" stroke="#0F172A" stroke-width="6.5" stroke-linejoin="round" opacity="0.35">{blocks}</g>'
        f'<g fill="#FFFFFF" stroke="#FFFFFF" stroke-width="5" stroke-linejoin="round">{blocks}</g>'
        f'<g fill="{d["color"]}">{blocks}</g>{ring}<g fill="#FFFFFF">{cuts}</g></g></svg>'
    )


@st.cache_data(show_spinner=False)
def icon_uri(kind: str, size: int = 28) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(icon_svg(kind, size).encode()).decode()


def icon_img(kind: str, size: int = 18, style: str = "") -> str:
    return (f'<img src="{icon_uri(kind, size)}" width="{size}" height="{size}" '
            f'style="vertical-align:middle;{style}" alt="">')


def _js(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


# =====================================================================
# Data grid penduduk (hasil build_pipeline.py)
# =====================================================================
@st.cache_data(show_spinner=False)
def load_grid(data_dir: str, preferred: str = None):
    d = Path(data_dir)
    names = ([preferred] if preferred else []) + list(GRID_FILES)
    for n in names:
        p = d / n
        if p.exists():
            g = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            g["kelurahan_id"] = g["kelurahan_id"].astype(str)
            if "regime" not in g.columns:               # grid lama: semua dianggap High-Density
                g["regime"] = 0
            g["regime"] = pd.to_numeric(g["regime"], errors="coerce").fillna(0).astype("int8")
            if "road_snap_km" not in g.columns:
                g["road_snap_km"] = 0.0
            return g
    return None


def cell_radii(regime_arr, radii: dict, factor: float) -> dict:
    scale = np.where(np.asarray(regime_arr) == 1, float(factor), 1.0)
    return {c: float(radii[c]) * scale for c in radii}


def coverage_flags(D: dict, radii: dict, active, rule: str):
    flags = [np.nan_to_num(D[c], nan=np.inf) <= radii[c] for c in active]
    if len(flags) == 1:
        return flags[0]
    return np.logical_and.reduce(flags) if rule == "all" else np.logical_or.reduce(flags)


@st.cache_data(show_spinner=False, max_entries=64)
def coverage_view(data_dir: str, grid_file, fac_cat, radii_items: tuple, rule: str,
                  factor: float = DEFAULT_SPARSE_FACTOR):
    g = load_grid(data_dir, grid_file)
    regime = g["regime"].to_numpy()
    radii = cell_radii(regime, dict(radii_items), factor)
    w = g["pop_val"].to_numpy("float64")
    D = {c: g[DIST_COLS[c]].to_numpy("float64") for c in FAC_TYPES}
    active = [fac_cat] if fac_cat else list(FAC_TYPES)
    cov = coverage_flags(D, radii, active, rule)
    if "settlement" in g.columns:
        noise = (g["settlement"].to_numpy() == -1) & (regime == 1) & ~cov
    else:
        noise = np.zeros(len(g), dtype=bool)
    return {"cov": cov, "noise": noise, "pop_total": float(w.sum()), "pop_cov": float(w[cov].sum()),
            "mobile_pop": float(w[noise].sum()), "mobile_cells": int(noise.sum())}


class FacilityIcons(MacroElement):
    """Fasilitas untuk skala kota (ribuan titik), tanpa ribuan elemen DOM sekaligus:

    - zoom < MIN_ZOOM: titik kecil berwarna digambar per ubin di kanvas (L.GridLayer, tanpa event);
    - zoom ≥ MIN_ZOOM: ikon SVG (L.marker) HANYA untuk fasilitas di dalam tampilan (+25 % tepi);
      ditambah/dihapus otomatis saat peta digeser/di-zoom (viewport culling).
    Titik: [lat, lon, indeks_jenis, nama_html, indeks_area, penduduk_dalam_radius, radius_m].

    - window.__jbFacFocus(area_id|null) untuk LiveMap: 100 % di kelurahan terpilih, redup di luar.
    - Klik ikon → fasilitas terpilih (murni di browser, tanpa rerun): ikon diperbesar, lingkaran radius
      layanan ditebalkan, peta terbang ke lingkaran, popup info. Klik lagi / tutup popup / klik peta → batal."""
    _template = Template("""
{% macro script(this, kwargs) %}
(function () {
  try {
    var map = {{ this._parent.get_name() }};
    var URIS = {{ this.uris_js }}, URIS_BIG = {{ this.uris_big_js }}, NAMES = {{ this.names_js }};
    var SZ = {{ this.size }}, BIG = {{ this.size_big }}, MINZ = {{ this.min_zoom }};
    var RADII = {{ this.radii_js }}, COLORS = {{ this.colors_js }}, AREA_NAMES = {{ this.area_names_js }};
    var mkIcon = function (u, s) {
      return L.icon({iconUrl: u, iconSize: [s, s], iconAnchor: [s / 2, s / 2], tooltipAnchor: [0, -s / 2 + 3],
                     popupAnchor: [0, -s / 2]});
    };
    var icons = URIS.map(function (u) { return mkIcon(u, SZ); });
    var bigIcons = URIS_BIG.map(function (u) { return mkIcon(u, BIG); });
    var pts = {{ this.points_js }}, AREA = {{ this.areas_js }};
    var DEF = {{ this.op_default }}, DIM = {{ this.op_dim }};
    var g = L.layerGroup().addTo(map), all = [];
    var fmt = function (x, d) {
      return Number(x).toLocaleString("id-ID", {minimumFractionDigits: d || 0, maximumFractionDigits: d || 0});
    };
    var focused;   // undefined → belum pernah diterapkan
    var curFocus = function () { return focused === undefined ? null : focused; };
    var styleMarker = function (k) {
      var id = curFocus(), inside = id !== null && all[k].area === id;
      all[k].mk.setOpacity(id === null ? DEF : (inside ? 1.0 : DIM));
      all[k].mk.setZIndexOffset(inside ? 1000 : 0);
    };

    // --- fasilitas terpilih (klik ikon)
    var selK = null, selLayer = null, selPopup = null;
    var clearFac = function () {
      if (selK === null) { return; }
      var k = selK;
      selK = null;
      if (selLayer) { map.removeLayer(selLayer); selLayer = null; }
      all[k].mk.setIcon(icons[pts[k][2]]);
      styleMarker(k);
      if (selPopup) { var pp = selPopup; selPopup = null; map.closePopup(pp); }
      refresh();
    };
    var selectFac = function (k) {
      if (selK === k) { clearFac(); return; }
      clearFac();
      selK = k;
      var p = pts[k], mk = all[k].mk, col = COLORS[p[2]];
      var r = (p.length > 6 && p[6] > 0) ? p[6] : RADII[p[2]];   // radius per fasilitas (×3 di wilayah sparse)
      selLayer = L.featureGroup([
        L.circle([p[0], p[1]], {radius: r, interactive: false, fill: false,
                                color: "#FFFFFF", weight: 8, opacity: 0.95}),
        L.circle([p[0], p[1]], {radius: r, interactive: false, color: col, weight: 3.5, opacity: 1,
                                fillColor: col, fillOpacity: 0.16})
      ]).addTo(map);
      mk.setIcon(bigIcons[p[2]]);
      mk.setOpacity(1);
      mk.setZIndexOffset(3000);
      var area = p[4] >= 0 ? AREA_NAMES[p[4]] : "–";
      var popTxt = p[5] >= 0
        ? "<div class='jb-fpop-v'>" + fmt(p[5]) + " <span>jiwa</span></div><div class='jb-fpop-k'>penduduk dalam radius (bagian di wilayah studi)</div>"
        : "";
      var html = "<div class='jb-fpop' style='--c:" + col + "'>"
        + "<div class='jb-fpop-t'>" + NAMES[p[2]] + "</div>"
        + "<div class='jb-fpop-n'>" + p[3] + "</div>"
        + "<div class='jb-fpop-m'>Kel. " + area + " · radius layanan " + fmt(r / 1000, 1) + " km</div>"
        + popTxt + "</div>";
      selPopup = L.popup({autoPan: false, closeButton: true, offset: [0, -BIG / 2 + 4], maxWidth: 260})
        .setLatLng([p[0], p[1]]).setContent(html);
      selPopup.on("remove", function () { if (selPopup) { selPopup = null; clearFac(); } });
      selPopup.openOn(map);
      map.flyToBounds(selLayer.getBounds(), {padding: [55, 55], maxZoom: 17, duration: 0.6});
    };

    for (var i = 0; i < pts.length; i++) {
      var p = pts[i];
      var mk = L.marker([p[0], p[1]], {icon: icons[p[2]], keyboard: false, riseOnHover: true, opacity: DEF});
      mk.bindTooltip("<b>" + p[3] + "</b><br>" + NAMES[p[2]] + " · klik untuk melihat radius", {direction: "top"});
      (function (k) {
        mk.on("click", function (e) {
          if (e && e.originalEvent && L.DomEvent) { L.DomEvent.stopPropagation(e.originalEvent); }
          selectFac(k);
        });
      })(i);
      all.push({mk: mk, area: p[4] >= 0 ? AREA[p[4]] : null, on: false, ll: L.latLng(p[0], p[1])});
    }

    // --- zoom rendah: titik kecil di kanvas per ubin (ringan untuk ribuan fasilitas)
    var dpane = map.getPane("jbFacDots") || map.createPane("jbFacDots");
    dpane.style.zIndex = 450; dpane.style.pointerEvents = "none";
    var CELL = 0.02, cidx = {};
    for (var j = 0; j < pts.length; j++) {
      var kc = Math.floor(pts[j][0] / CELL) + "_" + Math.floor(pts[j][1] / CELL);
      (cidx[kc] || (cidx[kc] = [])).push(j);
    }
    var Dots = L.GridLayer.extend({
      createTile: function (coords) {
        var tile = L.DomUtil.create("canvas", "leaflet-tile"), size = this.getTileSize();
        tile.width = size.x; tile.height = size.y;
        if (coords.z >= MINZ) { return tile; }
        var ctx = tile.getContext("2d"), z = coords.z, nwPx = coords.scaleBy(size);
        var nw = map.unproject(nwPx, z), se = map.unproject(nwPx.add(size), z);
        var pad = 6 * (se.lng - nw.lng) / size.x, id = curFocus(), r = z < 11 ? 2.2 : 3.2;
        for (var a = Math.floor((se.lat - pad) / CELL); a <= Math.floor((nw.lat + pad) / CELL); a++) {
          for (var b = Math.floor((nw.lng - pad) / CELL); b <= Math.floor((se.lng + pad) / CELL); b++) {
            var arr = cidx[a + "_" + b];
            if (!arr) { continue; }
            for (var t = 0; t < arr.length; t++) {
              var q = pts[arr[t]], P = map.project([q[0], q[1]], z).subtract(nwPx);
              var inside = id !== null && AREA[q[4]] === id;
              ctx.globalAlpha = id === null || inside ? 0.95 : 0.35;
              ctx.beginPath(); ctx.arc(P.x, P.y, r, 0, 2 * Math.PI);
              ctx.fillStyle = COLORS[q[2]]; ctx.fill();
              ctx.lineWidth = 1; ctx.strokeStyle = "#FFFFFF"; ctx.stroke();
            }
          }
        }
        return tile;
      }
    });
    var dots = new Dots({pane: "jbFacDots", tileSize: 256, updateWhenZooming: false}).addTo(map);

    // --- zoom tinggi: ikon hanya di dalam tampilan (viewport culling)
    var refresh = function () {
      var z = map.getZoom(), b = map.getBounds().pad(0.25);
      for (var k = 0; k < all.length; k++) {
        var want = k === selK || (z >= MINZ && b.contains(all[k].ll));
        if (want && !all[k].on) { styleMarker(k); g.addLayer(all[k].mk); all[k].on = true; }
        else if (!want && all[k].on) { g.removeLayer(all[k].mk); all[k].on = false; }
      }
    };
    map.on("moveend", refresh);
    map.on("zoomend", refresh);
    map.on("click", clearFac);          // klik di tempat lain (termasuk poligon kelurahan) → batal
    refresh();

    window.__jbFacFocus = function (id) {
      id = id || null;
      if (id === focused) { return; }
      focused = id;
      for (var k = 0; k < all.length; k++) {
        if (k === selK) { continue; }   // fasilitas terpilih tetap menonjol
        styleMarker(k);
      }
      dots.redraw();                    // titik kanvas (zoom rendah) ikut redup/terang
    };
    if (window.__jbFacPending !== undefined) { window.__jbFacFocus(window.__jbFacPending); }
  } catch (err) { if (window.console) { console.warn("FacilityIcons:", err); } }
})();
{% endmacro %}
""")

    def __init__(self, points, area_ids, area_names, kinds, radii_km: dict, size=26, size_big=40,
                 min_zoom=None):
        super().__init__()
        self._name = "FacilityIcons"
        self.points_js = points if isinstance(points, str) else _js(points)       # boleh string JSON ter-cache
        self.areas_js = area_ids if isinstance(area_ids, str) else _js(area_ids)
        self.area_names_js = area_names if isinstance(area_names, str) else _js(area_names)
        self.uris_js = _js([icon_uri(k, size) for k in kinds])
        self.uris_big_js = _js([icon_uri(k, size_big) for k in kinds])
        self.names_js = _js([FAC_TYPES[k][1] for k in kinds])
        self.radii_js = _js([int(round(float(radii_km[k]) * 1000)) for k in kinds])
        self.colors_js = _js([FAC_COLORS[k] for k in kinds])
        self.size, self.size_big = int(size), int(size_big)
        self.min_zoom = int(ICON_MIN_ZOOM if min_zoom is None else min_zoom)
        self.op_default = float(FAC_OPACITY_DEFAULT)
        self.op_dim = float(FAC_OPACITY_DIM)


class CoverageOverlay(MacroElement):
    """Mode 2: lingkaran radius layanan + titik grid penduduk (biru tercakup / merah blind spot).
    Skala kota (~65 rb titik, ribuan lingkaran) → digambar PER UBIN di kanvas (L.GridLayer) dengan
    indeks spasial sel 0,02°: hanya ubin yang terlihat yang digambar, dan ubin di-cache oleh Leaflet.
    Pane tersendiri DI BAWAH poligon kelurahan dengan pointer-events:none → klik kelurahan tetap jalan."""
    _template = Template("""
{% macro script(this, kwargs) %}
(function () {
  try {
    var map = {{ this._parent.get_name() }};
    var pane = map.getPane("jbCov") || map.createPane("jbCov");
    pane.style.zIndex = 350; pane.style.pointerEvents = "none";
    // Titik grid dikodekan [baris, kolom, penduduk, status]: lat = LAT0 − baris·RES, lon = LON0 + kolom·RES
    // status 0 = blind spot (merah), 1 = tercakup (biru), 2 = blind spot terisolasi / noise HDBSCAN (ungu, putus-putus)
    var pts = {{ this.points_js }}, P95 = {{ this.p95 }};
    var ENC = {{ this.enc }}, LAT0 = {{ this.lat0 }}, LON0 = {{ this.lon0 }}, RES = {{ this.res }};
    var BLUE = {{ this.blue_js }}, RED = {{ this.red_js }}, PURPLE = {{ this.purple_js }};
    var OB = {{ this.op_blue_js }}, OR = {{ this.op_red_js }};   // [min, maks] isian (latar lembut)
    var COLS = {{ this.colors_js }}, circles = {{ this.circles_js }};
    var CW = {{ this.c_weight }}, CO = {{ this.c_opacity }}, CF = {{ this.c_fill }};
    var CELL = 0.02;
    var n = pts.length, LA = new Float64Array(n), LO = new Float64Array(n), RAD = new Float32Array(n),
        OP = new Float32Array(n), CV = new Uint8Array(n), idx = {};
    for (var i = 0; i < n; i++) {
      var p = pts[i];
      LA[i] = ENC ? LAT0 - p[0] * RES : p[0];
      LO[i] = ENC ? LON0 + p[1] * RES : p[1];
      var s = Math.sqrt(Math.min(p[2] / P95, 1.6)), m = Math.min(s, 1);
      RAD[i] = 1.6 + 3.2 * s;
      CV[i] = p[3] === 1 ? 1 : (p[3] === 2 ? 2 : 0);
      OP[i] = CV[i] === 1 ? OB[0] + (OB[1] - OB[0]) * m : OR[0] + (OR[1] - OR[0]) * m;
      var k = Math.floor(LA[i] / CELL) + "_" + Math.floor(LO[i] / CELL);
      (idx[k] || (idx[k] = [])).push(i);
    }
    var cidx = {}, maxR = 0;
    for (var j = 0; j < circles.length; j++) {
      var c = circles[j];
      maxR = Math.max(maxR, c[2]);
      var kc = Math.floor(c[0] / CELL) + "_" + Math.floor(c[1] / CELL);
      (cidx[kc] || (cidx[kc] = [])).push(j);
    }
    var buckets = function (index, s, w, nn, e) {
      var out = [];
      for (var a = Math.floor(s / CELL); a <= Math.floor(nn / CELL); a++) {
        for (var b = Math.floor(w / CELL); b <= Math.floor(e / CELL); b++) {
          var arr = index[a + "_" + b];
          if (arr) { out.push(arr); }
        }
      }
      return out;
    };
    var Layer = L.GridLayer.extend({
      createTile: function (coords) {
        var tile = L.DomUtil.create("canvas", "leaflet-tile"), size = this.getTileSize();
        tile.width = size.x; tile.height = size.y;
        var ctx = tile.getContext("2d"), z = coords.z, nwPx = coords.scaleBy(size);
        var nw = map.unproject(nwPx, z), se = map.unproject(nwPx.add(size), z);
        var pad = 8 * (se.lng - nw.lng) / size.x;
        // 1) lingkaran radius layanan
        if (circles.length) {
          var lat = (nw.lat + se.lat) / 2;
          var mpp = 40075016.686 * Math.cos(lat * Math.PI / 180) / Math.pow(2, z + 8);
          var rd = maxR / (111320 * Math.cos(lat * Math.PI / 180)) + pad;
          var cb = buckets(cidx, se.lat - rd, nw.lng - rd, nw.lat + rd, se.lng + rd);
          ctx.lineWidth = CW;
          for (var q = 0; q < cb.length; q++) {
            for (var t = 0; t < cb[q].length; t++) {
              var C = circles[cb[q][t]], P = map.project([C[0], C[1]], z).subtract(nwPx), r = C[2] / mpp;
              if (P.x + r < 0 || P.y + r < 0 || P.x - r > size.x || P.y - r > size.y) { continue; }
              ctx.beginPath(); ctx.arc(P.x, P.y, r, 0, 2 * Math.PI);
              ctx.globalAlpha = CF; ctx.fillStyle = COLS[C[3]]; ctx.fill();
              ctx.globalAlpha = CO; ctx.strokeStyle = COLS[C[3]]; ctx.stroke();
            }
          }
        }
        // 2) titik grid penduduk
        var pb = buckets(idx, se.lat - pad, nw.lng - pad, nw.lat + pad, se.lng + pad);
        for (var u = 0; u < pb.length; u++) {
          for (var v = 0; v < pb[u].length; v++) {
            var ii = pb[u][v], Q = map.project([LA[ii], LO[ii]], z).subtract(nwPx);
            if (Q.x < -8 || Q.y < -8 || Q.x > size.x + 8 || Q.y > size.y + 8) { continue; }
            if (CV[ii] === 2) {            // noise terisolasi: cincin ungu putus-putus (layanan keliling)
              var rr = RAD[ii] + 1.6;
              ctx.globalAlpha = 0.22; ctx.fillStyle = PURPLE;
              ctx.beginPath(); ctx.arc(Q.x, Q.y, rr, 0, 2 * Math.PI); ctx.fill();
              ctx.globalAlpha = 0.95; ctx.strokeStyle = PURPLE; ctx.lineWidth = 1.4;
              if (ctx.setLineDash) { ctx.setLineDash([2.5, 2]); }
              ctx.stroke();
              if (ctx.setLineDash) { ctx.setLineDash([]); }
              continue;
            }
            ctx.globalAlpha = OP[ii]; ctx.fillStyle = CV[ii] === 1 ? BLUE : RED;
            ctx.beginPath(); ctx.arc(Q.x, Q.y, RAD[ii], 0, 2 * Math.PI); ctx.fill();
          }
        }
        return tile;
      }
    });
    new Layer({pane: "jbCov", tileSize: 256, updateWhenZooming: false, keepBuffer: 4}).addTo(map);
  } catch (err) { if (window.console) { console.warn("CoverageOverlay:", err); } }
})();
{% endmacro %}
""")

    def __init__(self, circles, colors, points, p95, origin):
        super().__init__()
        self._name = "CoverageOverlay"
        self.enc = "true" if origin else "false"        # False → titik berisi lat/lon apa adanya
        self.lat0, self.lon0, self.res = (repr(float(v)) for v in (origin or (0.0, 0.0, 0.0)))
        self.circles_js = circles if isinstance(circles, str) else _js(circles)   # boleh string JSON ter-cache
        self.colors_js = _js(colors)
        # Banyak lingkaran (mis. "Semua fasilitas") → lebih tipis agar warna titik tetap terbaca
        n_circles = self.circles_js.count("],[") + 1 if len(self.circles_js) > 2 else 0
        dense = n_circles > 300
        self.c_weight, self.c_opacity, self.c_fill = (0.6, 0.18, 0.018) if dense else (0.9, 0.38, 0.045)
        self.points_js = points if isinstance(points, str) else _js(points)
        self.p95 = float(max(p95, 1.0))
        self.blue_js = _js(COVER_BLUE)
        self.red_js = _js(BLIND_RED)
        self.purple_js = _js(NOISE_PURPLE)
        self.op_blue_js = _js(list(GRID_OPACITY_BLUE))
        self.op_red_js = _js(list(GRID_OPACITY_RED))


# =====================================================================
# Halaman & CSS
# =====================================================================
st.set_page_config(page_title="Peta Akses Fasilitas Publik · DKI Jakarta",
                   page_icon="🗺️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
  /* ---------- Kerangka: paksa tema terang & kontras tinggi (aman di mode gelap) ---------- */
  :root {--fg:#0F172A; --fg2:#475569; --line:#E2E8F0; --bg:#F8FAFC;}
  /* Sembunyikan menu/deploy SAJA. Jangan sembunyikan seluruh stToolbar/stHeader: di Streamlit baru
     tombol "buka sidebar" (») berada di dalam header/toolbar → sidebar tak bisa dibuka lagi. */
  [data-testid="stDecoration"], #MainMenu, footer, [data-testid="stMainMenu"],
  [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], .stDeployButton {display:none !important;}
  /* Tanpa efek pudar & indikator "Running" saat rerun → tidak ada "kesan memuat" */
  [data-testid="stStatusWidget"] {display:none !important;}
  .st-key-jbstate, .jb-map-state {display:none !important;}
  .stApp [data-stale="true"], .stApp .stale-element, .stApp [data-stale="true"] * {
      opacity:1 !important; filter:none !important; transition:none !important;}
  .stApp .element-container, .stApp [data-testid="stElementContainer"] {transition:none !important;}
  /* Header transparan & tembus klik (peta di bawahnya tetap bisa diklik), kecuali tombol sidebar */
  header[data-testid="stHeader"] {background: transparent !important; pointer-events: none;}
  header[data-testid="stHeader"] [data-testid="stToolbar"] {background: transparent !important;}
  [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"],
  [data-testid="stSidebarCollapsedControl"] button {
      display:flex !important; visibility:visible !important; opacity:1 !important; pointer-events:auto !important;}
  [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {
      position: fixed !important; top: .65rem; left: .65rem; z-index: 1000005 !important;
      background:#FFFFFF !important; border:1px solid var(--line); border-radius:10px;
      box-shadow: 0 2px 8px rgba(15,23,42,.15);}
  [data-testid="stExpandSidebarButton"] svg, [data-testid="stSidebarCollapsedControl"] svg {
      color:var(--fg) !important; fill:var(--fg) !important;}
  [data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"] button {
      visibility:visible !important; opacity:1 !important; pointer-events:auto !important;}
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {background:var(--bg) !important; color:var(--fg) !important;}
  .block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px;}
  html, body, .stApp {font-family: "Inter", "Segoe UI", system-ui, sans-serif;}
  .stApp p, .stApp li, .stApp span, .stApp label, .stApp div,
  .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
  [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] p {color:var(--fg);}
  .stApp code {color:#0F172A !important; background:#F1F5F9 !important;}

  section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {background:#FFFFFF !important;}
  section[data-testid="stSidebar"] {border-right:1px solid var(--line);}
  section[data-testid="stSidebar"] * {color:var(--fg);}
  section[data-testid="stSidebar"] .block-container {padding-top: 1rem;}
  [data-testid="stSidebarCollapsedControl"] svg, [data-testid="stSidebarCollapseButton"] svg {color:var(--fg) !important; fill:var(--fg) !important;}

  /* Input & select: latar putih, teks gelap */
  .stApp input, .stApp textarea {background:#FFFFFF !important; color:var(--fg) !important;
      -webkit-text-fill-color:var(--fg) !important; caret-color:var(--fg);}
  .stApp input::placeholder {color:#94A3B8 !important; -webkit-text-fill-color:#94A3B8 !important;}
  [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div {
      background:#FFFFFF !important; border-color:#CBD5E1 !important; color:var(--fg) !important;}
  [data-baseweb="select"] * {color:var(--fg) !important;}
  [data-baseweb="select"] svg {fill:var(--fg2) !important;}
  [data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] {background:#FFFFFF !important; color:var(--fg) !important;}
  [data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] {background:#F1F5F9 !important;}
  [data-testid="stRadio"] label p {color:var(--fg) !important; font-weight:550;}

  /* Kontainer ber-border (kartu area di sidebar, bar kontrol) */
  [data-testid="stVerticalBlockBorderWrapper"] {background:#FFFFFF; border-color:var(--line) !important; border-radius:12px;}
  .stApp button[kind="secondary"] {background:#FFFFFF !important; color:var(--fg) !important; border:1px solid #CBD5E1 !important;}
  .stApp button[kind="secondary"]:hover {border-color:#1E293B !important;}
  .stApp button[kind="primary"] {background:#1E293B !important; color:#FFFFFF !important; border:1px solid #1E293B !important;}
  .stApp button[kind="primary"] p {color:#FFFFFF !important;}
  div[data-testid="stSidebar"] button {border-radius:10px; padding:2px 8px; min-height:30px; font-size:.8rem;}

  /* ---------- Kartu ---------- */
  .card {background:#FFFFFF; border:1px solid var(--line); border-radius:14px; padding:14px 16px; color:var(--fg);
         box-shadow:0 1px 2px rgba(15,23,42,.04), 0 4px 14px rgba(15,23,42,.05); margin-bottom:12px;}
  .card, .card * {color:var(--fg);}
  .card h3 {margin:0 0 2px 0; font-size:1.25rem; font-weight:700; letter-spacing:-.01em; color:var(--fg) !important;}
  .card h4 {margin:0 0 10px 0; font-size:.95rem; font-weight:650; color:var(--fg) !important;}
  .stApp .muted, .card .muted, section[data-testid="stSidebar"] .muted {color:var(--fg2) !important; font-size:.85rem;}
  .stApp .badge {display:inline-block; padding:2px 10px; border-radius:999px; font-weight:650; line-height:1.5;}

  /* Bar kontrol kanan atas (st.container key="ctrlbar") */
  .st-key-ctrlbar {background:#FFFFFF; border:1px solid var(--line); border-radius:14px; padding:8px 14px 2px 14px;
         box-shadow:0 1px 2px rgba(15,23,42,.04), 0 4px 14px rgba(15,23,42,.05); margin-bottom:12px;}
  .st-key-ctrlbar [data-testid="stWidgetLabel"] p {font-size:.72rem !important; color:var(--fg2) !important;
         text-transform:uppercase; letter-spacing:.05em; font-weight:600;}
  .st-key-ctrlbar [data-testid="stRadio"] > div[role="radiogroup"] {gap:.15rem 1rem; flex-wrap:nowrap;}
  .st-key-ctrlbar [data-testid="stRadio"] label, .st-key-ctrlbar [data-testid="stRadio"] label p,
  .st-key-ctrlbar [data-testid="stRadio"] label div {white-space:nowrap !important; word-break:keep-all; overflow:visible;}
  .st-key-ctrlbar [data-testid="stRadio"] label {margin-right:0; flex:0 0 auto;}
  .st-key-ctrlbar button, .st-key-ctrlbar button p, .st-key-ctrlbar button div {
      white-space:nowrap !important; overflow:visible !important; text-overflow:clip !important;}
  .st-key-ctrlbar button {padding-left:10px; padding-right:10px;}
  .st-key-ctrlbar [data-baseweb="select"] div {white-space:nowrap;}

  /* Kapsul akurasi Evaluasi SNI (kanan atas) — hijau zamrud lembut di tema terang */
  .sni-wrap {display:flex; justify-content:flex-end; align-items:flex-end; height:100%; padding-bottom:16px;}
  .sni-pill {display:inline-flex; align-items:center; gap:7px; height:38px; padding:6px 14px; box-sizing:border-box;
      border-radius:999px; background:#ECFDF5; border:1.5px solid #10B981; color:#065F46 !important;
      font-weight:700; font-size:.86rem; white-space:nowrap; cursor:help; line-height:1;
      box-shadow:0 1px 2px rgba(6,95,70,.08); transition:background .15s ease, box-shadow .15s ease;}
  .sni-pill:hover {background:#D1FAE5; box-shadow:0 2px 8px rgba(16,185,129,.22);}
  .sni-pill svg {flex:0 0 auto;}
  .sni-pill.na {background:#F1F5F9; border-color:#CBD5E1; color:#64748B !important;}

  .area-card {padding:2px 2px 0 2px;}
  .area-card .nm {font-weight:650; font-size:.93rem; color:var(--fg) !important;}
  .area-card .meta {display:flex; justify-content:space-between; align-items:center; margin-top:4px;}
  .area-card .dist {color:var(--fg2) !important; font-size:.8rem;}
  .area-sel {border-left:4px solid #1E293B; padding-left:8px;}

  .legend-row {display:flex; align-items:center; justify-content:space-between; padding:4px 0; font-size:.88rem;}
  .dot {display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:8px;
        border:2px solid #FFFFFF; box-shadow:0 0 0 1px rgba(15,23,42,.25); vertical-align:middle;}

  .metric-grid {display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap:12px;}
  .metric {background:#F8FAFC; border:1px solid var(--line); border-radius:12px; padding:10px 12px;}
  .metric .k {color:var(--fg2) !important; font-size:.76rem; text-transform:uppercase; letter-spacing:.04em; font-weight:600;}
  .metric .v {font-size:1.3rem; font-weight:750; margin-top:2px; color:var(--fg) !important;}
  .metric .u {color:var(--fg2) !important; font-size:.78rem;}
  .eval-row {display:flex; justify-content:space-between; font-size:.88rem; padding:3px 0; border-bottom:1px dashed var(--line);}
  .eval-row b {color:var(--fg) !important;}
  .eval-row:last-child {border-bottom:none;}

  .fac-item {display:flex; align-items:center; padding:7px 0; border-bottom:1px solid #F1F5F9; font-size:.9rem;}
  .stApp .prio {display:inline-block; margin-left:8px; padding:1px 8px; border-radius:999px; background:#B91C1C;
         color:#FFFFFF !important; font-size:.72rem; font-weight:800; line-height:1.6; vertical-align:middle;}
  .metric .v .pct {font-size:.85rem; font-weight:600; color:var(--fg2) !important;}
  .legend-row img {vertical-align:middle;}
  /* Daftar kelurahan: satu st.radio bergaya kartu */
  .st-key-area_list [role="radiogroup"] {gap:6px !important; width:100%;}
  .st-key-area_list [role="radiogroup"] > label {width:100%; margin:0 !important; padding:7px 10px;
      border:1px solid var(--line); border-radius:10px; background:#FFFFFF; cursor:pointer;}
  .st-key-area_list [role="radiogroup"] > label:hover {border-color:#94A3B8; background:#F8FAFC;}
  .st-key-area_list [role="radiogroup"] > label:has(input:checked) {border-color:#1E293B; background:#EEF2FF;
      box-shadow: inset 4px 0 0 #1D4ED8;}
  .st-key-area_list [role="radiogroup"] > label p {font-size:.86rem; margin:0;}
  .fac-item:last-child {border-bottom:none;}
  iframe {border-radius:14px;}
  /* Status mode (router adaptif) */
  .mode-row {display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-top:8px; font-size:.82rem;}
  .mode-row .kv {color:var(--fg2) !important;}
  .mode-row .kv b {color:var(--fg) !important;}
  .eval-sec {margin:10px 0 4px 0; font-size:.74rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em;
             color:var(--fg2) !important; display:flex; align-items:center; gap:6px;}
  .eval-sec.active {color:var(--fg) !important;}
  .note-box {background:#F5F3FF; border:1px dashed #A78BFA; border-radius:10px; padding:8px 10px; margin-top:8px;
             font-size:.82rem;}
  .note-box, .note-box * {color:#4C1D95 !important;}
  .ring {display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:8px; vertical-align:middle;
         border:2px dashed #7C3AED; background:rgba(124,58,237,.18);}
  .sq-dash {display:inline-block; width:14px; height:11px; margin-right:8px; vertical-align:middle;
            border:2px dashed #7C3AED; background:rgba(124,58,237,.06); border-radius:2px;}
</style>
""", unsafe_allow_html=True)

# =====================================================================
# Data
# =====================================================================
DATASETS_FOUND = find_datasets()
if not DATASETS_FOUND:
    st.error("File data tidak ditemukan. Letakkan "
             + ", ".join(f"`{f}`" for f in DATA_FILES)
             + " di folder `Output/` di samping `app.py` (atau di folder yang sama dengan `app.py`). "
               "Jalankan `python build_pipeline.py` terlebih dahulu.")
    st.stop()
DATASET_OPTIONS = list(DATASETS_FOUND)
if st.session_state.get("dataset_choice") not in DATASET_OPTIONS:
    st.session_state.dataset_choice = DATASET_OPTIONS[0]
DATA_DIR = DATASETS_FOUND[st.session_state.dataset_choice]
DATA_KEY = str(DATA_DIR)
DEBUG = str(st.query_params.get("debug", "")) == "1"
_T = [("mulai", time.perf_counter())]


def tick(label):
    _T.append((label, time.perf_counter()))


areas, geoms, bboxes, fac, metrics, bounds = load_data(DATA_KEY)
areas_by_id = areas.set_index("area_id")

COV_META = metrics.get("coverage") or {}
GRID_FILE = COV_META.get("file")
GRID = load_grid(DATA_KEY, GRID_FILE)
PROJ = COV_META.get("projection")
HAS_GRID = GRID is not None and PROJ is not None
RULE = COV_META.get("rule", "all")
BASE_RADII = {c: float((COV_META.get("radii_km") or DEFAULT_RADII_KM).get(c, DEFAULT_RADII_KM[c]))
              for c in FAC_TYPES}
SP_FACTOR = float(COV_META.get("sparse_radius_factor") or DEFAULT_SPARSE_FACTOR)
IF_TOP = (metrics.get("isolation_forest") or {}).get("top", [])
REGIME_META = metrics.get("regime") or {}
SPARSE_META = metrics.get("sparse_engine") or {}
IS_SIM = bool((metrics.get("simulation") or {}).get("enabled"))


def scope_regime(kota):
    key = kota or "DKI Jakarta"
    sc = (REGIME_META.get("scopes") or {}).get(key)
    if sc:
        return sc
    sub = areas if not kota else areas[areas["kota"] == kota]
    if BP is not None and len(sub) and all(c in sub.columns for c in ("effective_area_km2", "road_len_km",
                                                                         "area_km2", "reachable_share", "sdi")):
        try:
            return BP.scope_indicators(sub.assign(population=pd.to_numeric(sub["population"], errors="coerce")
                                                  .fillna(1.0)))
        except Exception:
            pass
    n_sp = int((sub["regime"] == REGIME_SP).sum())
    return {"regime": REGIME_SP if n_sp > len(sub) / 2 else REGIME_HD, "reason": "mayoritas kelurahan",
            "effective_pop_density": float(pd.to_numeric(sub["effective_pop_density"], errors="coerce").mean()),
            "sdi": float(pd.to_numeric(sub["sdi"], errors="coerce").mean()), "road_density": None,
            "n_kelurahan": int(len(sub)), "n_high_density": int(len(sub) - n_sp), "n_sparse": n_sp}


# =====================================================================
# State
# =====================================================================
def default_area_id():
    # Wilayah dengan skor E2SFCA tertinggi (cadangan: access_score)
    col = "e2sfca_score" if areas["e2sfca_score"].notna().any() else "access_score"
    return str(areas.sort_values(col, ascending=False)["area_id"].iloc[0])


# None = tidak ada kelurahan terpilih (mis. setelah "Reset tampilan")
if "selected_area_id" not in st.session_state or (
        st.session_state.selected_area_id is not None
        and st.session_state.selected_area_id not in areas_by_id.index):
    st.session_state.selected_area_id = default_area_id()
st.session_state.setdefault("fac_choice", FAC_ALL)
st.session_state.setdefault("view_mode", VIEW_MODES[0])
for _c in FAC_TYPES:
    st.session_state.setdefault(f"rad_{_c}", BASE_RADII[_c])
# view_nonce : naik saat ada aksi tampilan baru (pilih wilayah lain → "pan", reset → "reset")
# view_action: aksi yang dijalankan SEKALI oleh LiveMap di browser
# view_token : unik per sesi Streamlit, agar aksi dari sesi lama tidak tertukar
st.session_state.setdefault("view_nonce", 0)
st.session_state.setdefault("view_action", "init")
st.session_state.setdefault("view_token", uuid.uuid4().hex[:10])
st.session_state.setdefault("last_processed_click", None)
KOTA_OPTIONS = [KOTA_ALL] + [k for k in KOTA_LIST if (areas["kota"] == k).any()]
if st.session_state.get("kota_choice") not in KOTA_OPTIONS:
    st.session_state.kota_choice = KOTA_ALL
KB = kota_bounds(DATA_KEY)


def focus_area(aid: str):
    if aid == st.session_state.selected_area_id:
        return
    st.session_state.selected_area_id = aid
    st.session_state.view_action = "pan"
    st.session_state.view_nonce += 1


def select_area(aid: str):
    focus_area(aid)


def reset_view():
    st.session_state.selected_area_id = None
    st.session_state.view_action = "reset"
    st.session_state.view_nonce += 1


def on_kota():
    k = st.session_state.kota_choice
    sel = st.session_state.selected_area_id
    if k != KOTA_ALL and sel is not None and areas_by_id.at[sel, "kota"] != k:
        st.session_state.selected_area_id = None
    st.session_state.view_action = "kota"
    st.session_state.view_nonce += 1


def reset_radii():
    for c in FAC_TYPES:
        st.session_state[f"rad_{c}"] = BASE_RADII[c]


def on_pick_area():
    aid = st.session_state.get("area_pick")
    if aid:
        focus_area(aid)


_BADGE_MD = {"Baik": "green", "Menengah": "orange", "Tinjau": "red"}


@st.cache_data(show_spinner=False)
def area_labels(data_dir: str, label_col: str) -> dict:
    a, *_ = load_data(data_dir)
    out = {}
    for r in a.itertuples(index=False):
        lab = getattr(r, label_col)
        prio = getattr(r, "if_priority", None)
        pr = f" :red-background[**#{int(prio)}**]" if prio is not None and pd.notna(prio) else ""
        kt = KOTA_SHORT.get(r.kota, "")
        sp = "  ·  :violet-background[Sparse]" if getattr(r, "regime", REGIME_HD) == REGIME_SP else ""
        out[str(r.area_id)] = (f"**{r.kelurahan}**{pr}  ·  {fmt_id(r.nearest_network_dist_km)} km  ·  "
                               f":{_BADGE_MD.get(lab, 'gray')}-background[{lab}]{sp}"
                               + (f"  ·  :gray[{kt}]" if kt else ""))
    return out


def consume_map_click(value) -> bool:
    click = value.get("last_clicked") if isinstance(value, dict) else None
    if not (isinstance(click, dict) and click.get("lat") is not None and click.get("lng") is not None):
        return False
    sig = (round(float(click["lat"]), 7), round(float(click["lng"]), 7))
    if sig == st.session_state.last_processed_click:
        return False
    st.session_state.last_processed_click = sig
    hit = area_at(sig[1], sig[0], geoms, bboxes)
    if hit and hit != st.session_state.selected_area_id:
        focus_area(hit)
        return True
    return False


# Klik terbaru sudah tersedia di session_state (komponen ber-key) SEBELUM peta dirender:
# proses di sini agar sidebar, peta & detail langsung memakai pilihan baru → cukup 1 rerun.
try:
    consume_map_click(st.session_state.get("main_map"))
except Exception:
    pass

# =====================================================================
# Bar kontrol atas (dibaca lebih dulu agar sidebar & peta sinkron)
# =====================================================================
KOTA = st.session_state.kota_choice
IN_KOTA = None if KOTA == KOTA_ALL else KOTA        # None = seluruh DKI Jakarta
SCOPE_AREAS = areas if IN_KOTA is None else areas[areas["kota"] == IN_KOTA]
SCOPE_IDS = tuple(sorted(SCOPE_AREAS["area_id"]))


@st.cache_data(show_spinner=False, max_entries=32)
def scope_summary(data_dir: str, grid_file, radii_items: tuple, rule: str, kota, factor: float):
    a, _g, _bb, f, *_ = load_data(data_dir)
    if kota:
        a, f = a[a["kota"] == kota], f[f["kota"] == kota]
    out = {"n_kel": int(len(a)), "n_fac": int(f["category"].isin(list(FAC_TYPES)).sum()),
           "pop": float(pd.to_numeric(a["population"], errors="coerce").sum()) if "population" in a else 0.0,
           "cov": None}
    g = load_grid(data_dir, grid_file)
    if g is not None and all(c in g.columns for c in DIST_COLS.values()):
        m = g["kelurahan_id"].isin(set(a["area_id"])).to_numpy()
        radii = cell_radii(g["regime"].to_numpy()[m], dict(radii_items), factor)
        D = {c: g[DIST_COLS[c]].to_numpy("float64")[m] for c in FAC_TYPES}
        w = g["pop_val"].to_numpy("float64")[m]
        cov = coverage_flags(D, radii, list(FAC_TYPES), rule)
        if w.sum() > 0:
            out["pop"], out["cov"] = float(w.sum()), float(w[cov].sum() / w.sum())
    return out


_sum_radii = (tuple(sorted((c, float(st.session_state[f"rad_{c}"])) for c in FAC_TYPES))
              if st.session_state.view_mode == VIEW_MODES[1] else tuple(sorted(BASE_RADII.items())))
SUM = scope_summary(DATA_KEY, GRID_FILE, _sum_radii, RULE, IN_KOTA, SP_FACTOR)
_cov_txt = (f' · cakupan <b>{fmt_id(SUM["cov"] * 100, 1)}%</b>' if SUM["cov"] is not None else "")
SCOPE_RG = scope_regime(IN_KOTA)
SCOPE_REGIME = SCOPE_RG.get("regime", REGIME_HD)
_rd = SCOPE_RG.get("road_density")
_mode_html = (
    f'<div class="mode-row">{regime_badge(SCOPE_REGIME)}'
    f'<span class="kv">ρ<sub>eff</sub> <b>{fmt_id(SCOPE_RG.get("effective_pop_density"), 0)}</b> jiwa/km²</span>'
    f'<span class="kv">· SDI <b>{fmt_id(SCOPE_RG.get("sdi"), 3)}</b></span>'
    + (f'<span class="kv">· jalan <b>{fmt_id(_rd, 1)}</b> km/km²</span>' if _rd is not None else "")
    + f'<span class="kv">· kelurahan HD <b>{SCOPE_RG.get("n_high_density", 0)}</b> / Sparse '
      f'<b>{SCOPE_RG.get("n_sparse", 0)}</b></span>'
    + (' <span class="badge" style="background:#FEF3C7;color:#92400E;font-size:.72rem">DATA SIMULASI</span>'
       if IS_SIM else "")
    + '</div>')
SNI_META = metrics.get("sni_validation") or {}
_SNI_ICON = ('<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2.2" '
             'stroke-linecap="round" aria-hidden="true"><line x1="4" y1="21" x2="20" y2="21"/>'
             '<line x1="7" y1="17" x2="7" y2="13"/><line x1="12" y1="17" x2="12" y2="8"/>'
             '<line x1="17" y1="17" x2="17" y2="4"/></svg>')


def sni_scope():
    if not SNI_META:
        return None, ""
    if IN_KOTA:
        return (SNI_META.get("by_kota") or {}).get(IN_KOTA), IN_KOTA
    main = SNI_META.get("high_density") if SNI_META.get("main_scope") == "HIGH_DENSITY" else SNI_META.get("all_dki")
    return main, ("DKI Jakarta · kelurahan High-Density" if SNI_META.get("main_scope") == "HIGH_DENSITY"
                  else "DKI Jakarta")


def sni_pill_html() -> str:
    r, scope = sni_scope()
    acc = (r or {}).get("accuracy")
    if acc is None:
        tip = ("Evaluasi SNI belum tersedia untuk cakupan ini" if SNI_META else
               "metrics.json lama tanpa sni_validation — jalankan ulang python build_pipeline.py")
        return (f'<div class="sni-wrap"><span class="sni-pill na" title="{esc(tip)}">'
                f'{_SNI_ICON.format(c="#94A3B8")}Evaluasi SNI (–)</span></div>')
    pct = lambda v: "–" if v is None else f"{fmt_id(v * 100, 1)}%"
    tip = (f"Akurasi keselarasan K-Means vs Standar SNI 03-1733-2004 ({scope})\n"
           f"Baik/Menengah → Memenuhi SNI, Tinjau → Belum Memenuhi · n = {r.get('n')}\n"
           f"Akurasi inti (Baik vs Tinjau): {pct(r.get('core_accuracy'))}\n"
           f"Balanced accuracy: {pct(r.get('balanced_accuracy'))} · Cohen κ: {fmt_id(r.get('cohen_kappa'), 2)}\n"
           f"Baseline kelas mayoritas: {pct(r.get('majority_baseline_accuracy'))} "
           f"(Memenuhi SNI {pct(r.get('prevalence_memenuhi'))})")
    return (f'<div class="sni-wrap"><span class="sni-pill" title="{esc(tip)}">'
            f'{_SNI_ICON.format(c="#059669")}Evaluasi SNI ({fmt_id(acc * 100, 1)}%)</span></div>')


def sni_rows():
    r, scope = sni_scope()
    if not r or r.get("accuracy") is None:
        return []
    pct = lambda v: "–" if v is None else f"{fmt_id(v * 100, 1)}%"
    return [("Kesesuaian SNI 03-1733-2004", pct(r.get("accuracy"))),
            ("Akurasi Inti (Baik vs Tinjau)", pct(r.get("core_accuracy"))),
            ("Balanced accuracy · Cohen κ", f"{pct(r.get('balanced_accuracy'))} · {fmt_id(r.get('cohen_kappa'), 2)}"),
            ("Baseline kelas mayoritas", pct(r.get("majority_baseline_accuracy")))]


top_l, top_r = st.columns([1.0, 1.5], vertical_alignment="center")
with top_l:
    st.markdown(f'<div class="card"><h3>Peta Akses Fasilitas Publik — DKI Jakarta</h3>'
                f'<div class="muted">Analisis {len(areas)} Kelurahan · 5 kota administrasi daratan</div>'
                f'<div class="muted" style="margin-top:4px;color:var(--text,#0F172A)">'
                f'<b>{esc(KOTA if IN_KOTA else "DKI Jakarta")}</b> · {SUM["n_kel"]} kelurahan · '
                f'<b>{fmt_id(SUM["pop"], 0)}</b> jiwa{_cov_txt} · {fmt_id(SUM["n_fac"], 0)} fasilitas</div>'
                f'{_mode_html}</div>',
                unsafe_allow_html=True)
with top_r:
    with st.container(key="ctrlbar"):
        # Satu baris rapat: mode tampilan · jenis fasilitas · reset (tanpa kolom kosong)
        c_mode, c_fac, c_reset, c_sni = st.columns([2.1, 1.15, 0.85, 1.15], vertical_alignment="bottom")
        with c_mode:
            st.radio("Mode tampilan", VIEW_MODES, key="view_mode", horizontal=True)
        with c_fac:
            fac_options = [FAC_ALL] + [v[0] for v in FAC_TYPES.values()]
            st.selectbox("Jenis fasilitas", fac_options, key="fac_choice")
        with c_reset:
            st.button("↺ Reset tampilan", key="btn_reset_view", on_click=reset_view,
                      help="Batalkan pilihan & tampilkan seluruh kota terpilih / DKI Jakarta", use_container_width=True)
        with c_sni:
            st.markdown(sni_pill_html(), unsafe_allow_html=True)

label_col = LABEL_COL
fac_choice = st.session_state.fac_choice
fac_cat = None if fac_choice == FAC_ALL else next(k for k, v in FAC_TYPES.items() if v[0] == fac_choice)
sel_id = st.session_state.selected_area_id
MODE2 = st.session_state.view_mode == VIEW_MODES[1]
if MODE2 and not HAS_GRID:
    st.info("Mode **Cakupan Radius & Populasi** membutuhkan `pop_grid_dki_jakarta.parquet` dan "
            "bagian `coverage` di `metrics.json`. Jalankan ulang `python build_pipeline.py`.")
    MODE2 = False

# =====================================================================
# Sidebar
# =====================================================================
COV = None


def on_dataset():
    st.session_state.view_action = "kota"
    st.session_state.view_nonce += 1


def eval_card_html() -> str:
    sub = SCOPE_AREAS
    hd = sub[sub["regime"] == REGIME_HD]
    sp = sub[sub["regime"] == REGIME_SP]
    pop = lambda d: pd.to_numeric(d["population"], errors="coerce").fillna(1.0).clip(lower=1.0)

    def sec_hd():
        m = metrics.get("models", {}).get("kmeans", {})
        stab = m.get("stability", {})
        rows = [("Silhouette ↑", fmt_id(m.get("silhouette"), 3)),
                ("Davies-Bouldin ↓", fmt_id(m.get("davies_bouldin"), 3)),
                ("Calinski-Harabasz ↑", fmt_id(m.get("calinski_harabasz"), 1)),
                ("Stabilitas ARI (subsampel 90%)", fmt_id(stab.get("subsample_ari_mean"), 3))]
        if len(hd):
            e2 = np.average(pd.to_numeric(hd["e2sfca_score"], errors="coerce").fillna(0), weights=pop(hd))
            rows.append(("Indeks E2SFCA rata-rata (berbobot penduduk)", fmt_id(e2, 3)))
        rows += sni_rows()
        lc = m.get("label_counts") or {}
        if lc:
            rows.append(("Kelas (seluruh DKI)", " · ".join(f"{l} {lc.get(l, 0)}" for l in LABEL_ORDER)))
        note = ""
        hdn = (metrics.get("high_density_engine") or {}).get("note")
        if hdn:
            note = f'<div class="muted" style="margin-top:6px">{esc(hdn)}</div>'
        feats = (metrics.get("high_density_engine") or {}).get("features") or list(FEATURE_NAMES)
        return ("".join(f'<div class="eval-row"><span>{k}</span><b>{v}</b></div>' for k, v in rows) + note
                + '<div class="muted" style="margin-top:6px">Fitur (log1p + StandardScaler): '
                + esc(" · ".join(FEATURE_NAMES.get(f, f) for f in feats))
                + '. Kelas diurutkan menurut skor akses rata-rata klaster: Baik → Menengah → Tinjau. '
                  'Skor E2SFCA 1,0 = rata-rata DKI.</div>')

    def sec_sp():
        hdb = SPARSE_META.get("hdbscan") or {}
        lisa = SPARSE_META.get("lisa") or {}
        hk = (hdb.get("by_kota") or {}).get(IN_KOTA, {}) if IN_KOTA else hdb
        n_set = hk.get("n_settlements")
        nshare = hk.get("noise_share")
        ll = int(((sp["lisa_quadrant"] == "LL") & (pd.to_numeric(sp["lisa_p"], errors="coerce") < 0.05)).sum()) \
            if len(sp) else 0
        gi = lisa.get("global_I")
        rows = [("Kelurahan Sparse / Dispersed", f"{len(sp)}"),
                ("HDBSCAN · pemukiman efektif (klaster)", fmt_id(n_set, 0) if n_set is not None else "–"),
                ("Penduduk tersebar / noise (−1)", f"{fmt_id(nshare * 100, 1)}%" if nshare is not None else "–"),
                ("Global Moran's I (p)", f"{fmt_id(gi, 3)} ({fmt_id(lisa.get('global_p'), 3)})"
                 if gi is not None else "–"),
                ("LISA · cold spot LL signifikan", f"{ll}"),
                ("Unit LISA (KNN k=" + str(lisa.get("weights", "k=6").split("k=")[-1].split(" ")[0]) + ")",
                 fmt_id(lisa.get("n_units"), 0) if lisa.get("n_units") is not None else "–")]
        note = f'<div class="muted" style="margin-top:6px">{esc(lisa["note"])}</div>' if lisa.get("note") else ""
        return ('<div style="border-top:1px solid var(--line);margin:10px 0 2px 0"></div>'
                f'<div class="eval-sec active">{regime_badge(REGIME_SP, True, True)} Kelurahan Sparse · '
                f'HDBSCAN + LISA</div>'
                + "".join(f'<div class="eval-row"><span>{k}</span><b>{v}</b></div>' for k, v in rows) + note
                + '<div class="muted" style="margin-top:6px">Fitur: E2SFCA radius sparse (3/6/15 km) + waktu '
                  'tempuh jaringan jalan · 999 permutasi · HH→Baik, HL/LH→Menengah, LL→Tinjau</div>')

    return ('<div class="card"><h4>Evaluasi Model · K-Means (E2SFCA)</h4>'
            f'<div class="muted" style="margin:-2px 0 6px 0">{esc(IN_KOTA or "DKI Jakarta")} · '
            f'{len(hd)} kelurahan High-Density · KMeans(k=3, n_init=10, random_state=42)</div>'
            + sec_hd() + (sec_sp() if len(sp) else "") + "</div>")


with st.sidebar:
    if len(DATASET_OPTIONS) > 1:
        st.selectbox("Dataset", DATASET_OPTIONS, key="dataset_choice", on_change=on_dataset,
                     help="Data asli = Output/. Simulasi sparse = Output/simulasi_sparse/ dari "
                          "`python build_pipeline.py --simulate-sparse` (uji dua mesin sekaligus).")
    st.selectbox("Filter Kota", KOTA_OPTIONS, key="kota_choice", on_change=on_kota,
                 help="Batasi daftar kelurahan & ringkasan pada satu kota administrasi; "
                      "peta terbang ke kota tersebut.")
    # --- Panel khusus mode 2: radius layanan
    if MODE2:
        st.markdown("### Pengaturan cakupan")
        radii = {c: float(st.session_state[f"rad_{c}"]) for c in FAC_TYPES}
        radii_items = tuple(sorted(radii.items()))
        with st.expander("Radius layanan (km)", expanded=True):
            for c in FAC_TYPES:
                st.slider(FAC_TYPES[c][1], 0.1, 5.0, step=0.1, key=f"rad_{c}")
            st.button("Kembalikan ke aturan pipeline", on_click=reset_radii, use_container_width=True)
            rule_txt = "semua jenis harus terjangkau" if RULE == "all" else "cukup salah satu jenis"
            st.caption(f"Aturan gabungan (Semua fasilitas): {rule_txt}. Di kelurahan Sparse/Dispersed radius "
                       f"otomatis × {fmt_id(SP_FACTOR, 1)}.")
        COV = coverage_view(DATA_KEY, GRID_FILE, fac_cat, radii_items, RULE, SP_FACTOR)

    st.markdown("### Jelajahi area")
    st.caption("Klik nama kelurahan untuk memilih dan terbang ke wilayahnya.")
    q = st.text_input("Cari wilayah", placeholder="Cari wilayah...", label_visibility="collapsed")

    lst = SCOPE_AREAS.copy()
    lst["_rank"] = lst[label_col].map({l: i for i, l in enumerate(LABEL_ORDER)})
    lst = lst.sort_values(["_rank", "nearest_network_dist_km"])
    if q.strip():
        qq = q.strip().lower()
        lst = lst[lst["kelurahan"].fillna("").astype(str).str.lower().str.contains(qq, regex=False)
                  | lst["kecamatan"].fillna("").str.lower().str.contains(qq, regex=False)]
    counts = SCOPE_AREAS[label_col].value_counts()
    st.markdown(
        f'<div class="muted" style="margin:-4px 0 8px 0">{len(lst)} dari {len(SCOPE_AREAS)} kelurahan · '
        + " ".join(f'{badge(l, True)} {int(counts.get(l, 0))}' for l in LABEL_ORDER) + "</div>",
        unsafe_allow_html=True)

    # SATU widget radio bergaya kartu (bukan N × [kontainer + 2 kolom + teks + tombol]
    # ≈ 336 elemen). Filter pencarian hanya memotong daftar di memori.
    opts = lst["area_id"].astype(str).tolist()
    if sel_id is not None and sel_id not in opts:
        opts = [sel_id] + opts                      # pilihan aktif tetap terlihat saat difilter
    st.session_state.area_pick = sel_id             # sinkron dari peta / reset (sebelum widget dibuat)
    labels = area_labels(DATA_KEY, label_col)
    with st.container(height=430 if not MODE2 else 300, key="area_list"):
        if not opts:
            st.markdown('<div class="muted">Tidak ada wilayah yang cocok.</div>', unsafe_allow_html=True)
        else:
            st.radio("Daftar kelurahan", opts, key="area_pick", format_func=labels.get,
                     on_change=on_pick_area, label_visibility="collapsed")

    # --- Legenda (ikon identik dengan peta)
    n_view = int(len(fac) if fac_cat is None else (fac["category"] == fac_cat).sum())
    rows = []
    for cat, (_, nm, _col) in FAC_TYPES.items():
        n_all = int(((fac["category"] == cat) & (fac["kota"] == IN_KOTA if IN_KOTA else True)).sum())
        active = fac_cat in (None, cat)
        rad = (f' <span class="muted">· r {fmt_id(st.session_state[f"rad_{cat}"])} km</span>' if MODE2 else "")
        rows.append(f'<div class="legend-row" style="opacity:{1 if active else .4}">'
                    f'<span>{icon_img(cat, 20, "margin-right:8px")}{nm}{rad}</span>'
                    f'<b>{fmt_id(n_all, 0)}</b></div>')
    has_sp = bool((areas["regime"] == REGIME_SP).any())
    extra = ""
    if not MODE2 and has_sp:
        extra = (f'<div class="legend-row"><span><span class="sq-dash"></span>'
                 f'Kelurahan Sparse / Dispersed (HDBSCAN + LISA)</span></div>')
    if MODE2:
        extra = (
            f'<div class="legend-row"><span><span class="dot" style="background:{COVER_BLUE}"></span>'
            f'Tercakup (grid penduduk)</span></div>'
            f'<div class="legend-row"><span><span class="dot" style="background:{BLIND_RED}"></span>'
            f'Tidak tercakup / blind spot</span></div>'
            + (f'<div class="legend-row"><span><span class="ring"></span>'
               f'Blind spot terisolasi (noise HDBSCAN) → layanan keliling</span></div>'
               if COV is not None and COV["mobile_cells"] else "")
            + f'<div class="legend-row"><span><span class="prio" style="margin:0 8px 0 0">#1</span>'
            f'Anomali kritis (Isolation Forest)</span></div>'
            + (f'<div class="legend-row"><span><span class="sq-dash"></span>'
               f'Kelurahan Sparse (radius × {fmt_id(SP_FACTOR, 1)})</span></div>' if has_sp else ""))
    st.markdown(f'<div class="card"><h4>Jenis Fasilitas</h4>{"".join(rows)}{extra}'
                f'<div class="muted" style="margin-top:6px">Ditampilkan di peta: {fmt_id(n_view, 0)} titik · '
                f'perbesar peta (zoom ≥ {ICON_MIN_ZOOM}) untuk ikon, klik ikon untuk radius layanannya'
                f'{" · jumlah di legenda: " + esc(IN_KOTA) if IN_KOTA else ""}</div></div>',
                unsafe_allow_html=True)

    # --- Evaluasi model (sesuai mode router)
    st.markdown(eval_card_html(), unsafe_allow_html=True)


tick("sidebar")

# =====================================================================
# Peta (satu objek folium.Map standar)
# =====================================================================
def view_state():
    ss = st.session_state
    return {"sel": ss.selected_area_id, "token": f"{ss.view_token}:{ss.view_nonce}",
            "action": ss.view_action, "bounds": KB.get(ss.kota_choice, KB[KOTA_ALL])}


@st.cache_data(show_spinner=False)
def facility_points(data_dir: str, cat):
    a, _g, _bb, f, _m, _b = load_data(data_dir)
    sub = f if cat is None else f[f["category"] == cat]
    kinds = list(FAC_TYPES)
    sub = sub[sub["category"].isin(kinds)]
    ids = a["area_id"].astype(str).tolist()
    pos = {aid: i for i, aid in enumerate(ids)}
    pts = [[round(float(r.lat), 5), round(float(r.lon), 5), kinds.index(r.category), esc(r.name),
            -1 if pd.isna(r.area_id) else pos.get(str(r.area_id), -1)]
           for r in sub.itertuples(index=False)]
    return pts, ids


@st.cache_data(show_spinner=False)
def facility_radius_scale(data_dir: str, cat, factor: float):
    a, _g, _bb, f, _m, _b = load_data(data_dir)
    sub = f if cat is None else f[f["category"] == cat]
    sub = sub[sub["category"].isin(list(FAC_TYPES))]
    reg = dict(zip(a["area_id"].astype(str), a["regime"]))
    return [float(factor) if reg.get(str(x)) == REGIME_SP else 1.0 for x in sub["area_id"]]


@st.cache_data(show_spinner=False)
def service_circles(data_dir: str, cat, radii_items: tuple, factor: float = DEFAULT_SPARSE_FACTOR):
    *_, f, _m, _b = load_data(data_dir)
    radii = dict(radii_items)
    kinds = list(FAC_TYPES)
    sub = f if cat is None else f[f["category"] == cat]
    sub = sub[sub["category"].isin(kinds)]
    scale = facility_radius_scale(data_dir, cat, factor)
    return [[round(float(r.lat), 5), round(float(r.lon), 5), int(radii[r.category] * sc * 1000),
             kinds.index(r.category)] for r, sc in zip(sub.itertuples(index=False), scale)]


@st.cache_data(show_spinner=False)
def grid_points_base(data_dir: str, grid_file, res_hint=None):
    g = load_grid(data_dir, grid_file)
    lat = g["lat"].to_numpy("float64"); lon = g["lon"].to_numpy("float64")
    res = float(res_hint) if res_hint else float(np.median(np.diff(np.unique(np.round(lat, 7)))))
    lat0, lon0 = float(lat.max()), float(lon.min())
    row = np.rint((lat0 - lat) / res).astype(int)
    col = np.rint((lon - lon0) / res).astype(int)
    err = max(np.abs(lat0 - row * res - lat).max(), np.abs(lon0 + col * res - lon).max())
    if err > res * 0.05:            # grid tidak teratur → tetap kirim lat/lon (5 desimal) apa adanya
        return (np.round(lat, 5).tolist(), np.round(lon, 5).tolist(), g["pop_val"].round(0).astype(int).tolist(),
                float(np.percentile(g["pop_val"], 95)), (0.0, 0.0, 0.0), False)
    return (row.tolist(), col.tolist(), g["pop_val"].round(0).astype(int).tolist(),
            float(np.percentile(g["pop_val"], 95)), (lat0, lon0, res), True)


@st.cache_data(show_spinner=False, max_entries=64)
def coverage_points_js(data_key, grid_file, fac_cat, radii_items, rule, factor, res_hint):
    cov = coverage_view(data_key, grid_file, fac_cat, radii_items, rule, factor)
    a_, b_, pop, p95, origin, encoded = grid_points_base(data_key, grid_file, res_hint)
    state = np.where(cov["cov"], 1, np.where(cov["noise"], 2, 0)).astype(int).tolist()
    pts = [list(t) for t in zip(a_, b_, pop, state)]
    return _js(pts), p95, (origin if encoded else None)


@st.cache_data(show_spinner=False, max_entries=16)
def service_circles_js(data_key, cat, radii_items, factor):
    return _js(service_circles(data_key, cat, radii_items, factor))


@st.cache_data(show_spinner=False, max_entries=16)
def facility_reach(data_key, grid_file, cat, radii_items, factor):
    *_, f, _m, _b = load_data(data_key)
    sub = f if cat is None else f[f["category"] == cat]
    sub = sub[sub["category"].isin(list(FAC_TYPES))]
    g = load_grid(data_key, grid_file)
    if g is None or PROJ is None:
        return [-1] * len(sub)
    from scipy.spatial import cKDTree
    radii = dict(radii_items)
    scale = facility_radius_scale(data_key, cat, factor)
    tree = cKDTree(g[["x_km", "y_km"]].to_numpy("float64"))
    w = g["pop_val"].to_numpy("float64")
    xy = np.c_[(sub["lon"].to_numpy(float) - PROJ["lon0"]) * PROJ["kx"],
               (sub["lat"].to_numpy(float) - PROJ["lat0"]) * PROJ["ky"]]
    out = []
    for (x, y), c, sc in zip(xy, sub["category"], scale):
        idx = tree.query_ball_point([x, y], r=radii[c] * sc)
        out.append(int(round(w[idx].sum())) if idx else 0)
    return out


@st.cache_data(show_spinner=False, max_entries=16)
def facility_points_js(data_key, cat, radii_items, factor):
    pts, ids = facility_points(data_key, cat)
    reach = facility_reach(data_key, GRID_FILE, cat, radii_items, factor)
    scale = facility_radius_scale(data_key, cat, factor)
    radii = dict(radii_items)
    kinds = list(FAC_TYPES)
    pts = [p + [r, int(round(radii[kinds[p[2]]] * sc * 1000))] for p, r, sc in zip(pts, reach, scale)]
    a, *_ = load_data(data_key)
    names = dict(zip(a["area_id"].astype(str), a["kelurahan"].astype(str)))
    return _js(pts), _js(ids), _js([esc(names.get(i, i)) for i in ids])


def _noninteractive_geojson(data, name, style):
    # interactive=False (opsi Leaflet via **kwargs folium) → klik menembus ke poligon kelurahan
    try:
        return folium.GeoJson(data, name=name, style_function=style, interactive=False)
    except TypeError:   # folium lama tanpa **kwargs
        return folium.GeoJson(data, name=name, style_function=style)


def get_map(data_key: str, mode2: bool, label_col: str, fac_cat, radii_items: tuple, rule: str,
            carto_key, init_state_json: str, factor: float = DEFAULT_SPARSE_FACTOR) -> folium.Map:
    cov_args = (data_key, GRID_FILE, fac_cat, radii_items, rule, factor)
    cov = coverage_view(*cov_args) if mode2 else None
    init_state = json.loads(init_state_json) if init_state_json else None
    return build_map(label_col, fac_cat, mode2, cov, dict(radii_items), carto_key, init_state, cov_args, factor)


def build_map(label_col: str, fac_cat, mode2: bool, cov, radii: dict, carto_key, init_state,
              cov_args=None, factor: float = DEFAULT_SPARSE_FACTOR) -> folium.Map:
    fmap = folium.Map(location=[(bounds[0][0] + bounds[1][0]) / 2, (bounds[0][1] + bounds[1][1]) / 2],
                      zoom_start=11, tiles=None, control_scale=True, prefer_canvas=True, max_zoom=20)

    # Peta dasar (mode 2: "Peta Polos (Tanpa Label)" sebagai default)
    for i, (name, url, attr, opts) in enumerate(basemap_list(mode2, carto_key)):
        folium.TileLayer(tiles=url, attr=attr, name=name, overlay=False, control=True,
                         show=(i == 0), **opts).add_to(fmap)

    # a) kelurahan — mode 1: warna klaster; mode 2: garis putus-putus abu-abu
    #    kelurahan Sparse/Dispersed: garis ungu putus-putus (kedua mode)
    if mode2:
        style = lambda f: ({"fillColor": "#A78BFA", "color": SPARSE_LINE, "weight": 1.6, "dashArray": "6 4",
                            "fillOpacity": 0.05, "opacity": 0.95} if f["properties"].get("_sp") else
                           {"fillColor": "#94A3B8", "color": "#64748B", "weight": 1.1, "dashArray": "4 4",
                            "fillOpacity": 0.02, "opacity": 0.9})
    else:
        style = lambda f: ({"fillColor": f["properties"]["_fill"], "color": SPARSE_LINE, "weight": 2.0,
                            "dashArray": "6 4", "fillOpacity": FILL_OPACITY, "opacity": 0.95}
                           if f["properties"].get("_sp") else
                           {"fillColor": f["properties"]["_fill"], "color": "#64748B",
                            "weight": 1.2, "fillOpacity": FILL_OPACITY, "opacity": 0.9})
    areas_layer = folium.GeoJson(
        areas_fc_for_model(DATA_KEY, label_col), name="Kelurahan", style_function=style,
        highlight_function=lambda f: {"weight": 2.5, "color": "#1E293B", "fillOpacity": 0.38 if not mode2 else 0.08},
        tooltip=folium.GeoJsonTooltip(fields=["kelurahan", "kecamatan", "kota", "mode", "status", "e2sfca", "jarak"],
                                      aliases=["Kelurahan", "Kecamatan", "Kota", "Mode", "Status", "Skor E2SFCA",
                                               "Jarak / waktu tempuh"],
                                      sticky=True),
    ).add_to(fmap)

    # b) Sorotan wilayah terpilih → digambar di browser oleh LiveMap (tidak ada di HTML peta)

    if mode2 and cov is not None:
        # c) Lingkaran radius layanan + titik grid penduduk (biru / merah) — kanvas di bawah poligon
        pts_js, p95, origin = coverage_points_js(*cov_args, COV_META.get("pixel_size_deg"))
        CoverageOverlay(service_circles_js(DATA_KEY, fac_cat, tuple(sorted(radii.items())), factor),
                        [FAC_COLORS[k] for k in FAC_TYPES], pts_js, p95, origin).add_to(fmap)

        # d) Top N anomali Isolation Forest: garis tebal putus-putus + lencana nomor
        for t in IF_TOP:
            aid = t.get("area_id")
            if aid not in geoms:
                continue
            _noninteractive_geojson(
                {"type": "FeatureCollection",
                 "features": [{"type": "Feature", "geometry": geoms[aid], "properties": {}}]},
                f"Prioritas #{t['rank']}",
                lambda f: {"fill": False, "color": IF_COLOR, "weight": 4, "dashArray": "9 6", "opacity": 0.95},
            ).add_to(fmap)
            c_lat, c_lon = areas_fc_center(aid)
            folium.Marker(
                [c_lat, c_lon], icon=folium.DivIcon(
                    html=f'<div class="jb-prio">#{int(t["rank"])}</div>', icon_size=(30, 30), icon_anchor=(15, 15)),
                tooltip=(f"Prioritas Intervensi #{int(t['rank'])}: {t.get('kelurahan', '')} · "
                         f"blind spot {fmt_id(t.get('blind_pop'), 0)} jiwa"),
            ).add_to(fmap)

    # f) Fasilitas sebagai ikon SVG (kedua mode)
    radii_items = tuple(sorted(radii.items()))
    fpts_js, fids_js, fnames_js = facility_points_js(DATA_KEY, fac_cat, radii_items, factor)
    FacilityIcons(fpts_js, fids_js, fnames_js, list(FAC_TYPES), radii, size=26).add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)

    # Tampilan, sorotan & aksi (pan/reset) ditangani LiveMap di browser.
    LiveMap(areas_layer, None, full_bounds=bounds, init_state=init_state).add_to(fmap)
    # Gaya lencana prioritas di dalam iframe peta
    fmap.get_root().header.add_child(folium.Element(
        "<style>.jb-prio{width:30px;height:30px;border-radius:50%;background:#B91C1C;color:#fff;"
        "font:800 13px/26px Inter,Segoe UI,sans-serif;text-align:center;border:2.5px solid #fff;"
        "box-shadow:0 2px 4px rgba(0,0,0,.35)}"
        ".jb-fpop{font-family:Inter,Segoe UI,sans-serif;color:#0F172A;border-left:4px solid var(--c);"
        "padding:2px 0 2px 10px;min-width:180px}"
        ".jb-fpop-t{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:var(--c)}"
        ".jb-fpop-n{font-size:14px;font-weight:750;margin:2px 0 3px;line-height:1.25}"
        ".jb-fpop-m{font-size:12px;color:#475569}"
        ".jb-fpop-v{font-size:20px;font-weight:800;margin-top:6px}.jb-fpop-v span{font-size:12px;font-weight:600;color:#475569}"
        ".jb-fpop-k{font-size:11px;color:#475569}"
        ".leaflet-popup-content-wrapper{border-radius:12px;box-shadow:0 6px 20px rgba(15,23,42,.25)}"
        "</style>"))
    return fmap


def areas_fc_center(aid):
    r = areas_by_id.loc[aid]
    lat, lon = r.get("cen_lat"), r.get("cen_lon")
    if pd.notna(lat) and pd.notna(lon):
        return float(lat), float(lon)
    (s_, w_), (n_, e_) = bboxes[aid]
    return (s_ + n_) / 2, (w_ + e_) / 2


_radii_now = (tuple(sorted((c, float(st.session_state[f"rad_{c}"])) for c in FAC_TYPES)) if MODE2
              else tuple(sorted(BASE_RADII.items())))   # mode 1: radius aturan pipeline
fmap = get_map(
    DATA_KEY, MODE2, label_col, fac_cat, _radii_now, RULE,
    _carto_key(),
    "" if LIVE_CHANNEL else json.dumps(view_state()),   # mode cadangan: status ikut di HTML
    SP_FACTOR,
)

# Saluran status untuk LiveMap (elemen tersembunyi). Hanya elemen kecil ini yang berubah
# saat memilih wilayah; HTML peta tetap sama → tidak digambar ulang.
if LIVE_CHANNEL:
    with st.container(key="jbstate"):
        st.markdown(f'<div class="jb-map-state">{html.escape(json.dumps(view_state()))}</div>',
                    unsafe_allow_html=True)
tick("bangun peta")

# Key TETAP → komponen (iframe) tidak pernah dihancurkan. Hanya "last_clicked" yang dikembalikan,
# jadi geser/zoom oleh pengguna tidak memicu rerun (zoom diingat oleh LiveMap di browser).
out = st_folium(
    fmap, key="main_map",
    height=520, use_container_width=True,
    returned_objects=["last_clicked"],
)

tick("st_folium")

# Cadangan: bila klik belum terbaca di awal skrip (mis. versi streamlit-folium lain),
# proses di sini seperti sebelumnya. Normalnya sudah diproses → tidak ada rerun kedua.
if consume_map_click(out):
    st.rerun()


# =====================================================================
# Kartu statistik mode 2
# =====================================================================
def facility_rank(name, category) -> int:
    n = str(name or "").strip().lower()
    if not n or n in ("(tanpa nama)", "tanpa nama"):
        return 9
    if "posyandu" in n:
        return 8
    if n.startswith("rsud") or "rumah sakit umum daerah" in n:
        return 0
    if n.startswith(("rs ", "rsu", "rsia", "rumah sakit")):
        return 1
    if "puskesmas" in n:
        return 2
    if "klinik" in n:
        return 3
    return 4


def metric(k, v, u=""):
    return f'<div class="metric"><div class="k">{k}</div><div class="v">{v}</div><div class="u">{u}</div></div>'


if MODE2 and COV is not None:
    _w = GRID["pop_val"].to_numpy("float64")
    _m = GRID["kelurahan_id"].isin(set(SCOPE_IDS)).to_numpy() if IN_KOTA else np.ones(len(GRID), dtype=bool)
    tot = float(_w[_m].sum()) or 1.0
    c0 = float(_w[_m & COV["cov"]].sum())
    mob_pop = float(_w[_m & COV["noise"]].sum())
    mob_n = int((_m & COV["noise"]).sum())
    radii_now = {c: float(st.session_state[f"rad_{c}"]) for c in FAC_TYPES}
    if fac_cat:
        scope = f"{FAC_TYPES[fac_cat][1]} ≤ {fmt_id(radii_now[fac_cat])} km"
    else:
        joiner = " dan " if RULE == "all" else " atau "
        scope = joiner.join(f"{FAC_TYPES[c][1]} ≤ {fmt_id(radii_now[c])} km" for c in FAC_TYPES)
    if (areas["regime"] == REGIME_SP).any():
        scope += f" (× {fmt_id(SP_FACTOR, 1)} di kelurahan Sparse)"
    top_txt = " · ".join(f"#{int(t['rank'])} {esc(t.get('kelurahan', ''))}"
                         + (f" <span class='muted'>({esc(KOTA_SHORT.get(t.get('kota'), ''))})</span>"
                            if t.get("kota") else "") for t in IF_TOP) or "–"
    top_sub = "Isolation Forest · kepadatan blind spot & jarak jaringan jalan"
    mob_name = MOBILE_NAME.get(fac_cat, "Mobile Clinic / School Bus") if fac_cat else "Mobile Clinic / School Bus"
    if mob_n:
        mob_v = f"{fmt_id(mob_pop, 0)} <span class='pct'>jiwa · {mob_n} titik</span>"
        mob_u = f"noise HDBSCAN (−1) di wilayah Sparse · cocok untuk {mob_name}"
    else:
        mob_v, mob_u = "–", "tidak ada blind spot terisolasi (hanya di kelurahan Sparse / Dispersed)"
    cards = "".join([
        metric("Populasi Tercakup", f"{fmt_id(c0, 0)} <span class='pct'>({fmt_id(c0 / tot * 100, 1)}%)</span>",
               f"titik biru · {scope}"),
        metric("Populasi Blind Spot", f"{fmt_id(tot - c0, 0)} <span class='pct'>({fmt_id((tot - c0) / tot * 100, 1)}%)</span>",
               "titik merah / ungu · di luar radius layanan"),
        metric(f"Anomali Kritis Top {len(IF_TOP)} (DKI)", f"<span style='font-size:.95rem'>{top_txt}</span>", top_sub),
        metric("Blind Spot Terisolasi", mob_v, mob_u),
    ])
    st.markdown(f'<div class="card" style="margin-top:14px">'
                f'<div class="muted" style="text-transform:uppercase;letter-spacing:.06em;font-size:.75rem">'
                f'Cakupan Radius & Populasi · {esc(IN_KOTA or "DKI Jakarta")} · total {fmt_id(tot, 0)} jiwa (WorldPop)</div>'
                f'<div class="metric-grid" style="margin-top:8px">{cards}</div></div>',
                unsafe_allow_html=True)


# =====================================================================
# Detail wilayah terpilih
# =====================================================================
if sel_id is None:
    st.markdown(
        '<div class="card" style="margin-top:14px">'
        '<div class="muted" style="text-transform:uppercase;letter-spacing:.06em;font-size:.75rem">Area Terpilih</div>'
        '<h3 style="margin:4px 0 6px 0">Belum ada kelurahan terpilih</h3>'
        '<div class="muted">Klik salah satu kelurahan di peta atau di daftar sidebar untuk melihat '
        'detailnya. Ikon fasilitas di kelurahan terpilih akan ditampilkan penuh, yang lain lebih transparan.</div>'
        '</div>', unsafe_allow_html=True)
    sel_area = None
else:
    sel_area = areas_by_id.loc[sel_id]

a = sel_area if sel_area is not None else areas_by_id.iloc[0]
lab = a[label_col]
fac_in = fac[fac["area_id"] == sel_id].copy()

per_type = " · ".join(f"{FAC_TYPES[c][1]} {fmt_id(a.get(f'D_{c}_km'))} km" for c in FAC_TYPES
                      if f"D_{c}_km" in a.index)
per_time = " · ".join(f"{FAC_TYPES[c][1]} {fmt_id(a.get(f'T_{c}_min'), 1)}" for c in FAC_TYPES
                      if f"T_{c}_min" in a.index)
a_regime = a.get("regime") if a.get("regime") in REGIME_INFO else REGIME_HD
is_sp = a_regime == REGIME_SP
n_local = fnum(a.get("n_facilities"), float(len(fac_in)))
e2 = fnum(a.get("e2sfca_score"))
e2s = fnum(a.get("e2sfca_score_sparse"))
e2_main = e2s if is_sp else e2
e2_u = (f"radius {'sparse 3/6/15' if is_sp else 'standar 1/2/5'} km · 1,0 = rata-rata DKI"
        + (f" · standar {fmt_id(e2, 2)}" if is_sp else f" · radius sparse {fmt_id(e2s, 2)}"))
if n_local == 0 and fnum(e2_main, 0) > 0:
    e2_u += " · <b>tanpa fasilitas lokal, tetap terlayani lintas kelurahan</b>"
lq = a.get("lisa_quadrant_display")
lq = lq if isinstance(lq, str) and lq else None
lp = fnum(a.get("lisa_p") if is_sp else a.get("lisa_all_p"))
lisa_v = LISA_DESC.get(lq, lq or "–").split(" · ")[0] if lq else "–"
lisa_u = ((LISA_DESC.get(lq, "").split(" · ")[-1] + " · " if lq and lq in LISA_DESC else "")
          + (f"p = {fmt_id(lp, 3)}{' (signifikan)' if lp < 0.05 else ''}" if np.isfinite(lp) else "")
          + (" · LISA mesin sparse (E2SFCA sparse + waktu tempuh)" if is_sp else " · LISA deskriptif E2SFCA (seluruh DKI)"))
reason = str(a.get("regime_reason") or "")
cells = [
    metric("Mode router", regime_badge(a_regime, short=True),
           f"{esc(reason)} · ρ<sub>eff</sub> {fmt_id(a.get('effective_pop_density'), 0)} jiwa/km² · "
           f"SDI {fmt_id(a.get('sdi'), 3)}" + (" · <b>data simulasi</b>" if str(a.get("simulated_sparse")).lower() == "true" else "")),
    metric("Fasilitas lokal → skor E2SFCA", f"{fmt_id(n_local, 0)} <span class='pct'>titik</span> → "
           f"{fmt_id(e2_main, 2)}", e2_u),
    metric("Waktu tempuh jaringan jalan", f"{fmt_id(a.get('travel_time_min'), 1)} <span class='pct'>menit</span>",
           f"rata-rata 3 jenis (40/30/20 km/j) · {per_time}"),
    metric("Kuadran LISA", lisa_v, lisa_u),
    metric("Jarak jaringan jalan ke fasilitas", f"{fmt_id(a['nearest_network_dist_km'])} km",
           f"rata-rata 3 jenis · {per_type}"),
    metric("Fasilitas per 10 rb penduduk", fmt_id(a["facilities_per_10k"], 2),
           f"hitungan lokal (sebelum koreksi E2SFCA) · total {fmt_id(n_local, 0)} titik"),
    metric("Kepadatan jalan", fmt_id(a["road_density"], 1), "km/km²"),
    metric("Estimasi penduduk", fmt_id(a["population"], 0), f"jiwa · luas {fmt_id(a.get('area_km2'), 2)} km²"),
]
if "coverage_rate" in a.index and pd.notna(a.get("coverage_rate")):
    cells.append(metric("Cakupan penduduk", f"{fmt_id(a['coverage_rate'] * 100, 1)}%",
                        f"blind spot {fmt_id(a.get('blind_pop'), 0)} jiwa · aturan pipeline"
                        + (f" (radius × {fmt_id(SP_FACTOR, 1)})" if is_sp else "")))
if is_sp:
    cells.append(metric("Pemukiman HDBSCAN", f"{fmt_id(a.get('n_settlements'), 0)} <span class='pct'>klaster</span>",
                        f"penduduk tersebar (noise) {fmt_id(fnum(a.get('noise_pop_share'), 0) * 100, 1)}% → "
                        f"kandidat layanan keliling"))
grid_html = "".join(cells)
prio = a.get("if_priority")
prio_badge = (f'<span class="prio" title="Prioritas Intervensi (Isolation Forest)">'
              f'Prioritas #{int(prio)}</span>' if prio is not None and pd.notna(prio) else "")
engine_txt = "HDBSCAN + LISA" if is_sp else "K-Means (E2SFCA)"

if fac_in.empty:
    fac_html = ('<div class="muted" style="padding:6px 0">Tidak ada fasilitas tercatat di wilayah ini '
                'pada data OSM.</div>')
else:
    fac_in["_o"] = fac_in["category"].map({c: i for i, c in enumerate(FAC_TYPES)})
    fac_in["_r"] = [facility_rank(n, c) for n, c in zip(fac_in["name"], fac_in["category"])]
    fac_in = fac_in.sort_values(["_o", "_r", "name"])
    items = []
    for r in fac_in.itertuples(index=False):
        nm = FAC_TYPES[r.category][1] if r.category in FAC_TYPES else str(r.category)
        ic = icon_img(r.category, 18, "margin-right:8px") if r.category in FAC_TYPES else ""
        items.append(f'<div class="fac-item">{ic}'
                     f'<span style="flex:1">{esc(r.name)}</span><span class="muted">{esc(nm)}</span></div>')
    fac_html = "".join(items)

if sel_area is not None:
    st.markdown(
        f'<div class="card" style="margin-top:14px">'
        f'<div class="muted" style="text-transform:uppercase;letter-spacing:.06em;font-size:.75rem">Area Terpilih</div>'
        f'<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:2px 0 4px 0">'
        f'<h3 style="margin:0">{esc(a["kelurahan"])}</h3>{badge(lab)}{regime_badge(a_regime, short=True)}{prio_badge}'
        f'<span class="muted">{LABEL_DESC.get(lab, "")} · {esc(engine_txt)}</span></div>'
        f'<div class="muted" style="margin-bottom:12px">Kecamatan {esc(a["kecamatan"])} · Kota {esc(a["kota"])}</div>'
        f'<div class="metric-grid">{grid_html}</div>'
        f'<h4 style="margin:16px 0 4px 0">Fasilitas di wilayah ini ({len(fac_in)})</h4>{fac_html}'
        f'</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="muted" style="text-align:center;margin-top:6px">'
    'Data: BIG (batas desa/kelurahan 2026) · WorldPop · © OpenStreetMap contributors. '
    'E2SFCA = Enhanced Two-Step Floating Catchment Area (peluruhan Gauss, lintas batas kelurahan). '
    'Jarak & waktu tempuh = jaringan jalan OSM (40/30/20 km/j menurut kelas jalan), rata-rata berbobot penduduk '
    'dari sel WorldPop 100 m; cakupan mode 2 = jarak garis lurus dari tiap sel. '
    'Router: ρ<sub>eff</sub> > 3.000 jiwa/km², jalan ≥ 5 km/km² & SDI ≤ 0,65 → High-Density; selainnya Sparse/Dispersed.'
    + (f' <b>Sumber jalan: {esc((metrics.get("road_network") or {}).get("source", "–"))}</b>.'
       if (metrics.get("road_network") or {}).get("source") not in (None, "graphml_cache", "osmnx_download",
                                                                     "stage1_graphml_cache") else "")
    + '</div>', unsafe_allow_html=True)

if DEBUG:
    tick("detail")
    parts = " · ".join(f"{_T[i][0]} {(_T[i][1] - _T[i - 1][1]) * 1000:.0f} ms" for i in range(1, len(_T)))
    st.markdown(f'<div class="muted" style="text-align:center">⏱ {parts} · total '
                f'{(_T[-1][1] - _T[0][1]) * 1000:.0f} ms</div>', unsafe_allow_html=True)
