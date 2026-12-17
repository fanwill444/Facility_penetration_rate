# -*- coding: utf-8 -*-
import re
import sys
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================================================
# 0. Konfigurasi path & parameter
# ============================================================
DATA_DIR = Path(__file__).resolve().parent / "Data"
OUT_DIR = Path(__file__).resolve().parent / "Output"

BOUNDARY_PATH = DATA_DIR / "dki_jakarta_2026.geojson"   # ganti di sini kalau nama file-nya beda
FACILITIES_PATH = DATA_DIR / "facilities.geojson"

OUT_GPKG = OUT_DIR / "dki_facilities_clean.gpkg"
OUT_CSV = OUT_DIR / "dki_facility_counts.csv"
OUT_PNG = OUT_DIR / "dki_facilities_map.png"
OUT_HTML = OUT_DIR / "dki_facilities_map.html"

GEO_CRS = "EPSG:4326"
METRIC_CRS = "EPSG:32748"  # WGS 84 / UTM zone 48S (proyeksi metrik untuk Jakarta)
FACILITY_TYPES = ["hospital", "clinic", "school"]

# [Improvement 1] Radius merge spasial dibedakan per kategori fasilitas (satuan: meter)
# - hospital: 250m (gabungkan gedung utama RS dengan gedung rawat inap terpisah di kompleks yang sama, mis. RSUP Persahabatan & Gedung Anggrek)
# - clinic:   100m (gabungkan gedung poli berbeda / titik duplikat dari klinik yang sama)
# - school:    60m (gabungkan beberapa gedung dalam satu kampus / SD satu kompleks, biar coverage lokal nggak over-estimate)
DEDUP_RADIUS_BY_CAT = {
    "hospital": 250.0,
    "clinic": 100.0,
    "school": 60.0,
}

EXCLUDE_NAME_KEYWORDS = (
    "hewan", "veterinary", "vet ", "pet ",      # RS hewan / pet clinic (mis. Rumah Sakit Hewan Jakarta)
    "kecantikan", "aesthetic", "skin care",     # klinik kecantikan / beauty clinic
    "kursus", "bimbel", "les ",                 # bimbel / kursus (bukan sekolah formal full-day)
)
EXCLUDE_NOTE_KEYWORDS = ("bongkar", "tutup", "pindah")  # sudah dibongkar, tutup, atau pindah

KOTA_LIST = ["Jakarta Barat", "Jakarta Pusat", "Jakarta Selatan", "Jakarta Timur", "Jakarta Utara"]
KOTA_KEYS = {
    "jakartabarat": "Jakarta Barat",
    "jakartapusat": "Jakarta Pusat",
    "jakartaselatan": "Jakarta Selatan",
    "jakartatimur": "Jakarta Timur",
    "jakartautara": "Jakarta Utara",
}



def kota_of(v):
    k = re.sub(r"[^a-z0-9]", "", str(v).lower())
    for key, name in KOTA_KEYS.items():
        if k.endswith(key):
            return name
    return None


def first_present(cols, candidates):
    return next((c for c in candidates if c in cols), None)


def is_excluded_facility(row: pd.Series) -> bool:
    name_val = " ".join(
        str(row.get(c, "") or "") for c in ("name", "NAMOBJ", "nama", "alt_name")
    ).lower()
        if any(re.search(rf"\b{re.escape(kw.strip())}\b", name_val) for kw in EXCLUDE_NAME_KEYWORDS):
            return True

    note_val = " ".join(
        str(row.get(c, "") or "") for c in ("note", "description", "status")
    ).lower()
    if any(kw in note_val for kw in EXCLUDE_NOTE_KEYWORDS):
        return True

    return False


def classify_facility(row: pd.Series):

    tokens = set()
    raw_texts = []

    for col in ("category", "amenity", "healthcare", "building", "type", "jenis"):
        val = str(row.get(col, "") or "").lower().strip()
        if not val or val in ("nan", "none", "yes"):
            continue
        raw_texts.append(val)
        for part in re.split(r"[;,/]", val):
            part = part.strip()
            if part:
                tokens.add(part)

    joined = " ".join(raw_texts)

    # 1) Prioritas pertama: match rumah sakit
    if "hospital" in tokens or "rumah sakit" in joined or bool(tokens & {"rs", "rsud", "rsia", "rsu"}):
        return "hospital"

    # 2) Lalu match klinik / puskesmas
    if (
        tokens & {"clinic", "doctors", "health_post"}
        or "puskesmas" in joined
        or "klinik" in joined
        or "balai pengobatan" in joined
    ):
        return "clinic"

    # 3) Terakhir match sekolah
    if (
        tokens & {"school", "kindergarten"}
        or "sekolah" in joined
        or bool(tokens & {"sd", "sdn", "smp", "smpn", "sma", "sman", "smk", "smkn", "madrasah", "mi", "mts", "ma"})
    ):
        return "school"

    return None


def compute_completeness_score(df: gpd.GeoDataFrame) -> np.ndarray:

    scores = np.zeros(len(df), dtype=int)
    name_cols = [c for c in ("name", "NAMOBJ", "nama") if c in df.columns]
    addr_cols = [c for c in ("addr:full", "addr:street", "alamat") if c in df.columns]
    code_cols = [c for c in ("npsn", "NPSN", "kode", "KODE") if c in df.columns]

    for idx, (_, row) in enumerate(df.iterrows()):
        s = 0
        if any(pd.notna(row[c]) and str(row[c]).strip() != "" for c in name_cols):
            s += 10
        if any(pd.notna(row[c]) and str(row[c]).strip() != "" for c in addr_cols):
            s += 3
        if any(pd.notna(row[c]) and str(row[c]).strip() != "" for c in code_cols):
            s += 5
        # hitung jumlah atribut non-null sebagai kunci sorting sekunder
        s += int(row.notna().sum())
        scores[idx] = s
    return scores


def save_facilities_png(kel: gpd.GeoDataFrame, fac: gpd.GeoDataFrame, out_path: Path):
    fig, ax = plt.subplots(figsize=(11, 11), dpi=220)

    city_colors = {
        "Jakarta Barat": "#f3f4f6",
        "Jakarta Pusat": "#e5e7eb",
        "Jakarta Selatan": "#f9fafb",
        "Jakarta Timur": "#eef2ff",
        "Jakarta Utara": "#f0fdf4",
    }
    for kota, grp in kel.groupby("kota"):
        grp.plot(
            ax=ax,
            facecolor=city_colors.get(kota, "#f8fafc"),
            edgecolor="#94a3b8",
            linewidth=0.5,
        )

    styles = {
        "school":   {"color": "#2563eb", "marker": "o", "size": 10, "alpha": 0.65, "label": "School"},
        "clinic":   {"color": "#f59e0b", "marker": "^", "size": 18, "alpha": 0.80, "label": "Clinic / Puskesmas"},
        "hospital": {"color": "#dc2626", "marker": "P", "size": 36, "alpha": 0.95, "label": "Hospital"},
    }
    for cat in ["school", "clinic", "hospital"]:
        sub = fac[fac["category"] == cat]
        if not sub.empty:
            st = styles[cat]
            sub.plot(
                ax=ax,
                color=st["color"],
                marker=st["marker"],
                markersize=st["size"],
                alpha=st["alpha"],
                label=f"{st['label']} ({len(sub)})",
                zorder=3 if cat == "hospital" else 2,
            )

    ax.set_title("DKI Jakarta Public Facilities Distribution (Cleaned)", fontsize=14, fontweight="bold", pad=12)
    ax.set_axis_off()
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_facilities_html(kel: gpd.GeoDataFrame, fac: gpd.GeoDataFrame, out_path: Path):
    bounds = kel.total_bounds
    center_lat = (bounds[1] + bounds[3]) / 2
    center_lon = (bounds[0] + bounds[2]) / 2

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
    )

    tooltip_cols = [c for c in ["kelurahan", "WADMKD", "NAMOBJ", "kota", "area_id"] if c in kel.columns]
    folium.GeoJson(
        kel[tooltip_cols + ["geometry"]],
        name="Kelurahan Boundaries",
        style_function=lambda _: {
            "fillColor": "#e2e8f0",
            "color": "#64748b",
            "weight": 1.0,
            "fillOpacity": 0.25,
        },
        highlight_function=lambda _: {"weight": 2.2, "color": "#0f172a", "fillOpacity": 0.4},
        tooltip=folium.GeoJsonTooltip(fields=tooltip_cols, sticky=True) if tooltip_cols else None,
    ).add_to(m)

    cat_cfg = {
        "hospital": {"label": "Hospital", "color": "#dc2626", "radius": 5.5},
        "clinic":   {"label": "Clinic / Puskesmas", "color": "#f59e0b", "radius": 4.2},
        "school":   {"label": "School", "color": "#2563eb", "radius": 3.5},
    }
    name_col = first_present(fac.columns, ["name", "NAMOBJ", "nama"])

    for cat, cfg in cat_cfg.items():
        sub = fac[fac["category"] == cat]
        fg = folium.FeatureGroup(name=f"{cfg['label']} ({len(sub)})", show=True)
        for _, row in sub.iterrows():
            fname = str(row[name_col]) if (name_col and pd.notna(row[name_col])) else "(Unnamed)"
            merged_n = int(row.get("merged_count", 1))
            merged_tag = f" (merge {merged_n} titik)" if merged_n > 1 else ""
            popup_html = (
                f"<b>{fname}{merged_tag}</b><br>"
                f"Category: {cfg['label']}<br>"
                f"Kota: {row.get('kota', '-')}<br>"
                f"Area ID: {row.get('area_id', '-')}"
            )
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=cfg["radius"],
                color="#ffffff",
                weight=0.8,
                fill=True,
                fill_color=cfg["color"],
                fill_opacity=0.85,
                popup=folium.Popup(popup_html, max_width=260),
                tooltip=f"{fname}{merged_tag}",
            ).add_to(fg)
        fg.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    m.save(str(out_path))



def main():
    for p in (BOUNDARY_PATH, FACILITIES_PATH):
        if not p.exists():
            sys.exit(f"File input lokal tidak ditemukan: {p}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Baca & standarisasi batas Kelurahan (hanya 5 kota daratan)
    kel = gpd.read_file(BOUNDARY_PATH)
    kel = (kel.set_crs(GEO_CRS) if kel.crs is None else kel).to_crs(GEO_CRS)

    city_col = first_present(kel.columns, ["kota", "WADMKK", "NAME_2", "kab_kota", "city"])
    kel["kota"] = kel[city_col].map(kota_of)
    kel = kel[kel["kota"].notna()].copy()

    id_col = first_present(kel.columns, ["area_id", "KDEPUM", "KDEBPS", "GID_4", "KDPKEL", "kode", "id"])
    kel["area_id"] = kel[id_col].astype(str).str.strip() if id_col else [f"JK_{i:03d}" for i in range(len(kel))]
    if kel["area_id"].duplicated().any():
        kel = kel.dissolve(by="area_id", aggfunc="first").reset_index()

    # 2) Baca titik fasilitas lokal, semua dijadikan Point
    fac = gpd.read_file(FACILITIES_PATH)
    raw_total = len(fac)
    fac = (fac.set_crs(GEO_CRS) if fac.crs is None else fac).to_crs(GEO_CRS)
    non_pt = ~fac.geom_type.isin(["Point"])
    if non_pt.any():
        fac.loc[non_pt, "geometry"] = fac.loc[non_pt].representative_point()

    # 3) Filter record noise + klasifikasi yang lebih kuat
    excluded_mask = fac.apply(is_excluded_facility, axis=1)
    n_excluded = int(excluded_mask.sum())
    fac = fac[~excluded_mask].copy()

    fac["category"] = fac.apply(classify_facility, axis=1)
    fac = fac[fac["category"].notna()].copy()

    # 4) Dedup berdasarkan kode unik (support OSM @id / NPSN Kemendikbud / kode Kemenkes)
    uid_col = first_present(fac.columns, ["npsn", "NPSN", "kode", "KODE", "@id", "id", "ID"])
    if uid_col:
        dup = fac[uid_col].notna() & fac.duplicated(subset=[uid_col], keep="first")
        fac = fac[~dup]

    # 5) Clip ke batas 5 kota DKI & spatial join ke Kelurahan (buang titik nyasar dari Bekasi / Depok / Tangsel)
    union = kel.geometry.union_all() if hasattr(kel.geometry, "union_all") else kel.unary_union
    fac = gpd.clip(fac, gpd.GeoDataFrame(geometry=[union], crs=GEO_CRS)).copy()
    fac = gpd.sjoin(fac, kel[["area_id", "kota", "geometry"]], how="inner", predicate="intersects")
    fac = fac[~fac.index.duplicated(keep="first")].drop(columns="index_right").reset_index(drop=True)
    before_spatial_dedup = len(fac)

    # 6) [Improvement 4] Sort berdasarkan kelengkapan info, lalu dedup tetangga spasial per kategori (jarak metrik EPSG:32748)
    fac["_score"] = compute_completeness_score(fac)
    fac = fac.sort_values(by="_score", ascending=False).reset_index(drop=True)

    fac_m = fac.to_crs(METRIC_CRS)
    coords = np.c_[fac_m.geometry.x.values, fac_m.geometry.y.values]
    cats = fac["category"].values

    keep = np.ones(len(fac), dtype=bool)
    merged_counts = np.ones(len(fac), dtype=int)

    for i in range(len(fac)):
        if not keep[i]:
            continue
        radius = DEDUP_RADIUS_BY_CAT.get(cats[i], 50.0)
        same_cat = (cats == cats[i]) & (np.arange(len(fac)) > i) & keep
        if same_cat.any():
            dists = np.hypot(coords[same_cat, 0] - coords[i, 0], coords[same_cat, 1] - coords[i, 1])
            dup_idx = np.where(same_cat)[0][dists <= radius]
            if len(dup_idx) > 0:
                keep[dup_idx] = False
                merged_counts[i] += len(dup_idx)

    fac["merged_count"] = merged_counts
    fac = fac.loc[keep].drop(columns=["_score"]).reset_index(drop=True)

    # 7) Hitung jumlah fasilitas per Kelurahan & export file data
    counts = (
        fac.groupby(["area_id", "category"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=kel["area_id"], columns=FACILITY_TYPES, fill_value=0)
        .add_prefix("n_")
        .reset_index()
    )

    if OUT_GPKG.exists():
        OUT_GPKG.unlink()
    keep_cols = [
        c for c in ["name", "NAMOBJ", "npsn", "category", "merged_count", "area_id", "kota", "geometry"]
        if c in fac.columns
    ]
    fac[keep_cols].to_file(OUT_GPKG, layer="facilities", driver="GPKG")
    counts.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # 8) Generate peta statis PNG & peta interaktif HTML
    save_facilities_png(kel, fac, OUT_PNG)
    save_facilities_html(kel, fac, OUT_HTML)

    print(f"✔ Record mentah: {raw_total} | Noise dibuang (RS hewan / sudah dibongkar, dll.): {n_excluded}")
    print(f"✔ Setelah clip spasial: {before_spatial_dedup} -> setelah dedup jarak per kategori: {len(fac)} (merge {before_spatial_dedup - len(fac)} titik duplikat / satu kompleks)")
    print(f"✔ Jumlah final per kategori: {fac['category'].value_counts().to_dict()}")
    print("Distribusi per kota:\n", fac.groupby(["kota", "category"]).size().unstack(fill_value=0).reindex(KOTA_LIST))
    print(f"✔ Data & visualisasi berhasil di-export:\n  - {OUT_GPKG}\n  - {OUT_CSV}\n  - {OUT_PNG}\n  - {OUT_HTML}")


if __name__ == "__main__":
    main()