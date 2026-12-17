# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from shapely.geometry import mapping
import matplotlib.pyplot as plt
import folium

# Path
BASE_DIR = Path(__file__).resolve().parent
BOUNDARY_PATH = BASE_DIR / "Data" / "dki_jakarta_2026.geojson"
WORLDPOP_PATH = BASE_DIR / "Data" / "worldpop.tif"
OUT_DIR = BASE_DIR / "Output"

OUT_CSV = OUT_DIR / "02_population.csv"
OUT_GPKG = OUT_DIR / "02_population.gpkg"
OUT_PNG = OUT_DIR / "viz_02_population.png"
OUT_HTML = OUT_DIR / "viz_02_population.html"

GEO_CRS = "EPSG:4326"
METRIC_CRS = "EPSG:32748"


#                      dki_jakarta_2026.geojson/kel, worldpop.tif -> (Type hint) table 2d
def extract_population(kel: gpd.GeoDataFrame, tif_path: Path) -> pd.DataFrame:
    rows = []
    # baca tif file dengan GDAL c++ pointer
    with rasterio.open(tif_path) as src:
        print(f"Baca raster: {tif_path.name} | CRS={src.crs} | resolution={src.res} | nodata={src.nodata}")
        k_proj = kel.to_crs(src.crs) if src.crs is not None else kel
        nod = src.nodata
        #        Move vector, not raster.

        for areaid, geome in zip(k_proj["area_id"], k_proj.geometry):
            #                       [mapping(geome)] untuk menerimakan data dictionary dari geojson
            #                       jika crop tidak dibuka maka akan terjadi setiap transversal akan hasilkan table 2d yang sebesar indonesia
            #                       filled = false akan return masked array (T, F, N)
            #                       all_touched=False adalah "Center Point Method" yang berarti pada 100*100 m raster letak
            #                       didalam polygon maka baru pixel tsb akan terhitung.
            arr, tr = rio_mask(src, [mapping(geome)], crop=True, filled=False, all_touched=False)
            # arr 3d (Bands, Rows, Columns)
            # tr Affine Transform

            a = arr[0]
            # contoh arr = array([
                        #     [  [0] bands pertama
                        #         [120.5,  85.0, -99999.0],
                        #         [200.0, 150.5, -99999.0]
                        #     ]
                        # ])
            # process masked array dan naikan float32 jadi float64
            data = np.ma.getdata(a).astype("float64")

            # Kecualikan piksel di luar masker, NaN, nilai negatif, dan nodata
            valid = ~np.ma.getmaskarray(a) & np.isfinite(data) & (data >= 0)
            if nod is not None:
                valid &= (data != nod)

            #luas asli 1 pixel (km2), dihitung dari resolusi raster
            rx, ry = src.res
            if src.crs.is_geographic:
                lat = geome.centroid.y
                px_km2 = (rx * 111320 * np.cos(np.radians(lat))) * (ry * 110574) / 1e6
            else:
                px_km2 = rx * ry / 1e6

            pop = float(data[valid].sum())
            n_px = int(valid.sum())
            # n_px karena true = 1 maka n_px = 1 bisa = 100*100 yaitu 0.01 km^2


            if pop > 0:
                # r row c column ambil yang valid atau yang ada orang 
                r, c = np.nonzero(valid)
                # Wk
                weights = data[r, c]
                # Batch mapping ke real geographic coordinate system
                xs, ys = rasterio.transform.xy(tr, r, c, offset="center")
                # Xpw, Ypw = Sigma(n,k=1) Wk * xs/ys / Sigma(n,k=1)Wk
                pw_lon = float(np.average(np.asarray(xs), weights=weights))
                pw_lat = float(np.average(np.asarray(ys), weights=weights))
            else:
                pw_lon = pw_lat = np.nan

            rows.append({
                "area_id": str(areaid),
                "P_i": round(pop, 2),
                "n_valid_px": n_px,
                "px_km2" : px_km2,
                "pw_lon": pw_lon,
                "pw_lat": pw_lat,
            })

    return pd.DataFrame(rows)



def visualize_population(feat: gpd.GeoDataFrame):
    fig, ax = plt.subplots(figsize=(10, 10), dpi=200)
    feat.plot(
        ax=ax,
        column="pop_density_per_km2",
        cmap="YlOrRd",
        scheme="quantiles",
        k=5,
        edgecolor="#374151",
        linewidth=0.6,
        legend=True,
        legend_kwds={"title": "Population Density (people/km²)", "loc": "lower left"},
    )

    valid_pts = feat.dropna(subset=["pw_lon", "pw_lat"])
    for _, r in valid_pts.iterrows():
        ax.plot([r["cen_lon"], r["pw_lon"]], [r["cen_lat"], r["pw_lat"]],
                color="#111827", linewidth=0.6, alpha=0.6)
    ax.scatter(valid_pts["cen_lon"], valid_pts["cen_lat"], s=10, c="#6b7280", label="Geometric Centroid", zorder=4)
    ax.scatter(valid_pts["pw_lon"], valid_pts["pw_lat"], s=14, c="#dc2626", label="Pop-Weighted Center", zorder=5)

    ax.legend(loc="upper right", frameon=True)
    ax.set_title("Population Density & Centroid Shift (WorldPop 100m)", fontsize=13, pad=12)
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(OUT_PNG, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Success png file saving: {OUT_PNG}")

    tooltip_cols = [c for c in ["NAMOBJ", "WADMKC", "WADMKK", "P_i", "pop_density_per_km2", "n_valid_px"] if c in feat.columns]
    m = feat.explore(
        column="pop_density_per_km2",
        cmap="YlOrRd",
        scheme="quantiles",
        k=5,
        tooltip=tooltip_cols,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        style_kwds={"color": "#374151", "weight": 0.9, "fillOpacity": 0.65},
        legend=True,
        legend_kwds={"caption": "Population Density (people/km²)"},
    )

    for _, r in valid_pts.iterrows():
        folium.PolyLine(
            [[r["cen_lat"], r["cen_lon"]], [r["pw_lat"], r["pw_lon"]]],
            color="#111827", weight=1.2, dash_array="3, 3"
        ).add_to(m)
        folium.CircleMarker(
            [r["pw_lat"], r["pw_lon"]], radius=4, color="#dc2626", fill=True, fill_opacity=0.9,
            # 这里也改为 NAMOBJ
            tooltip=f"{r.get('NAMOBJ', r['area_id'])} | Pop: {r['P_i']:,.0f}"
        ).add_to(m)

    m.save(str(OUT_HTML))
    print(f"Success html file saving: {OUT_HTML}")



def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    kel = gpd.read_file(BOUNDARY_PATH).to_crs(GEO_CRS)
    kel = kel[kel["KDEPUM"].notna() & (kel["KDEPUM"].astype(str).str.strip() != "")].copy()
    kel["area_id"] = kel["KDEPUM"].astype(str).str.strip()
    if kel["area_id"].duplicated().any():
        kel = kel.dissolve(by="area_id", aggfunc="first").reset_index()
    if "area_km2" not in kel.columns:
        kel["area_km2"] = (kel.to_crs(METRIC_CRS).geometry.area / 1e6).round(4)

    cen = kel.to_crs(METRIC_CRS).geometry.centroid.to_crs(GEO_CRS)
    kel["cen_lon"], kel["cen_lat"] = cen.x.values, cen.y.values

    df_pop = extract_population(kel, WORLDPOP_PATH)
    feat = kel.merge(df_pop, on="area_id", how="left")

    feat["pop_density_per_km2"] = (feat["P_i"] / feat["area_km2"]).round(2)
    feat["effective_area_km2"] = (feat["n_valid_px"] * feat["px_km2"]).round(4)
    feat["effective_pop_density"] = np.where(
        feat["effective_area_km2"] > 0,
        (feat["P_i"] / feat["effective_area_km2"]).round(2),
        0.0
    )

    print("-" * 55)
    print(f"Process pixels: {len(feat)} | ΣP_i: {feat['P_i'].sum():,.0f}")
    print(f"zero populations area: {(feat['P_i'] <= 0).sum()} | median : {feat['pop_density_per_km2'].median():,.1f} 人/km²")
    print("-" * 55)

    export_cols = [
        "area_id", "P_i", "n_valid_px", "area_km2", "effective_area_km2",
        "pop_density_per_km2", "effective_pop_density",
        "cen_lon", "cen_lat", "pw_lon", "pw_lat"
    ]
    feat[export_cols].to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    feat.to_file(OUT_GPKG, layer="population", driver="GPKG")
    print(f"Data Exported:\n  CSV : {OUT_CSV}\n  GPKG: {OUT_GPKG}")

    visualize_population(feat)


if __name__ == "__main__":
    main()
