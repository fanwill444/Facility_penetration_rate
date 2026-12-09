from pathlib import Path
import geopandas as gpd
import pyogrio
import pprint
from shapely import force_2d


BASE_DIR = Path(__file__).resolve().parent
gdb_path = str(BASE_DIR / "Data" / "BATASWILAYAH_DESA_20260601.gdb" / "BATASWILAYAH_DESA_20260601.gdb")

info = pyogrio.read_info(gdb_path, layer="BATAS_DESAKEL_AR")
# pprint.pprint(info)
print(info["crs"])

gdf = pyogrio.read_dataframe(
    gdb_path,
    layer="BATAS_DESAKEL_AR",
    where="KDPPUM = '31' OR WADMPR IN ('DKI JAKARTA', 'DKI Jakarta', 'Jakarta')"
)
# Wilayah Administrasi Kabupaten/Kota WADMKK

# Jika gdf mendapatkan 0, maka akan coba menggunakan KDPKAB read
if len(gdf) == 0:
    print("KDPKAB / KDPPUM")
    gdf_jkt = pyogrio.read_dataframe(
        gdb_path,
        layer="BATAS_DESAKEL_AR",
        where="KDPKAB LIKE '31%' OR WADMPR LIKE '%JAKARTA%'",
    )
    # pprint.pprint(gdf_jkt)
    
    print("DKI Jakarta WADMKK:", gdf_jkt["WADMKK"].unique())
    print("DKI Jakarta KDPKAB:", gdf_jkt["KDPKAB"].unique())
    gdf = gdf_jkt[
            gdf_jkt["KDPKAB"]
            .astype(str)
            .str.replace(".", "", regex=False)
            .str.startswith("31")
    ].copy()
    # pprint.pprint(gdf)
    # pprint.pprint(gdf[["WADMKK", "KDPKAB"]])

include_kep_seribu = False
if not include_kep_seribu and "KDPKAB" in gdf.columns:
    gdf = gdf[
        ~gdf["KDPKAB"]
        .astype(str)
        .str.replace(".", "", regex=False)
        .str.startswith("3101")
    ].copy()

gdf = gdf.to_crs("EPSG:4326")
gdf["geometry"] = force_2d(gdf["geometry"]).make_valid()
gdf = gdf[
    ["NAMOBJ", "WADMKC", "WADMKK", "WADMPR", "KDEPUM", "LUASWH", "geometry"]
].copy()
gdf["geometry"] = gdf["geometry"].simplify(
    tolerance=0.00001, preserve_topology=True
)

# export
out_path = BASE_DIR / "Data" / "jakarta_barat_2026.geojson"
gdf.to_file(out_path, driver="GeoJSON", COORDINATE_PRECISION=6)
print(
    f"End {len(gdf)} Kelurahan, WADMKK :{gdf['WADMKK'].unique()}"
)

for col in gdf.columns:
    if col != "geometry":
        gdf[col] = gdf[col].astype(object)

print("Bounds:", gdf.total_bounds)

candidate_cols = ["NAMOBJ", "WADMKC", "KDEPUM", "area_km2"]
tooltip_cols = [c for c in candidate_cols if c in gdf.columns]

m = gdf.explore(
    column="WADMKC" if "WADMKC" in gdf.columns else None,
    tooltip=tooltip_cols,
    popup=True,
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
    style_kwds={
        "color": "#1f2937",
        "weight": 1.5,
        "fillOpacity": 0.45,
    },
    legend=True,
    legend_kwds={"caption": "Kecamatan"},
)
# export review
m.save(str(BASE_DIR / "Data" / "test_map.html"))

