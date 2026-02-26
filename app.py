"""
Terrain Slope Viewer
------------------------------------
Interactive 3D terrain + slope analysis tool.
Data: Copernicus DEM GLO-30 (30m resolution, 2021) via Google Earth Engine
Author: Your Team
"""

import streamlit as st
import ee
import numpy as np
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
import rasterio
from rasterio.io import MemoryFile
import requests
import json
import os
import math

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🏔️ Terrain Slope Viewer",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS  –  clean dark-card look
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stSidebar"] { background: #1a1d23; }
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
    .metric-card {
        background: #262730; border-radius: 12px;
        padding: 16px 20px; margin: 6px 0;
        border-left: 4px solid #4CAF50;
    }
    .metric-card.warn { border-left-color: #FF9800; }
    .metric-card.danger { border-left-color: #F44336; }
    .metric-label { font-size: 11px; color: #888; text-transform: uppercase; letter-spacing: 1px; }
    .metric-val   { font-size: 24px; font-weight: 700; color: #fff; }
    .metric-sub   { font-size: 12px; color: #aaa; margin-top: 2px; }
    .slope-legend { display: flex; gap: 8px; flex-wrap: wrap; margin: 8px 0; }
    .slope-chip {
        padding: 4px 10px; border-radius: 20px;
        font-size: 11px; font-weight: 600; color: #fff;
    }
    h1 { color: #fff !important; }
    .stTabs [data-baseweb="tab"] { font-size: 14px; }
    div[data-testid="stToolbar"] { display: none; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# GOOGLE EARTH ENGINE – AUTHENTICATION
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Connecting to Google Earth Engine…")
def initialize_gee():
    try:
        # Check secrets safely (file may not exist locally)
        has_secrets = False
        try:
            has_secrets = "gee" in st.secrets
        except Exception:
            pass

        if has_secrets:
            creds_dict = dict(st.secrets["gee"])
            if "json_key" in creds_dict:
                key_data = json.loads(creds_dict["json_key"])
                service_account = key_data["client_email"]
                credentials = ee.ServiceAccountCredentials(
                    service_account, key_data=json.dumps(key_data)
                )
            else:
                service_account = creds_dict["service_account"]
                private_key = creds_dict["private_key"].replace("\\n", "\n")
                credentials = ee.ServiceAccountCredentials(
                    service_account, key_data=private_key
                )
            ee.Initialize(credentials)
            return True, "service_account"

        # ── Local mode ────────────────────────────────────────────────────
        ee.Initialize(project="astute-tome-466818-t9")
        return True, "local"

    except Exception as e:
        return False, str(e)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS  –  geometry & unit conversion
# ─────────────────────────────────────────────────────────────────────────────
def buffer_to_degrees(buffer_m: float, lat: float):
    """Convert a metre buffer to ≈degree offsets (lat, lon)."""
    d_lat = buffer_m / 111_000
    d_lon = buffer_m / (111_000 * math.cos(math.radians(lat)))
    return d_lat, d_lon


def compute_slope(elevation: np.ndarray, cell_size_m: float) -> np.ndarray:
    """
    Rise-over-run slope in degrees from an elevation grid.
    Uses numpy.gradient (central differences).
    """
    dy, dx = np.gradient(elevation, cell_size_m, cell_size_m)
    slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
    return np.degrees(slope_rad)


def slope_class(deg: float) -> tuple[str, str]:
    """Return (label, hex-colour) for a slope value."""
    if deg < 3:   return "Flat (< 3°)",        "#2196F3"
    if deg < 8:   return "Gentle (3–8°)",       "#4CAF50"
    if deg < 15:  return "Moderate (8–15°)",    "#FFC107"
    if deg < 25:  return "Steep (15–25°)",      "#FF9800"
    if deg < 35:  return "Very Steep (25–35°)", "#F44336"
    return           "Cliff (> 35°)",           "#9C27B0"


# ─────────────────────────────────────────────────────────────────────────────
# DATA FETCHING  –  Copernicus DEM via GEE
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Fetching elevation from Copernicus DEM (GLO-30)…", ttl=3600)
def fetch_elevation(lat: float, lon: float, buffer_m: float) -> dict | None:
    """
    Downloads a small GeoTIFF from GEE for the requested bounding box,
    returns a dict with elevation array, bounds, and metadata.
    """
    d_lat, d_lon = buffer_to_degrees(buffer_m, lat)

    west  = lon - d_lon
    east  = lon + d_lon
    south = lat - d_lat
    north = lat + d_lat

    region = ee.Geometry.BBox(west, south, east, north)

    # Copernicus DEM GLO-30  –  30 m, near-global, 2021 acquisition
    dem = (
        ee.ImageCollection("COPERNICUS/DEM/GLO30")
        .select("DEM")
        .filterBounds(region)
        .mosaic()
        .clip(region)
    )

    # Adaptive scale: keep pixel count manageable (≤ 800×800)
    approx_pixels = (2 * buffer_m) / 30
    scale = 30 if approx_pixels <= 800 else int((2 * buffer_m) / 800)
    scale = max(scale, 30)  # never coarser than 30 m

    try:
        url = dem.getDownloadURL(
            {
                "scale": scale,
                "region": region,
                "format": "GEO_TIFF",
                "crs": "EPSG:4326",
            }
        )
    except Exception as e:
        st.error(f"GEE download URL error: {e}")
        return None

    try:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
    except Exception as e:
        st.error(f"Download failed: {e}")
        return None

    with MemoryFile(resp.content) as memfile:
        with memfile.open() as ds:
            elev = ds.read(1).astype("float32")
            bounds = ds.bounds
            transform = ds.transform

    # ── Clean background / nodata ────────────────────────────────────────
    bg = elev[0, 0]
    elev[np.abs(elev - bg) < 0.1] = np.nan
    elev[elev < -500] = np.nan   # ocean trenches / nodata flags

    # Cell size in metres (approximate)
    cell_size_m = scale

    # ── Slope ─────────────────────────────────────────────────────────────
    elev_filled = np.where(np.isnan(elev), np.nanmedian(elev), elev)
    slope = compute_slope(elev_filled, cell_size_m)
    slope[np.isnan(elev)] = np.nan

    # ── Grid in metres relative to centre ─────────────────────────────────
    rows, cols = elev.shape
    x_deg = np.linspace(bounds.left,  bounds.right, cols)
    y_deg = np.linspace(bounds.top,   bounds.bottom, rows)
    x_grid, y_grid = np.meshgrid(x_deg, y_deg)

    m_per_lon = 111_000 * math.cos(math.radians(lat))
    x_m = (x_grid - lon) * m_per_lon
    y_m = (y_grid - lat) * 111_000

    return {
        "elevation": elev,
        "slope":     slope,
        "x_m":       x_m,
        "y_m":       y_m,
        "x_deg":     x_grid,
        "y_deg":     y_grid,
        "bounds":    bounds,
        "scale_m":   scale,
        "center":    (lat, lon),
        "min_elev":  float(np.nanmin(elev)),
        "max_elev":  float(np.nanmax(elev)),
        "mean_elev": float(np.nanmean(elev)),
        "max_slope": float(np.nanmax(slope)),
        "mean_slope":float(np.nanmean(slope)),
        "rows":      rows,
        "cols":      cols,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY  –  3-D SURFACE
# ─────────────────────────────────────────────────────────────────────────────
def make_3d_figure(data: dict, color_by: str, z_scale: float, show_center: bool) -> go.Figure:
    elev  = data["elevation"]
    slope = data["slope"]
    x_m   = data["x_m"]
    y_m   = data["y_m"]

    # ── Colour configuration ─────────────────────────────────────────────
    if color_by == "Slope (°)":
        z_color   = slope
        colorscale = [
            [0.00, "#2196F3"],   # flat      – blue
            [0.10, "#4CAF50"],   # gentle    – green
            [0.30, "#FFC107"],   # moderate  – amber
            [0.55, "#FF9800"],   # steep     – orange
            [0.75, "#F44336"],   # very steep– red
            [1.00, "#9C27B0"],   # cliff     – purple
        ]
        cmin, cmax = 0, min(45, float(np.nanmax(slope)))
        colorbar_title = "Slope (°)"
    elif color_by == "Elevation (m)":
        z_color    = elev
        colorscale = "Earth"
        cmin, cmax = data["min_elev"], data["max_elev"]
        colorbar_title = "Elevation (m)"
    else:  # Hybrid
        # Drape slope coloring but keep elevation Z
        z_color    = slope
        colorscale = "RdYlGn_r"
        cmin, cmax = 0, 35
        colorbar_title = "Slope (°)"

    fig = go.Figure()

    # ── Terrain surface ───────────────────────────────────────────────────
    fig.add_trace(go.Surface(
        z=elev * z_scale,
        x=x_m,
        y=y_m,
        surfacecolor=z_color,
        colorscale=colorscale,
        cmin=cmin,
        cmax=cmax,
        colorbar=dict(
            title=dict(text=colorbar_title, side="right"),
            thickness=14,
            len=0.6,
            x=1.02,
        ),
        hovertemplate=(
            "<b>X:</b> %{x:.0f} m<br>"
            "<b>Y:</b> %{y:.0f} m<br>"
            "<b>Elevation:</b> %{z:.1f} m<br>"
            "<extra></extra>"
        ),
        name="Terrain",
    ))

    # ── Centre pin ────────────────────────────────────────────────────────
    if show_center:
        pin_z = (data["mean_elev"] + (data["max_elev"] - data["min_elev"]) * 0.15) * z_scale
        fig.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[pin_z],
            mode="markers+text",
            marker=dict(size=7, color="#FF4444", symbol="circle"),
            text=[f"  {data['center'][0]:.4f}°N, {data['center'][1]:.4f}°E"],
            textfont=dict(color="white", size=11),
            name="Centre",
        ))

    # ── Layout ────────────────────────────────────────────────────────────
    fig.update_layout(
        paper_bgcolor="#1a1d23",
        plot_bgcolor="#1a1d23",
        font=dict(color="#e0e0e0"),
        scene=dict(
            xaxis=dict(title="West ← → East (m)", backgroundcolor="#1a1d23",
                       gridcolor="#333", showbackground=True),
            yaxis=dict(title="South ← → North (m)", backgroundcolor="#1a1d23",
                       gridcolor="#333", showbackground=True),
            zaxis=dict(
                title="Elevation (m)" if z_scale == 1 else f"Elevation (×{z_scale:.1f})",
                backgroundcolor="#1a1d23", gridcolor="#333", showbackground=True,
                range=[
                    data["min_elev"] * z_scale - 5,
                    data["max_elev"] * z_scale + 5
                ],
            ),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=0.4),
            camera=dict(eye=dict(x=1.5, y=-1.5, z=0.9)),
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        legend=dict(
            bgcolor="rgba(30,30,40,0.8)",
            bordercolor="#444",
            borderwidth=1,
        ),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# FOLIUM  –  2-D SATELLITE BASE MAP
# ─────────────────────────────────────────────────────────────────────────────
def make_2d_map(data: dict, show_slope_overlay: bool) -> folium.Map:
    lat, lon = data["center"]

    m = folium.Map(
        location=[lat, lon],
        zoom_start=13,
        tiles=None,
    )

    # Satellite base
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="Google Satellite",
        name="Satellite",
        max_zoom=21,
    ).add_to(m)

    # Terrain overlay
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=p&x={x}&y={y}&z={z}",
        attr="Google Terrain",
        name="Terrain",
        max_zoom=21,
    ).add_to(m)

    # Bounds rectangle
    bounds = data["bounds"]
    folium.Rectangle(
        bounds=[[bounds.bottom, bounds.left], [bounds.top, bounds.right]],
        color="#00BCD4",
        fill=False,
        weight=2,
        dash_array="6 4",
        tooltip="Analysis area",
    ).add_to(m)

    # Centre marker
    folium.Marker(
        location=[lat, lon],
        tooltip=f"Centre: {lat:.5f}°N, {lon:.5f}°E",
        icon=folium.Icon(color="red", icon="crosshairs", prefix="fa"),
    ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


# ─────────────────────────────────────────────────────────────────────────────
# METRIC CARDS
# ─────────────────────────────────────────────────────────────────────────────
def metric_card(label: str, value: str, sub: str = "", level: str = "ok"):
    cls = {"ok": "", "warn": " warn", "danger": " danger"}[level]
    st.markdown(
        f"""<div class="metric-card{cls}">
            <div class="metric-label">{label}</div>
            <div class="metric-val">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>""",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# SLOPE HISTOGRAM
# ─────────────────────────────────────────────────────────────────────────────
def slope_histogram(slope: np.ndarray) -> go.Figure:
    flat   = slope[slope < 3]
    valid  = slope[~np.isnan(slope)]

    bins = [0, 3, 8, 15, 25, 35, 90]
    labels  = ["Flat\n<3°", "Gentle\n3–8°", "Moderate\n8–15°",
                "Steep\n15–25°", "Very Steep\n25–35°", "Cliff\n>35°"]
    colours = ["#2196F3", "#4CAF50", "#FFC107", "#FF9800", "#F44336", "#9C27B0"]

    counts = []
    for i in range(len(bins) - 1):
        mask = (slope >= bins[i]) & (slope < bins[i+1]) & (~np.isnan(slope))
        pct  = 100 * mask.sum() / len(valid) if len(valid) > 0 else 0
        counts.append(round(pct, 1))

    fig = go.Figure(go.Bar(
        x=labels,
        y=counts,
        marker_color=colours,
        text=[f"{v}%" for v in counts],
        textposition="outside",
        textfont=dict(color="#e0e0e0", size=11),
    ))
    fig.update_layout(
        paper_bgcolor="#1a1d23",
        plot_bgcolor="#262730",
        font=dict(color="#e0e0e0"),
        yaxis=dict(title="Area (%)", gridcolor="#333", range=[0, max(counts) + 12]),
        xaxis=dict(gridcolor="#333"),
        margin=dict(l=10, r=10, b=10, t=10),
        showlegend=False,
        height=280,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏔️ Terrain Slope Viewer by Atharva Pendse")
    st.markdown("*Copernicus DEM GLO-30 · 30 m resolution*")
    st.divider()

    st.markdown("### 📍 Location")
    lat = st.number_input("Latitude",  value=18.5204, format="%.5f",
                          min_value=-85.0, max_value=85.0,
                          help="Decimal degrees, positive = North")
    lon = st.number_input("Longitude", value=73.8567, format="%.5f",
                          min_value=-180.0, max_value=180.0,
                          help="Decimal degrees, positive = East")

    st.markdown("### 📐 Analysis Area")
    buffer_m = st.slider(
        "Buffer radius (m)", min_value=500, max_value=50_000,
        value=3000, step=500,
        help="Radius from centre point. Larger = slower download."
    )

    area_km2 = round(math.pi * (buffer_m / 1000) ** 2, 2)
    st.caption(f"≈ {area_km2} km² analysis area")

    st.markdown("### 🎨 Visualisation")
    color_by = st.selectbox(
        "Colour surface by",
        ["Slope (°)", "Elevation (m)", "Hybrid"],
        index=0,
    )
    z_scale = st.slider(
        "Vertical exaggeration", 1.0, 10.0, 2.0, 0.5,
        help="Amplify elevation differences for easier reading"
    )
    show_center = st.checkbox("Show centre pin", value=True)

    st.divider()
    fetch_btn = st.button("🚀 Fetch & Render", use_container_width=True, type="primary")

    st.divider()
    st.markdown("### 📌 Quick Presets")
    presets = {
        "Pune, India":        (18.5204,  73.8567, 3000),
        "Mt. Everest":        (27.9881,  86.9250, 8000),
        "Grand Canyon":       (36.0544, -112.1401, 10000),
        "Amalfi Coast":       (40.6340,  14.6027, 4000),
        "Swiss Alps (Bern)":  (46.8182,   8.2275, 15000),
    }
    for name, (p_lat, p_lon, p_buf) in presets.items():
        if st.button(name, use_container_width=True):
            st.session_state["preset"] = (p_lat, p_lon, p_buf)
            st.rerun()

# Apply preset if selected
if "preset" in st.session_state:
    lat, lon, buffer_m = st.session_state.pop("preset")
    fetch_btn = True   # auto-trigger fetch

# ─────────────────────────────────────────────────────────────────────────────
# MAIN PANEL
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("# 🏔️ Terrain Slope Viewer")

# ── GEE Init check ──────────────────────────────────────────────────────────
gee_ok, gee_msg = initialize_gee()
if not gee_ok:
    st.error(
        f"**Google Earth Engine not initialised.**\n\n"
        f"Run `earthengine authenticate` in your terminal, then restart the app.\n\n"
        f"*Error: {gee_msg}*"
    )
    st.stop()

st.success(f"✅ GEE connected ({gee_msg})", icon="🛰️")

# ─────────────────────────────────────────────────────────────────────────────
# FETCH DATA  on button press
# ─────────────────────────────────────────────────────────────────────────────
if fetch_btn:
    with st.spinner("Downloading Copernicus DEM from Google Earth Engine…"):
        data = fetch_elevation(lat, lon, buffer_m)

    if data is None:
        st.error("Failed to fetch data. Check your coordinates and GEE quota.")
        st.stop()

    st.session_state["terrain_data"] = data
    st.session_state["render_params"] = (color_by, z_scale, show_center)

# ─────────────────────────────────────────────────────────────────────────────
# RENDER (if data in session)
# ─────────────────────────────────────────────────────────────────────────────
if "terrain_data" in st.session_state:
    data = st.session_state["terrain_data"]
    _color_by, _z_scale, _show_center = st.session_state.get(
        "render_params", (color_by, z_scale, show_center)
    )

    # ── Top metric strip ─────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        metric_card("Min Elevation", f"{data['min_elev']:.0f} m")
    with c2:
        metric_card("Max Elevation", f"{data['max_elev']:.0f} m")
    with c3:
        metric_card("Relief", f"{data['max_elev']-data['min_elev']:.0f} m",
                    "max − min")
    with c4:
        lvl = "ok" if data["mean_slope"] < 8 else ("warn" if data["mean_slope"] < 20 else "danger")
        metric_card("Mean Slope", f"{data['mean_slope']:.1f}°", slope_class(data["mean_slope"])[0], lvl)
    with c5:
        lvl = "ok" if data["max_slope"] < 15 else ("warn" if data["max_slope"] < 30 else "danger")
        metric_card("Max Slope", f"{data['max_slope']:.1f}°", slope_class(data["max_slope"])[0], lvl)
    with c6:
        metric_card("Resolution", f"{data['scale_m']} m",
                    f"{data['rows']}×{data['cols']} px")

    st.markdown("")

    # ── Tabs ─────────────────────────────────────────────────────────────
    tab3d, tab2d, tabstats = st.tabs(["🌄 3D Terrain", "🗺️ Satellite Map", "📊 Slope Statistics"])

    with tab3d:
        st.info(
            "💡 **Controls:** Left-drag = rotate · Right-drag / scroll = zoom · "
            "Double-click = reset view · Hover for elevation values",
            icon="ℹ️",
        )
        # Re-render with current sidebar settings if they changed
        fig3d = make_3d_figure(data, color_by, z_scale, show_center)
        st.plotly_chart(fig3d, use_container_width=True, height=680)

        # Slope legend
        st.markdown('<div class="slope-legend">', unsafe_allow_html=True)
        for label, colour in [
            ("Flat < 3°", "#2196F3"), ("Gentle 3–8°", "#4CAF50"),
            ("Moderate 8–15°", "#FFC107"), ("Steep 15–25°", "#FF9800"),
            ("Very Steep 25–35°", "#F44336"), ("Cliff > 35°", "#9C27B0"),
        ]:
            st.markdown(
                f'<span class="slope-chip" style="background:{colour}">{label}</span>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with tab2d:
        st.info(
            "🛰️ Live Google Satellite imagery. The cyan dashed rectangle marks the "
            "DEM analysis area. Click the red pin for centre coordinates.",
            icon="🛰️",
        )
        m = make_2d_map(data, show_slope_overlay=False)
        st_folium(m, use_container_width=True, height=580, returned_objects=[])

    with tabstats:
        col_a, col_b = st.columns([1, 2])

        with col_a:
            st.markdown("#### Slope Class Breakdown")
            slope_valid = data["slope"][~np.isnan(data["slope"])]
            classes = [
                ("Flat (< 3°)",        "#2196F3", slope_valid[slope_valid < 3]),
                ("Gentle (3–8°)",      "#4CAF50", slope_valid[(slope_valid>=3)  & (slope_valid<8)]),
                ("Moderate (8–15°)",   "#FFC107", slope_valid[(slope_valid>=8)  & (slope_valid<15)]),
                ("Steep (15–25°)",     "#FF9800", slope_valid[(slope_valid>=15) & (slope_valid<25)]),
                ("Very Steep (25–35°)","#F44336", slope_valid[(slope_valid>=25) & (slope_valid<35)]),
                ("Cliff (> 35°)",      "#9C27B0", slope_valid[slope_valid>=35]),
            ]
            for label, colour, arr in classes:
                pct = 100 * len(arr) / len(slope_valid) if len(slope_valid) else 0
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:10px;margin:5px 0">'
                    f'<div style="width:14px;height:14px;border-radius:3px;background:{colour};flex-shrink:0"></div>'
                    f'<span style="flex:1;color:#ccc;font-size:13px">{label}</span>'
                    f'<span style="font-weight:700;color:#fff;font-size:14px">{pct:.1f}%</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)
            # Percentile table
            st.markdown("#### Percentile Summary")
            percs = [10, 25, 50, 75, 90, 95, 99]
            vals  = np.nanpercentile(data["slope"], percs)
            for p, v in zip(percs, vals):
                lbl, col = slope_class(v)
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;'
                    f'padding:4px 0;border-bottom:1px solid #333;">'
                    f'<span style="color:#888">P{p}</span>'
                    f'<span style="color:#fff;font-weight:600">{v:.1f}°</span>'
                    f'<span style="color:{col};font-size:11px">{lbl}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        with col_b:
            st.markdown("#### Slope Distribution")
            st.plotly_chart(slope_histogram(data["slope"]),
                           use_container_width=True)

            # Elevation profile along centre row
            st.markdown("#### Elevation Profile (East–West centre transect)")
            mid_row  = data["elevation"].shape[0] // 2
            elev_row = data["elevation"][mid_row, :]
            x_row    = data["x_m"][mid_row, :]

            fig_prof = go.Figure()
            fig_prof.add_trace(go.Scatter(
                x=x_row, y=elev_row,
                mode="lines",
                line=dict(color="#4CAF50", width=2),
                fill="tozeroy",
                fillcolor="rgba(76,175,80,0.15)",
                name="Elevation",
                hovertemplate="<b>%{x:.0f} m E/W</b><br>%{y:.1f} m elev<extra></extra>",
            ))
            fig_prof.update_layout(
                paper_bgcolor="#1a1d23",
                plot_bgcolor="#262730",
                font=dict(color="#e0e0e0"),
                xaxis=dict(title="Distance from centre (m)", gridcolor="#333"),
                yaxis=dict(title="Elevation (m)", gridcolor="#333"),
                margin=dict(l=10, r=10, b=10, t=10),
                height=260,
            )
            st.plotly_chart(fig_prof, use_container_width=True)

    # ── Point Query ──────────────────────────────────────────────────────
    with st.expander("🔍 Query a specific point"):
        pq_col1, pq_col2, pq_col3 = st.columns([2, 2, 1])
        pq_lat = pq_col1.number_input("Query Lat", value=lat, format="%.5f", key="pq_lat")
        pq_lon = pq_col2.number_input("Query Lon", value=lon, format="%.5f", key="pq_lon")
        pq_btn = pq_col3.button("Query", use_container_width=True)

        if pq_btn:
            # Find nearest grid pixel
            dists = np.sqrt(
                (data["y_deg"] - pq_lat) ** 2 + (data["x_deg"] - pq_lon) ** 2
            )
            r, c = np.unravel_index(np.nanargmin(dists), dists.shape)
            pq_elev  = data["elevation"][r, c]
            pq_slope = data["slope"][r, c]

            if np.isnan(pq_elev):
                st.warning("No data at that point (may be outside the DEM or water body).")
            else:
                sc_label, sc_colour = slope_class(pq_slope)
                st.markdown(
                    f"""
                    | Field | Value |
                    |-------|-------|
                    | 📍 Coordinates | {pq_lat:.5f}°N, {pq_lon:.5f}°E |
                    | ⛰️ Elevation | **{pq_elev:.1f} m** |
                    | 📐 Slope | **{pq_slope:.1f}°** |
                    | 🏷️ Class | <span style='color:{sc_colour}'>**{sc_label}**</span> |
                    """,
                    unsafe_allow_html=True,
                )

else:
    # ── Landing state ────────────────────────────────────────────────────
    st.markdown("""
    ### 👈 Enter coordinates in the sidebar, then hit **Fetch & Render**

    **What this tool does:**
    - Downloads 30-metre Copernicus DEM elevation data on the fly
    - Computes slope gradient for every pixel
    - Renders an interactive 3D terrain you can spin & zoom
    - Overlays results on a live satellite base map
    - Classifies slope into engineering-standard categories
    
    **Slope classification used:**

    | Class | Range | Typical use |
    |-------|-------|-------------|
    | 🔵 Flat | < 3° | Farming, roads |
    | 🟢 Gentle | 3–8° | Housing, agriculture |
    | 🟡 Moderate | 8–15° | Careful construction |
    | 🟠 Steep | 15–25° | Difficult construction, erosion risk |
    | 🔴 Very Steep | 25–35° | Landslide prone |
    | 🟣 Cliff | > 35° | Avoid entirely |

    > **Data source:** Copernicus DEM GLO-30 · 30 m global coverage · 2021 acquisition
    """)