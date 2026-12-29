import os
from pathlib import Path
import streamlit as st
import folium
from streamlit_folium import st_folium
from dotenv import load_dotenv

from sensors import fetch_environment
from ai_engine import analyze_sky, SkyTruthVerdict
from image_utils import analyze_sky_image, create_haze_comparison

load_dotenv()

st.set_page_config(
    page_title="SkyTruth — Environmental Blind-Spot Radar",
    page_icon="🛰️",
    layout="wide",
)

ASSETS_DIR = Path(__file__).parent / "assets"
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap

PRESETS = {
    "bangkok": {
        "button": "🌫️ Bangkok Haze: Fog or PM2.5?",
        "name": "Bangkok, Thailand",
        "lat": 13.7563,
        "lon": 100.5018,
        "image_stem": "bangkok_haze",
        "blurb": "Cross-checks tropical morning haze against Dew-Point Depression and PM2.5.",
    },
    "hokkaido": {
        "button": "❄️ Hokkaido Winter Anomaly",
        "name": "Sapporo, Hokkaido, Japan",
        "lat": 43.0618,
        "lon": 141.3545,
        "image_stem": "hokkaido_winter",
        "blurb": "Checks live winter temperature, humidity, and regional La Niña advisories.",
    },
    "hiroshima": {
        "button": "🌤️ Hiroshima Local Sky Check",
        "name": "Hiroshima, Japan",
        "lat": 34.3853,
        "lon": 132.4553,
        "image_stem": "hiroshima_sky",
        "blurb": "Live atmospheric & aerosol baseline scan over Hiroshima.",
    },
}


def get_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        try:
            key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            key = None
    return key


def load_preset_image(stem: str) -> tuple[bytes | None, str]:
    """Find preset image regardless of jpg/jpeg/png/webp extension."""
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    for ext, mime in mime_map.items():
        path = ASSETS_DIR / f"{stem}{ext}"
        if path.exists():
            return path.read_bytes(), mime
    return None, "image/jpeg"


def build_markdown_report(
    location_name: str,
    telemetry: dict,
    verdict: SkyTruthVerdict,
    optical_metrics: dict | None,
) -> str:
    actions_md = "\n".join(f"- {a}" for a in verdict.immediate_actions)
    optical_section = ""
    if optical_metrics:
        optical_section = (
            f"\n## Optical Scan (Pillow)\n"
            f"- **Optical Haze Index:** {optical_metrics['optical_haze_index']}/100 ({optical_metrics['haze_label']})\n"
            f"- **Contrast Std:** {optical_metrics['contrast_std']} | "
            f"**Saturation:** {optical_metrics['saturation_pct']}% | "
            f"**Tint:** {optical_metrics['color_cast']}\n"
        )

    return (
        f"# SkyTruth Blind-Spot Briefing — {location_name}\n\n"
        f"**Verdict:** {verdict.headline}  \n"
        f"**Category:** {verdict.verdict_category} | **Risk Level:** {verdict.risk_level}  \n"
        f"**Coordinates:** {telemetry['latitude']}, {telemetry['longitude']} | "
        f"**Observed:** {telemetry.get('observed_at')}\n\n"
        f"## Live Open-Meteo Telemetry\n"
        f"- **Temperature:** {telemetry.get('temperature_c')} °C\n"
        f"- **Dew Point:** {telemetry.get('dew_point_c')} °C\n"
        f"- **Dew-Point Depression (T - Td):** {telemetry.get('dew_point_depression_c')} °C\n"
        f"- **Relative Humidity:** {telemetry.get('relative_humidity_pct')} %\n"
        f"- **PM2.5:** {telemetry.get('pm2_5')} µg/m³ | **US AQI:** {telemetry.get('us_aqi')}\n"
        f"{optical_section}\n"
        f"## Optical Illusion Breakdown\n"
        f"- **What Your Eyes See:** {verdict.what_eyes_see}\n"
        f"- **What Sensors Detect:** {verdict.what_sensors_detect}\n"
        f"- **The Blind Spot:** {verdict.blind_spot_explanation}\n"
        f"- **Regional Advisory (Web Grounding):** {verdict.local_advisory}\n\n"
        f"## Immediate Actions\n{actions_md}\n"
    )


def run_scan(
    location_name: str,
    lat: float,
    lon: float,
    image_bytes: bytes | None,
    image_mime: str,
    use_web_grounding: bool,
):
    api_key = get_api_key()
    if not api_key:
        st.error("GEMINI_API_KEY is missing. Add it to your local .env or Streamlit App Secrets.")
        return

    with st.spinner(f"Scanning live sensors and atmospheric blind spots for {location_name}..."):
        try:
            telemetry = fetch_environment(lat, lon)
        except Exception as e:
            st.error(f"Could not fetch Open-Meteo live telemetry: {e}")
            return

        optical_metrics = None
        comparison_png = None
        if image_bytes:
            try:
                optical_metrics = analyze_sky_image(image_bytes)
                comparison_png = create_haze_comparison(image_bytes, optical_metrics)
            except Exception as e:
                st.warning(f"Image optical scan skipped due to image format error: {e}")

        try:
            verdict = analyze_sky(
                location_name=location_name,
                sensor_data=telemetry,
                image_bytes=image_bytes,
                image_mime_type=image_mime,
                use_web_grounding=use_web_grounding,
                api_key=api_key,
            )
        except Exception as e:
            st.error(f"Gemini analysis failed (try again in a moment): {e}")
            return

        st.session_state.result = {
            "location_name": location_name,
            "telemetry": telemetry,
            "verdict": verdict,
            "optical_metrics": optical_metrics,
            "comparison_png": comparison_png,
        }


# --- Session State Defaults ---
if "lat" not in st.session_state:
    st.session_state.lat = 13.7563
if "lon" not in st.session_state:
    st.session_state.lon = 100.5018
if "location_name" not in st.session_state:
    st.session_state.location_name = "Bangkok, Thailand"
if "preset_image" not in st.session_state:
    st.session_state.preset_image = None
if "preset_mime" not in st.session_state:
    st.session_state.preset_mime = "image/jpeg"
if "last_map_click" not in st.session_state:
    st.session_state.last_map_click = None
if "result" not in st.session_state:
    st.session_state.result = None


# --- Header ---
st.title("🛰️ SkyTruth — Environmental Blind-Spot Radar")
st.caption(
    "Drop a pin or upload a sky photo. SkyTruth cross-checks what your eyes see against live "
    "Dew-Point Depression (T − Td), PM2.5 telemetry, and Gemini Vision + Web Grounding."
)

# --- 3 One-Click Judge Presets ---
st.markdown("#### ⚡ Quick Judge Demos (One-Click Live Scan)")
p_cols = st.columns(3)
for col, (key, preset) in zip(p_cols, PRESETS.items()):
    with col:
        if st.button(preset["button"], use_container_width=True, help=preset["blurb"]):
            img_bytes, img_mime = load_preset_image(preset["image_stem"])
            st.session_state.lat = preset["lat"]
            st.session_state.lon = preset["lon"]
            st.session_state.location_name = preset["name"]
            st.session_state.preset_image = img_bytes
            st.session_state.preset_mime = img_mime
            run_scan(
                location_name=preset["name"],
                lat=preset["lat"],
                lon=preset["lon"],
                image_bytes=img_bytes,
                image_mime=img_mime,
                use_web_grounding=True,
            )

st.divider()

# --- Main Input Area: Map Pin + Sky Photo Upload ---
left_col, right_col = st.columns([1.25, 1], gap="large")

def normalize_coords(lat: float, lon: float) -> tuple[float, float]:
    """Clamp latitude to [-90, 90] and wrap longitude into [-180, 180]."""
    clean_lat = round(max(-90.0, min(90.0, float(lat))), 4)
    clean_lon = round(((float(lon) + 180.0) % 360.0) - 180.0, 4)
    return clean_lat, clean_lon


with left_col:
    st.subheader("1. Drop a Map Pin Anywhere")
    st.session_state.lat, st.session_state.lon = normalize_coords(
        st.session_state.lat, st.session_state.lon
    )

    m = folium.Map(
        location=[st.session_state.lat, st.session_state.lon],
        zoom_start=6,
        tiles="OpenStreetMap",
    )
    folium.Marker(
        [st.session_state.lat, st.session_state.lon],
        tooltip=st.session_state.location_name,
        icon=folium.Icon(color="red", icon="cloud"),
    ).add_to(m)

    map_data = st_folium(m, height=320, width="100%", key="skytruth_map")
    if map_data and map_data.get("last_clicked"):
        c_lat, c_lon = normalize_coords(
            map_data["last_clicked"]["lat"],
            map_data["last_clicked"]["lng"],
        )
        if (c_lat, c_lon) != st.session_state.last_map_click:
            st.session_state.last_map_click = (c_lat, c_lon)
            st.session_state.lat = c_lat
            st.session_state.lon = c_lon
            st.session_state.location_name = f"Pinned Location ({c_lat}, {c_lon})"
            st.session_state.preset_image = None
            st.rerun()

    loc_input = st.text_input("Location Label", value=st.session_state.location_name)
    c1, c2 = st.columns(2)
    with c1:
        lat_input = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=float(st.session_state.lat),
            format="%.4f",
        )
    with c2:
        lon_input = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=float(st.session_state.lon),
            format="%.4f",
        )
        
with right_col:
    st.subheader("2. Upload a Sky Photo (Optional)")
    uploaded = st.file_uploader(
        "Snap or drop a hazy/cloudy sky photo to check for optical illusions",
        type=["jpg", "jpeg", "png", "webp"],
    )

    active_image_bytes = None
    active_image_mime = "image/jpeg"

    if uploaded is not None:
        if uploaded.size > MAX_IMAGE_BYTES:
            st.error("File is too large (max 10 MB). Please upload a smaller sky photo.")
        else:
            active_image_bytes = uploaded.getvalue()
            active_image_mime = uploaded.type or "image/jpeg"
            st.image(active_image_bytes, caption="Uploaded Sky Photo", use_container_width=True)
    elif st.session_state.preset_image is not None:
        active_image_bytes = st.session_state.preset_image
        active_image_mime = st.session_state.preset_mime
        st.image(active_image_bytes, caption="Loaded Preset Sky Photo", use_container_width=True)
    else:
        st.info("No photo attached—SkyTruth can still run a live sensor + web grounding scan, or attach a sky photo for full visual cross-checking.")

    use_grounding = st.checkbox("Enable Live Web Grounding (Regional Advisories)", value=True)

    if st.button("🔍 Run SkyTruth Scan", type="primary", use_container_width=True):
        clean_name = loc_input.strip() or f"Location ({lat_input:.4f}, {lon_input:.4f})"
        st.session_state.lat = lat_input
        st.session_state.lon = lon_input
        st.session_state.location_name = clean_name
        run_scan(
            location_name=clean_name,
            lat=lat_input,
            lon=lon_input,
            image_bytes=active_image_bytes,
            image_mime=active_image_mime,
            use_web_grounding=use_grounding,
        )

# --- Results Dashboard ---
if st.session_state.result:
    res = st.session_state.result
    t = res["telemetry"]
    v: SkyTruthVerdict = res["verdict"]
    opt = res["optical_metrics"]
    comp_png = res["comparison_png"]

    st.divider()
    st.subheader(f"📡 Blind-Spot Verdict: {res['location_name']}")

    # Risk Banner
    risk_lower = v.risk_level.lower()
    banner_text = f"**{v.headline}**  —  Category: `{v.verdict_category}`  |  Risk Level: **`{v.risk_level}`**"
    if "hazard" in risk_lower or "high" in risk_lower:
        st.error(banner_text)
    elif "moderate" in risk_lower:
        st.warning(banner_text)
    else:
        st.success(banner_text)

    # Live Sensor Metrics Strip
    m_cols = st.columns(5)
    m_cols[0].metric("Temperature", f"{t.get('temperature_c', '—')} °C")
    m_cols[1].metric("Dew Point", f"{t.get('dew_point_c', '—')} °C")
    m_cols[2].metric(
        "Dew-Point Dep. (T−Td)",
        f"{t.get('dew_point_depression_c', '—')} °C",
        help="<= 2.5°C favors natural fog; > 3.0°C with high PM2.5 signals dry haze.",
    )
    m_cols[3].metric("Humidity", f"{t.get('relative_humidity_pct', '—')}%")
    m_cols[4].metric(
        "PM2.5 / US AQI",
        f"{t.get('pm2_5', '—')} µg/m³",
        delta=f"AQI {t.get('us_aqi', '—')}",
        delta_color="off",
    )

    # Optical Illusion Verdict Card (Two-Sided Comparison)
    eye_col, sensor_col = st.columns(2, gap="medium")
    with eye_col:
        with st.container(border=True):
            st.markdown("#### 👁️ What Your Eyes See")
            st.write(v.what_eyes_see)
    with sensor_col:
        with st.container(border=True):
            st.markdown("#### 🔬 What the Sensors Detect")
            st.write(v.what_sensors_detect)

    # Blind Spot + Regional Advisory
    with st.container(border=True):
        st.markdown("#### 🎯 The Hidden Blind Spot")
        st.write(v.blind_spot_explanation)
        st.markdown(f"**🌐 Live Regional Advisory (Web Grounding):** {v.local_advisory}")

    # Immediate Actions
    st.markdown("#### ✅ Immediate Actions")
    act_cols = st.columns(len(v.immediate_actions) or 1)
    for col, action in zip(act_cols, v.immediate_actions):
        with col:
            st.info(action)

    # Pillow Optical Comparison Graphic
    if comp_png and opt:
        st.markdown("#### 🖼️ Optical Contrast Scan (Pillow)")
        st.image(comp_png, use_container_width=True)

    # Export Report Button
    report_md = build_markdown_report(res["location_name"], t, v, opt)
    safe_slug = "".join(c if c.isalnum() else "_" for c in res["location_name"].lower()).strip("_")
    st.download_button(
        label="⬇️ Download SkyTruth Briefing (.md)",
        data=report_md,
        file_name=f"skytruth_{safe_slug or 'briefing'}.md",
        mime="text/markdown",
    )

# --- Under the Hood & AI Disclosure ---
st.divider()
with st.expander("⚙️ Under the Hood & AI Disclosure (Architecture for Judges)"):
    st.markdown("**4-Stage Multi-Signal Pipeline:**")
    st.code(
        "[1. Interactive Map Pin + Sky Photo]\n"
        "                │\n"
        "                ▼\n"
        "[2. Open-Meteo Live Weather & Air Quality APIs]  ──► Temp, Dew Point (T − Td), RH, PM2.5, AQI\n"
        "                │\n"
        "                ▼\n"
        "[3. Pillow Optical Scan + Gemini Vision & Web Grounding]  ──► Pixel Haze Index + Regional Advisories\n"
        "                │\n"
        "                ▼\n"
        "[4. Strict Pydantic Schema (SkyTruthVerdict)]  ──► Structured Blind-Spot Briefing Card & .md Export",
        language="text",
    )
    st.markdown(
        "**Why Not Vision-Only AI?**  \n"
        "White haze in a photograph can look identical whether it is harmless natural morning fog or "
        "hazardous PM2.5 pollution. SkyTruth anchors Gemini Vision with real atmospheric physics "
        "(**Dew-Point Depression T − Td**) and live aerosol telemetry so it never guesses from pixels alone.\n\n"
        "**How I Built This & AI Disclosure:**  \n"
        "Built solo for **12 days of AI** using Python 3.12, Streamlit, Folium, Pillow, Pydantic, "
        "Open-Meteo APIs, and the Google GenAI SDK (`gemini-3.5-flash` with `gemini-3.5-flash-lite` fallback). "
        "AI coding assistance was used during development for scaffolding, debugging, and code review; "
        "all architecture decisions, API integrations, testing, and live deployment were verified directly by the developer."
    )