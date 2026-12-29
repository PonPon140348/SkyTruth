import os
from pathlib import Path
import streamlit as st
import folium
from streamlit_folium import st_folium
from dotenv import load_dotenv

from sensors import fetch_environment
from ai_engine import (
    analyze_sky,
    analyze_naive_vision,
    check_ai_hallucination,
    SkyTruthVerdict,
    NaiveVisionGuess,
)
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
        "blurb": "Dry-season white veil: harmless morning mist or toxic PM2.5 smog?",
        "snapshot": {
            "latitude": 13.7563,
            "longitude": 100.5018,
            "observed_at": "Crisis Snapshot — Peak Dry-Season Haze Event",
            "temperature_c": 27.2,
            "relative_humidity_pct": 68,
            "dew_point_c": 20.8,
            "dew_point_depression_c": 6.4,
            "visibility_km": 3.2,
            "cloud_cover_pct": 25,
            "wind_speed_kmh": 4.2,
            "weather_code": 45,
            "pm2_5": 88.4,
            "pm10": 112.0,
            "us_aqi": 168,
            "signal_hint": "likely_dry_haze_pm25",
        },
    },
    "hokkaido": {
        "button": "❄️ Hokkaido Winter Anomaly",
        "name": "Sapporo, Hokkaido, Japan",
        "lat": 43.0618,
        "lon": 141.3545,
        "image_stem": "hokkaido_winter",
        "blurb": "Near-freezing mist with high wind chill & hidden black-ice conditions.",
        "snapshot": {
            "latitude": 43.0618,
            "longitude": 141.3545,
            "observed_at": "Crisis Snapshot — La Niña Freezing Mist & Black Ice",
            "temperature_c": -1.8,
            "relative_humidity_pct": 94,
            "dew_point_c": -2.6,
            "dew_point_depression_c": 0.8,
            "visibility_km": 1.5,
            "cloud_cover_pct": 92,
            "wind_speed_kmh": 34.5,
            "weather_code": 73,
            "pm2_5": 9.2,
            "pm10": 14.0,
            "us_aqi": 38,
            "signal_hint": "likely_natural_fog",
        },
    },
    "hiroshima": {
        "button": "🌤️ Hiroshima Local Sky Check",
        "name": "Hiroshima, Japan",
        "lat": 34.3853,
        "lon": 132.4553,
        "image_stem": "hiroshima_sky",
        "blurb": "Morning basin thermal inversion trapping mixed fog and fine particulates.",
        "snapshot": {
            "latitude": 34.3853,
            "longitude": 132.4553,
            "observed_at": "Crisis Snapshot — Winter Basin Inversion (Mixed Fog + PM2.5)",
            "temperature_c": 5.4,
            "relative_humidity_pct": 89,
            "dew_point_c": 3.7,
            "dew_point_depression_c": 1.7,
            "visibility_km": 4.0,
            "cloud_cover_pct": 60,
            "wind_speed_kmh": 3.1,
            "weather_code": 45,
            "pm2_5": 48.6,
            "pm10": 62.0,
            "us_aqi": 133,
            "signal_hint": "mixed_fog_and_pm25",
        },
    },
}


def normalize_coords(lat: float, lon: float) -> tuple[float, float]:
    """Clamp latitude to [-90, 90] and wrap longitude into [-180, 180]."""
    clean_lat = round(max(-90.0, min(90.0, float(lat))), 4)
    clean_lon = round(((float(lon) + 180.0) % 360.0) - 180.0, 4)
    return clean_lat, clean_lon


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
    data_source_label: str,
    telemetry: dict,
    verdict: SkyTruthVerdict,
    optical_metrics: dict | None,
    naive_guess: NaiveVisionGuess | None = None,
    hallucination: dict | None = None,
) -> str:
    actions_md = "\n".join(f"- {a}" for a in verdict.immediate_actions)

    battle_section = ""
    if naive_guess and hallucination:
        battle_section = (
            f"\n## AI Hallucination Battle (Vision-Only vs. SkyTruth)\n"
            f"- **Battle Result:** {hallucination['severity']} — {hallucination['summary']}\n"
            f"- **Naive Vision-Only Guess:** {naive_guess.guess_headline} "
            f"({naive_guess.perceived_condition} | Risk: {naive_guess.perceived_risk})\n"
            f"- **Naive Reasoning:** {naive_guess.visual_reasoning}\n"
        )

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
        f"**Data Mode:** {data_source_label}  \n"
        f"**Verdict:** {verdict.headline}  \n"
        f"**Category:** {verdict.verdict_category} | **Risk Level:** {verdict.risk_level}  \n"
        f"**Coordinates:** {telemetry['latitude']}, {telemetry['longitude']} | "
        f"**Observed:** {telemetry.get('observed_at')}\n"
        f"{battle_section}\n"
        f"## Atmospheric Telemetry\n"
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
        f"- **Regional Advisory:** {verdict.local_advisory}\n\n"
        f"## Immediate Actions\n{actions_md}\n"
    )


def run_scan(
    location_name: str,
    lat: float,
    lon: float,
    image_bytes: bytes | None,
    image_mime: str,
    use_web_grounding: bool,
    run_battle: bool,
    snapshot_telemetry: dict | None = None,
):
    api_key = get_api_key()
    if not api_key:
        st.error("GEMINI_API_KEY is missing. Add it to your local .env or Streamlit App Secrets.")
        return

    with st.spinner(f"Running SkyTruth physics scan for {location_name}..."):
        if snapshot_telemetry is not None:
            telemetry = snapshot_telemetry
            data_source_label = "🧪 Crisis Case-Study Snapshot"
            effective_grounding = False
        else:
            try:
                telemetry = fetch_environment(lat, lon)
                data_source_label = "📡 Live Open-Meteo Telemetry"
                effective_grounding = use_web_grounding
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

        naive_guess = None
        if run_battle and image_bytes:
            try:
                naive_guess = analyze_naive_vision(
                    image_bytes=image_bytes,
                    image_mime_type=image_mime,
                    api_key=api_key,
                )
            except Exception as e:
                st.warning(f"Naive Vision-Only battle check skipped: {e}")

        try:
            verdict = analyze_sky(
                location_name=location_name,
                sensor_data=telemetry,
                image_bytes=image_bytes,
                image_mime_type=image_mime,
                use_web_grounding=effective_grounding,
                api_key=api_key,
            )
        except Exception as e:
            st.error(f"Gemini analysis failed (try again in a moment): {e}")
            return

        hallucination = (
            check_ai_hallucination(naive_guess, verdict)
            if naive_guess is not None
            else None
        )

        st.session_state.result = {
            "location_name": location_name,
            "data_source_label": data_source_label,
            "telemetry": telemetry,
            "verdict": verdict,
            "naive_guess": naive_guess,
            "hallucination": hallucination,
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
if "active_preset_key" not in st.session_state:
    st.session_state.active_preset_key = None
if "preset_image" not in st.session_state:
    st.session_state.preset_image = None
if "preset_mime" not in st.session_state:
    st.session_state.preset_mime = "image/jpeg"
if "last_map_click" not in st.session_state:
    st.session_state.last_map_click = None
if "result" not in st.session_state:
    st.session_state.result = None


# --- Header ---
st.title("🛰️ SkyTruth — AI Hallucination & Environmental Blind-Spot Radar")
st.caption(
    "Vision-only AI gets fooled by white haze. SkyTruth pits blind vision against real atmospheric physics "
    "(Dew-Point Depression T − Td + PM2.5 telemetry) to catch dangerous optical illusions."
)

# --- Demo Controls + 3 One-Click Judge Presets ---
mode_col, battle_col = st.columns([1.4, 1])
with mode_col:
    data_mode = st.radio(
        "Sensor Data Mode for Presets",
        options=["📡 Live Open-Meteo Now", "🧪 Crisis Case-Study Snapshot (Guaranteed Demo)"],
        horizontal=True,
        help="Switch to Crisis Snapshot to test severe haze/inversion physics even if today's weather is clear.",
    )
with battle_col:
    st.markdown("&nbsp;", unsafe_allow_html=True)
    enable_battle = st.checkbox(
        "⚔️ Run Naive Vision-Only AI vs. SkyTruth Battle",
        value=True,
        help="Runs a blind vision-only Gemini check alongside SkyTruth to catch AI hallucinations live.",
    )

use_snapshot_mode = data_mode.startswith("🧪")

st.markdown("#### ⚡ Quick Judge Demos (One-Click Scan)")
p_cols = st.columns(3)
for col, (key, preset) in zip(p_cols, PRESETS.items()):
    with col:
        if st.button(preset["button"], use_container_width=True, help=preset["blurb"]):
            img_bytes, img_mime = load_preset_image(preset["image_stem"])
            st.session_state.lat = preset["lat"]
            st.session_state.lon = preset["lon"]
            st.session_state.location_name = preset["name"]
            st.session_state.active_preset_key = key
            st.session_state.preset_image = img_bytes
            st.session_state.preset_mime = img_mime
            run_scan(
                location_name=preset["name"],
                lat=preset["lat"],
                lon=preset["lon"],
                image_bytes=img_bytes,
                image_mime=img_mime,
                use_web_grounding=True,
                run_battle=enable_battle,
                snapshot_telemetry=preset["snapshot"] if use_snapshot_mode else None,
            )

st.divider()

# --- Main Input Area: Map Pin + Sky Photo Upload ---
left_col, right_col = st.columns([1.25, 1], gap="large")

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
            st.session_state.active_preset_key = None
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
    st.subheader("2. Upload a Sky Photo (For Vision Battle)")
    uploaded = st.file_uploader(
        "Snap or drop a hazy/cloudy sky photo to test whether Vision-Only AI gets fooled",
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
        st.info("Attach a sky photo (or click a Preset above) to unlock the Naive Vision AI vs. SkyTruth Hallucination Battle.")

    use_grounding = st.checkbox("Enable Live Web Grounding (Regional Advisories)", value=True)

    if st.button("🔍 Run SkyTruth Scan", type="primary", use_container_width=True):
        clean_name = loc_input.strip() or f"Location ({lat_input:.4f}, {lon_input:.4f})"
        st.session_state.lat = lat_input
        st.session_state.lon = lon_input
        st.session_state.location_name = clean_name
        preset_snap = (
            PRESETS[st.session_state.active_preset_key]["snapshot"]
            if (use_snapshot_mode and st.session_state.active_preset_key in PRESETS)
            else None
        )
        run_scan(
            location_name=clean_name,
            lat=lat_input,
            lon=lon_input,
            image_bytes=active_image_bytes,
            image_mime=active_image_mime,
            use_web_grounding=use_grounding,
            run_battle=enable_battle,
            snapshot_telemetry=preset_snap,
        )

# --- Results Dashboard ---
if st.session_state.result:
    res = st.session_state.result
    t = res["telemetry"]
    v: SkyTruthVerdict = res["verdict"]
    naive: NaiveVisionGuess | None = res["naive_guess"]
    hallucination: dict | None = res["hallucination"]
    opt = res["optical_metrics"]
    comp_png = res["comparison_png"]

    st.divider()
    st.subheader(f"📡 Blind-Spot Verdict: {res['location_name']}")
    st.caption(f"Source: {res['data_source_label']}  |  Observed: {t.get('observed_at', '—')}")

    # --- AI Hallucination Battle Arena ---
    if naive and hallucination:
        if hallucination["caught"]:
            st.error(
                f"🚨 **AI HALLUCINATION CAUGHT — {hallucination['severity']}**\n\n"
                f"{hallucination['summary']}"
            )
        else:
            st.info(
                f"✅ **PHYSICS CROSS-CHECK — {hallucination['severity']}**\n\n"
                f"{hallucination['summary']}"
            )

        b_left, b_right = st.columns(2, gap="medium")
        with b_left:
            with st.container(border=True):
                st.markdown("#### 🤖 Naive Vision-Only AI (No Sensors)")
                st.markdown(f"**Guess:** {naive.guess_headline}")
                st.markdown(
                    f"**Category:** `{naive.perceived_condition}`  |  "
                    f"**Guessed Risk:** `{naive.perceived_risk}`"
                )
                st.write(naive.visual_reasoning)
        with b_right:
            with st.container(border=True):
                st.markdown("#### 🛰️ SkyTruth (Physics + Sensors)")
                st.markdown(f"**Verdict:** {v.headline}")
                st.markdown(
                    f"**Category:** `{v.verdict_category}`  |  "
                    f"**Verified Risk:** `{v.risk_level}`"
                )
                st.write(v.what_sensors_detect)
    else:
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

    # Optical Illusion Verdict Card
    eye_col, sensor_col = st.columns(2, gap="medium")
    with eye_col:
        with st.container(border=True):
            st.markdown("#### 👁️ What Your Eyes See")
            st.write(v.what_eyes_see)
    with sensor_col:
        with st.container(border=True):
            st.markdown("#### 🎯 The Hidden Blind Spot")
            st.write(v.blind_spot_explanation)
            st.markdown(f"**🌐 Regional Advisory:** {v.local_advisory}")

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
    report_md = build_markdown_report(
        res["location_name"], res["data_source_label"], t, v, opt, naive, hallucination
    )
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
    st.markdown("**4-Stage Physics-Grounded Pipeline vs. Blind Vision AI:**")
    st.code(
        "[1. Interactive Map Pin + Sky Photo]\n"
        "       ├──► [Blind Track] Naive Vision-Only Gemini (No Sensors) ──► Often guesses 'Morning Fog'\n"
        "       ▼\n"
        "[2. Open-Meteo Live Weather & Air Quality APIs] ──► Temp, Dew Point (T − Td), RH, PM2.5, AQI\n"
        "       ▼\n"
        "[3. Pillow Optical Scan + Gemini Vision & Web Grounding] ──► Pixel Haze Index + Advisories\n"
        "       ▼\n"
        "[4. Strict Pydantic Schema + Hallucination Detector] ──► Side-by-Side Battle Card & .md Export",
        language="text",
    )
    st.markdown(
        "**Why Not Vision-Only AI?**  \n"
        "White haze in a photograph looks identical whether it is harmless natural morning fog or "
        "hazardous PM2.5 pollution. SkyTruth proves this live by running a blind Vision-Only check "
        "against real atmospheric physics (**Dew-Point Depression T − Td**) and aerosol telemetry.\n\n"
        "**How I Built This & AI Disclosure:**  \n"
        "Built solo for **12 days of AI** using Python 3.12, Streamlit, Folium, Pillow, Pydantic, "
        "Open-Meteo APIs, and the Google GenAI SDK (`gemini-3.5-flash` with `gemini-3.5-flash-lite` fallback). "
        "AI coding assistance was used during development for scaffolding, debugging, and code review; "
        "all architecture decisions, API integrations, testing, and live deployment were verified directly by the developer."
    )