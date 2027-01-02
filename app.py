import hashlib
import json
import os
from pathlib import Path

import folium
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from streamlit_folium import st_folium

from ai_engine import (
    NaiveVisionGuess,
    SkyTruthVerdict,
    analyze_naive_vision,
    analyze_sky,
    check_ai_hallucination,
)
from forecast_lab import (
    build_48h_timeline_chart,
    build_physics_radar_chart,
    fetch_hourly_forecast,
    find_safe_window,
)
from image_utils import (
    analyze_sky_image,
    create_alert_card,
    create_haze_comparison,
)
from sensors import (
    calc_cigarette_equivalent,
    calc_dew_point_c,
    classify_optical_signal,
    detect_invisible_hazards,
    fetch_environment,
    normalize_coords,
)

load_dotenv()

st.set_page_config(
    page_title="SkyTruth v3 — Mission-Control Blind-Spot Radar",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"
BENCHMARK_PATH = BASE_DIR / "data" / "benchmark_results.json"
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB cap

# --- Mission-Control HUD Styling ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
    .hud-banner {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-left: 5px solid #38bdf8;
        border-radius: 12px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1rem;
    }
    .hud-kicker {
        color: #38bdf8;
        font-family: monospace;
        font-size: 0.78rem;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
    }
    .hud-title {
        color: #f8fafc;
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.15;
    }
    .hud-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .hazard-card {
        border-radius: 10px;
        padding: 0.85rem 1rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: rgba(17, 24, 39, 0.85);
        min-height: 124px;
    }
    .hazard-danger { border-color: rgba(239, 68, 68, 0.75); background: rgba(127, 29, 29, 0.26); }
    .hazard-caution { border-color: rgba(245, 158, 11, 0.75); background: rgba(120, 53, 15, 0.24); }
    .hazard-clear { border-color: rgba(34, 197, 94, 0.55); background: rgba(20, 83, 45, 0.20); }
    .hazard-na { border-color: rgba(100, 116, 139, 0.35); background: rgba(30, 41, 59, 0.40); }
    .hazard-badge {
        font-family: monospace;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        padding: 0.15rem 0.45rem;
        border-radius: 4px;
        display: inline-block;
        margin-bottom: 0.35rem;
    }
    .badge-danger { background: #ef4444; color: #ffffff; }
    .badge-caution { background: #f59e0b; color: #0f172a; }
    .badge-clear { background: #22c55e; color: #0f172a; }
    .badge-na { background: #475569; color: #e2e8f0; }
    .cig-callout {
        background: linear-gradient(90deg, rgba(127, 29, 29, 0.42), rgba(30, 41, 59, 0.85));
        border: 1px solid rgba(248, 113, 113, 0.55);
        border-radius: 10px;
        padding: 0.8rem 1.1rem;
        margin: 0.75rem 0 1rem 0;
        color: #fecaca;
        font-size: 0.96rem;
    }
    .safe-callout {
        background: linear-gradient(90deg, rgba(20, 83, 45, 0.45), rgba(15, 23, 42, 0.9));
        border: 1px solid rgba(34, 197, 94, 0.55);
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 1rem;
        color: #dcfce7;
    }
    div[data-testid="stMetric"] {
        background: rgba(17, 24, 39, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _enrich_snapshot(raw: dict) -> dict:
    """Ensure crisis snapshot dicts always include cigarette eq, optical hint, and 4-mode hazards."""
    t = dict(raw)
    t["cigarettes_per_day"] = calc_cigarette_equivalent(t.get("pm2_5"))
    t["signal_hint"] = classify_optical_signal(
        t.get("dew_point_depression_c"),
        t.get("pm2_5"),
        t.get("relative_humidity_pct"),
    )
    t["hazards"] = detect_invisible_hazards(t)
    return t


PRESETS = {
    "bangkok": {
        "button": "🌫️ Bangkok Haze (PM2.5 vs. Fog)",
        "name": "Bangkok, Thailand",
        "lat": 13.7563,
        "lon": 100.5018,
        "image_stem": "bangkok_haze",
        "blurb": "Dry-season white veil: harmless morning fog or toxic PM2.5 smog?",
        "snapshot": _enrich_snapshot(
            {
                "latitude": 13.7563,
                "longitude": 100.5018,
                "observed_at": "Crisis Snapshot — Peak Dry-Season PM2.5 Haze",
                "temperature_c": 27.2,
                "apparent_temperature_c": 29.8,
                "relative_humidity_pct": 68,
                "dew_point_c": 20.8,
                "dew_point_depression_c": 6.4,
                "precipitation_mm": 0.0,
                "visibility_km": 3.2,
                "cloud_cover_pct": 25,
                "wind_speed_kmh": 4.2,
                "weather_code": 45,
                "pm2_5": 88.4,
                "pm10": 112.0,
                "us_aqi": 168,
                "uv_index": 6.2,
                "wave_height_m": None,
                "wave_period_s": None,
                "swell_wave_height_m": None,
                "swell_wave_period_s": None,
            }
        ),
    },
    "okinawa": {
        "button": "🌊 Okinawa Calm Beach (Rip Swell)",
        "name": "Okinawa Coast, Japan",
        "lat": 26.2124,
        "lon": 127.6400,
        "image_stem": "okinawa_beach",
        "blurb": "Looks calm and sunny, but Marine API detects 12.5s rip-current swell + high UV.",
        "snapshot": _enrich_snapshot(
            {
                "latitude": 26.2124,
                "longitude": 127.6400,
                "observed_at": "Crisis Snapshot — Hidden Long-Period Rip Swell + Cloud UV",
                "temperature_c": 26.4,
                "apparent_temperature_c": 29.1,
                "relative_humidity_pct": 76,
                "dew_point_c": 21.8,
                "dew_point_depression_c": 4.6,
                "precipitation_mm": 0.0,
                "visibility_km": 14.5,
                "cloud_cover_pct": 68,
                "wind_speed_kmh": 14.2,
                "weather_code": 3,
                "pm2_5": 7.8,
                "pm10": 14.2,
                "us_aqi": 32,
                "uv_index": 8.9,
                "wave_height_m": 2.0,
                "wave_period_s": 11.4,
                "swell_wave_height_m": 1.6,
                "swell_wave_period_s": 12.5,
            }
        ),
    },
    "hokkaido": {
        "button": "🧊 Hokkaido Mist (Black Ice)",
        "name": "Sapporo, Hokkaido, Japan",
        "lat": 43.0618,
        "lon": 141.3545,
        "image_stem": "hokkaido_winter",
        "blurb": "Wet-looking roads near 0°C with severe wind chill & invisible black ice.",
        "snapshot": _enrich_snapshot(
            {
                "latitude": 43.0618,
                "longitude": 141.3545,
                "observed_at": "Crisis Snapshot — Freezing Mist & Black Ice Trap",
                "temperature_c": 0.4,
                "apparent_temperature_c": -7.8,
                "relative_humidity_pct": 94,
                "dew_point_c": -0.4,
                "dew_point_depression_c": 0.8,
                "precipitation_mm": 1.2,
                "visibility_km": 1.6,
                "cloud_cover_pct": 92,
                "wind_speed_kmh": 34.5,
                "weather_code": 73,
                "pm2_5": 8.6,
                "pm10": 13.5,
                "us_aqi": 36,
                "uv_index": 0.9,
                "wave_height_m": None,
                "wave_period_s": None,
                "swell_wave_height_m": None,
                "swell_wave_period_s": None,
            }
        ),
    },
    "hiroshima": {
        "button": "☀️ Hiroshima Basin (UV + Smog)",
        "name": "Hiroshima, Japan",
        "lat": 34.3853,
        "lon": 132.4553,
        "image_stem": "hiroshima_sky",
        "blurb": "Deceptively pleasant basin sky hiding elevated PM2.5 + extreme cloudy-day UV.",
        "snapshot": _enrich_snapshot(
            {
                "latitude": 34.3853,
                "longitude": 132.4553,
                "observed_at": "Crisis Snapshot — Humid Basin Smog & Extreme Cloudy UV",
                "temperature_c": 29.4,
                "apparent_temperature_c": 37.8,
                "relative_humidity_pct": 81,
                "dew_point_c": 25.8,
                "dew_point_depression_c": 3.6,
                "precipitation_mm": 0.0,
                "visibility_km": 4.8,
                "cloud_cover_pct": 64,
                "wind_speed_kmh": 3.1,
                "weather_code": 45,
                "pm2_5": 64.2,
                "pm10": 79.0,
                "us_aqi": 155,
                "uv_index": 9.2,
                "wave_height_m": 0.3,
                "wave_period_s": 4.2,
                "swell_wave_height_m": 0.2,
                "swell_wave_period_s": 4.6,
            }
        ),
    },
}


# --- Helpers & Quota-Shield Caches ---
def get_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        try:
            key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            key = None
    return key


def load_preset_image(stem: str) -> tuple[bytes | None, str]:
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


def _hash_bytes(data: bytes | None) -> str:
    if not data:
        return "no_image"
    return hashlib.sha256(data).hexdigest()[:16]


@st.cache_data(ttl=900, show_spinner=False)
def cached_fetch_environment(lat: float, lon: float) -> dict:
    return fetch_environment(lat, lon)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_fetch_hourly_forecast(lat: float, lon: float) -> tuple[list[dict], dict | None]:
    rows = fetch_hourly_forecast(lat, lon, hours=48)
    best = find_safe_window(rows, window_hours=3)
    return rows, best


@st.cache_data(ttl=43200, show_spinner=False)
def cached_naive_vision(image_hash: str, image_mime: str, _image_bytes: bytes, _api_key: str) -> dict:
    """Cache blind vision guesses by image hash so repeat judge clicks cost 0 API quota."""
    res = analyze_naive_vision(
        image_bytes=_image_bytes,
        image_mime_type=image_mime,
        api_key=_api_key,
    )
    return res.model_dump()


@st.cache_data(ttl=43200, show_spinner=False)
def cached_sky_analysis(
    location_name: str,
    sensor_json: str,
    image_hash: str,
    image_mime: str,
    use_web_grounding: bool,
    _image_bytes: bytes | None,
    _api_key: str,
) -> dict:
    """Cache SkyTruth verdicts by (location, telemetry, image_hash) to shield Free Tier quota."""
    sensor_data = json.loads(sensor_json)
    res = analyze_sky(
        location_name=location_name,
        sensor_data=sensor_data,
        image_bytes=_image_bytes,
        image_mime_type=image_mime,
        use_web_grounding=use_web_grounding,
        api_key=_api_key,
    )
    return res.model_dump()


def render_hazard_grid(hazards: dict):
    """Render the 4-Mode Invisible Hazard Radar as color-coded HUD cards."""
    status_meta = {
        "danger": ("hazard-danger", "badge-danger", "🔴 DANGER"),
        "caution": ("hazard-caution", "badge-caution", "🟡 CAUTION"),
        "clear": ("hazard-clear", "badge-clear", "🟢 CLEAR"),
        "na": ("hazard-na", "badge-na", "⚪ INLAND / N/A"),
    }
    cols = st.columns(4, gap="small")
    order = ["haze_pm25", "black_ice_chill", "uv_heat", "coastal_swell"]
    for col, key in zip(cols, order):
        h = hazards.get(key)
        if not h:
            continue
        card_cls, badge_cls, badge_txt = status_meta.get(h["status"], status_meta["na"])
        with col:
            st.markdown(
                f"""
                <div class="hazard-card {card_cls}">
                    <div class="hazard-badge {badge_cls}">{badge_txt}</div>
                    <div style="font-size:0.84rem;color:#94a3b8;font-weight:600;">{h['label']}</div>
                    <div style="font-size:1.03rem;color:#f8fafc;font-weight:700;margin:0.15rem 0;">{h['headline']}</div>
                    <div style="font-size:0.82rem;color:#cbd5e1;line-height:1.35;">{h['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def build_markdown_report(
    location_name: str,
    data_source_label: str,
    telemetry: dict,
    verdict: SkyTruthVerdict,
    optical_metrics: dict | None,
    naive_guess: NaiveVisionGuess | None = None,
    hallucination: dict | None = None,
    safe_window: dict | None = None,
) -> str:
    actions_md = "\n".join(f"- {a}" for a in verdict.immediate_actions)

    battle_md = ""
    if naive_guess and hallucination:
        battle_md = (
            f"\n## AI Hallucination Battle (Vision-Only vs. SkyTruth)\n"
            f"- **Result:** {hallucination['severity']} — {hallucination['summary']}\n"
            f"- **Naive Vision-Only Guess:** {naive_guess.guess_headline} "
            f"({naive_guess.perceived_condition} | Risk: {naive_guess.perceived_risk})\n"
            f"- **Naive Reasoning:** {naive_guess.visual_reasoning}\n"
        )

    hazards_md = "\n".join(
        f"- **{h['label']} [{h['status'].upper()}]:** {h['headline']} — {h['detail']}"
        for h in (telemetry.get("hazards") or {}).values()
    )

    sw_md = ""
    if safe_window:
        sw_md = (
            f"\n## 48-Hour Best Safe Outdoor Window\n"
            f"- **Window:** {safe_window['start_label']} to {safe_window['end_label']}\n"
            f"- **Avg PM2.5:** {safe_window.get('avg_pm2_5', '—')} µg/m³ | "
            f"**Avg UV:** {safe_window.get('avg_uv', '—')}\n"
        )

    opt_md = ""
    if optical_metrics:
        opt_md = (
            f"\n## Optical Contrast Scan (Pillow)\n"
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
        f"{battle_md}\n"
        f"## 4-Mode Invisible Hazard Radar\n{hazards_md}\n\n"
        f"## Atmospheric Telemetry\n"
        f"- **Temperature:** {telemetry.get('temperature_c')} °C (Feels like {telemetry.get('apparent_temperature_c')} °C)\n"
        f"- **Dew Point:** {telemetry.get('dew_point_c')} °C | "
        f"**Dew-Point Depression (T − Td):** {telemetry.get('dew_point_depression_c')} °C\n"
        f"- **Relative Humidity:** {telemetry.get('relative_humidity_pct')}% | **UV Index:** {telemetry.get('uv_index')}\n"
        f"- **PM2.5:** {telemetry.get('pm2_5')} µg/m³ (~{telemetry.get('cigarettes_per_day')} cigarettes/day) | "
        f"**US AQI:** {telemetry.get('us_aqi')}\n"
        f"- **Marine Swell:** Wave {telemetry.get('wave_height_m')}m, "
        f"Swell {telemetry.get('swell_wave_height_m')}m @ {telemetry.get('swell_wave_period_s')}s\n"
        f"{sw_md}{opt_md}\n"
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

    lat, lon = normalize_coords(lat, lon)

    with st.spinner(f"🛰️ Locking atmospheric telemetry & running SkyTruth physics scan for {location_name}..."):
        if snapshot_telemetry is not None:
            telemetry = _enrich_snapshot(snapshot_telemetry)
            data_source_label = "🧪 Crisis Case-Study Snapshot"
            effective_grounding = False
        else:
            try:
                telemetry = cached_fetch_environment(lat, lon)
                data_source_label = "📡 Live Open-Meteo Telemetry"
                effective_grounding = use_web_grounding
            except Exception as e:
                st.error(f"Could not fetch Open-Meteo live telemetry: {e}")
                return

        # Pull 48h forecast in background (used by Tab 2 and Family Alert Card)
        hourly_rows, safe_window = [], None
        try:
            hourly_rows, safe_window = cached_fetch_hourly_forecast(lat, lon)
        except Exception:
            pass

        optical_metrics = None
        comparison_png = None
        if image_bytes:
            try:
                optical_metrics = analyze_sky_image(image_bytes)
                comparison_png = create_haze_comparison(image_bytes, optical_metrics)
            except Exception as e:
                st.warning(f"Optical contrast scan skipped: {e}")

        img_hash = _hash_bytes(image_bytes)

        naive_guess = None
        if run_battle and image_bytes:
            try:
                naive_dict = cached_naive_vision(img_hash, image_mime, image_bytes, api_key)
                naive_guess = NaiveVisionGuess.model_validate(naive_dict)
            except Exception as e:
                st.warning(f"Naive Vision-Only battle check skipped: {e}")

        try:
            sensor_json = json.dumps(telemetry, sort_keys=True)
            verdict_dict = cached_sky_analysis(
                location_name=location_name,
                sensor_json=sensor_json,
                image_hash=img_hash,
                image_mime=image_mime,
                use_web_grounding=effective_grounding,
                _image_bytes=image_bytes,
                _api_key=api_key,
            )
            verdict = SkyTruthVerdict.model_validate(verdict_dict)
        except Exception as e:
            st.error(f"Gemini analysis failed (temporary overload or quota limit): {e}")
            return

        hallucination = (
            check_ai_hallucination(naive_guess, verdict)
            if naive_guess is not None
            else None
        )

        alert_card_png = None
        try:
            alert_card_png = create_alert_card(
                location_name=location_name,
                verdict_headline=verdict.headline,
                verdict_category=verdict.verdict_category,
                risk_level=verdict.risk_level,
                blind_spot_text=verdict.blind_spot_explanation,
                actions=verdict.immediate_actions,
                telemetry=telemetry,
                hallucination=hallucination,
                safe_window=safe_window,
                image_bytes=image_bytes,
            )
        except Exception:
            pass

        st.session_state.scan_counter += 1
        st.session_state.result = {
            "location_name": location_name,
            "lat": lat,
            "lon": lon,
            "data_source_label": data_source_label,
            "telemetry": telemetry,
            "verdict": verdict,
            "naive_guess": naive_guess,
            "hallucination": hallucination,
            "optical_metrics": optical_metrics,
            "comparison_png": comparison_png,
            "alert_card_png": alert_card_png,
            "hourly_rows": hourly_rows,
            "safe_window": safe_window,
        }


# --- Session State Defaults ---
defaults = {
    "lat": 13.7563,
    "lon": 100.5018,
    "location_name": "Bangkok, Thailand",
    "active_preset_key": "bangkok",
    "preset_image": None,
    "preset_mime": "image/jpeg",
    "last_map_click": None,
    "result": None,
    "scan_counter": 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# --- Top Mission-Control HUD Header ---
st.markdown(
    """
    <div class="hud-banner">
        <div class="hud-kicker">🛰️ SKYTRUTH v3 // MISSION-CONTROL ENVIRONMENTAL RADAR &bull; 4-MODE PHYSICS ENGINE &bull; QUOTA SHIELD ACTIVE</div>
        <h1 class="hud-title">Expose Sky Optical Illusions &amp; Catch Vision-AI Hallucinations</h1>
        <p class="hud-sub">
            Vision-only AI guesses from pixels and misses invisible hazards (PM2.5 dry haze, black ice, cloudy UV, rip-current swells).
            SkyTruth anchors Gemini Vision with real-time Open-Meteo atmospheric &amp; marine physics.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 3-Tab Tactical Navigation ---
tab_radar, tab_lab, tab_bench = st.tabs(
    [
        "🛰️ Live Radar & Hallucination Arena",
        "🔬 48h Forecast & What-If Physics Lab",
        "📊 20-Case Benchmark & Model Card",
    ]
)


# ==============================================================================
# TAB 1: LIVE RADAR & HALLUCINATION ARENA
# ==============================================================================
with tab_radar:
    ctrl_left, ctrl_right = st.columns([1.45, 1])
    with ctrl_left:
        data_mode = st.radio(
            "Preset Telemetry Mode",
            options=[
                "🧪 Crisis Case-Study Snapshot (Guaranteed Judge Demo)",
                "📡 Live Open-Meteo Sensors Now",
            ],
            horizontal=True,
            help="Crisis Snapshot demonstrates severe optical illusions even when today's live weather is clear.",
        )
    with ctrl_right:
        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        enable_battle = st.checkbox(
            "⚔️ Run Naive Vision-Only AI vs. SkyTruth Battle",
            value=True,
            help="Pits blind Vision-Only Gemini against physics-grounded SkyTruth to expose hallucinations live.",
        )

    use_snapshot_mode = data_mode.startswith("🧪")

    st.markdown("#### ⚡ Quick Judge Demos (1-Click Cached Scan)")
    p_cols = st.columns(4, gap="small")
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

    # --- Custom Pin + Upload Panel ---
    left_col, right_col = st.columns([1.25, 1], gap="large")

    with left_col:
        st.markdown("#### 1. Pin Any Coordinates on Earth")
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

        map_data = st_folium(m, height=310, width="100%", key="skytruth_map_v3")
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
                "Latitude", min_value=-90.0, max_value=90.0, value=float(st.session_state.lat), format="%.4f"
            )
        with c2:
            lon_input = st.number_input(
                "Longitude", min_value=-180.0, max_value=180.0, value=float(st.session_state.lon), format="%.4f"
            )

    with right_col:
        st.markdown("#### 2. Attach Sky / Road / Beach Photo")
        uploaded = st.file_uploader(
            "Upload your own photo to test whether Vision-Only AI gets fooled",
            type=["jpg", "jpeg", "png", "webp"],
        )

        active_image_bytes = None
        active_image_mime = "image/jpeg"

        if uploaded is not None:
            if uploaded.size > MAX_IMAGE_BYTES:
                st.error("File exceeds 10 MB limit. Please upload a smaller image.")
            else:
                active_image_bytes = uploaded.getvalue()
                active_image_mime = uploaded.type or "image/jpeg"
                st.image(active_image_bytes, caption="Uploaded Photo", use_container_width=True)
        elif st.session_state.preset_image is not None:
            active_image_bytes = st.session_state.preset_image
            active_image_mime = st.session_state.preset_mime
            st.image(active_image_bytes, caption="Loaded Preset Photo", use_container_width=True)
        else:
            st.info("Click any **Quick Judge Demo** above or upload a photo to launch the Vision-Only vs. SkyTruth Hallucination Battle.")

        use_grounding = st.checkbox("Enable Live Web Grounding (Regional Advisories)", value=True)

        if st.button("🔍 Run SkyTruth Scan", type="primary", use_container_width=True):
            clean_name = loc_input.strip() or f"Location ({lat_input:.4f}, {lon_input:.4f})"
            st.session_state.lat = lat_input
            st.session_state.lon = lon_input
            st.session_state.location_name = clean_name
            preset_snap = (
                PRESETS[st.session_state.active_preset_key]["snapshot"]
                if (use_snapshot_mode and st.session_state.active_preset_key in PRESETS and uploaded is None)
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

    # --- Mission-Control Scan Verdict Output ---
    if st.session_state.result:
        res = st.session_state.result
        t = res["telemetry"]
        v: SkyTruthVerdict = res["verdict"]
        naive: NaiveVisionGuess | None = res["naive_guess"]
        hallucination: dict | None = res["hallucination"]
        opt = res["optical_metrics"]
        comp_png = res["comparison_png"]
        alert_png = res["alert_card_png"]
        sw = res["safe_window"]

        st.divider()
        st.markdown(f"### 📡 Blind-Spot Verdict — {res['location_name']}")
        st.caption(f"Source: {res['data_source_label']}  |  Observed: {t.get('observed_at', '—')}")

        # AI Hallucination Battle Banner & Arena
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

            b1, b2 = st.columns(2, gap="medium")
            with b1:
                with st.container(border=True):
                    st.markdown("#### 🤖 Naive Vision-Only AI *(Pixels Only)*")
                    st.markdown(f"**Guess:** {naive.guess_headline}")
                    st.markdown(
                        f"**Category:** `{naive.perceived_condition}`  |  "
                        f"**Guessed Risk:** `{naive.perceived_risk}`"
                    )
                    st.write(naive.visual_reasoning)
            with b2:
                with st.container(border=True):
                    st.markdown("#### 🛰️ SkyTruth *(Physics + Sensors + Vision)*")
                    st.markdown(f"**Verdict:** {v.headline}")
                    st.markdown(
                        f"**Category:** `{v.verdict_category}`  |  "
                        f"**Verified Risk:** `{v.risk_level}`"
                    )
                    st.write(v.what_sensors_detect)
        else:
            risk_low = v.risk_level.lower()
            banner = f"**{v.headline}** — Category: `{v.verdict_category}` | Risk: **`{v.risk_level}`**"
            if "hazard" in risk_low or "high" in risk_low:
                st.error(banner)
            elif "moderate" in risk_low:
                st.warning(banner)
            else:
                st.success(banner)

        # 4-Mode Invisible Hazard Radar
        st.markdown("#### 🎯 4-Mode Invisible Hazard Radar")
        render_hazard_grid(t.get("hazards") or detect_invisible_hazards(t))

        # Cigarette Equivalent Callout (Berkeley Earth benchmark)
        cigs = t.get("cigarettes_per_day")
        pm25_val = t.get("pm2_5")
        if cigs is not None and pm25_val is not None and pm25_val >= 15:
            st.markdown(
                f"""
                <div class="cig-callout">
                    🚬 <strong>Air Pollution Health Translation (Berkeley Earth):</strong>
                    Breathing <strong>{pm25_val} µg/m³</strong> of PM2.5 over 24 hours is roughly equivalent to smoking
                    <strong>~{cigs} cigarettes/day</strong> (22 µg/m³ ≈ 1 cigarette).
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Telemetry Strip
        st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
        m_cols = st.columns(6)
        m_cols[0].metric("Temp / Feels", f"{t.get('temperature_c', '—')} °C", delta=f"Feels {t.get('apparent_temperature_c', '—')}°C", delta_color="off")
        m_cols[1].metric("Dew-Point (T−Td)", f"{t.get('dew_point_depression_c', '—')} °C", help="≤ 2.5°C favors fog; > 3.0°C + high PM2.5 signals dry haze.")
        m_cols[2].metric("Humidity", f"{t.get('relative_humidity_pct', '—')}%")
        m_cols[3].metric("PM2.5 / AQI", f"{pm25_val if pm25_val is not None else '—'} µg/m³", delta=f"AQI {t.get('us_aqi', '—')}", delta_color="off")
        m_cols[4].metric("UV Index", f"{t.get('uv_index', '—')}", delta=f"Cloud {t.get('cloud_cover_pct', '—')}%", delta_color="off")
        wave_txt = f"{t.get('wave_height_m')} m" if t.get("wave_height_m") is not None else "Inland"
        swell_sub = f"Swell {t.get('swell_wave_period_s')}s" if t.get("swell_wave_period_s") is not None else "No ocean"
        m_cols[5].metric("Coastal Swell", wave_txt, delta=swell_sub, delta_color="off")

        # Eyes vs Blind Spot Cards
        e_col, bs_col = st.columns(2, gap="medium")
        with e_col:
            with st.container(border=True):
                st.markdown("#### 👁️ What Your Eyes See")
                st.write(v.what_eyes_see)
        with bs_col:
            with st.container(border=True):
                st.markdown("#### 🧠 The Hidden Blind Spot")
                st.write(v.blind_spot_explanation)
                st.markdown(f"**🌐 Regional Advisory:** {v.local_advisory}")

        # Immediate Actions
        st.markdown("#### ✅ Immediate Actions")
        act_cols = st.columns(max(1, len(v.immediate_actions)))
        for col, action in zip(act_cols, v.immediate_actions):
            with col:
                st.info(action)

        # Optical Contrast Scan + Shareable Family Alert Card
        vis_col1, vis_col2 = st.columns([1.35, 1], gap="medium")
        with vis_col1:
            if comp_png and opt:
                st.markdown("#### 🖼️ Optical Contrast Scan (Pillow)")
                st.image(comp_png, use_container_width=True)
        with vis_col2:
            if alert_png:
                st.markdown("#### 📲 Shareable Family Alert Card (LINE / Chat)")
                st.image(alert_png, caption="1080×1080 Mobile Alert Card", use_container_width=True)

        # Export Buttons Row
        safe_slug = "".join(c if c.isalnum() else "_" for c in res["location_name"].lower()).strip("_") or "briefing"
        report_md = build_markdown_report(
            res["location_name"], res["data_source_label"], t, v, opt, naive, hallucination, sw
        )
        dl1, dl2 = st.columns(2)
        with dl1:
            if alert_png:
                st.download_button(
                    label="📲 Download Shareable Family Alert Card (.png)",
                    data=alert_png,
                    file_name=f"skytruth_alert_{safe_slug}.png",
                    mime="image/png",
                    type="primary",
                    use_container_width=True,
                )
        with dl2:
            st.download_button(
                label="⬇️ Download Full Technical Briefing (.md)",
                data=report_md,
                file_name=f"skytruth_{safe_slug}.md",
                mime="text/markdown",
                use_container_width=True,
            )


# ==============================================================================
# TAB 2: 48H FORECAST & "WHAT-IF" PHYSICS LAB
# ==============================================================================
with tab_lab:
    res = st.session_state.result
    active_name = res["location_name"] if res else st.session_state.location_name
    active_lat = res["lat"] if res else st.session_state.lat
    active_lon = res["lon"] if res else st.session_state.lon
    base_t = res["telemetry"] if res else PRESETS["bangkok"]["snapshot"]

    st.markdown(f"### 🔬 Atmospheric Physics & 48-Hour Safe Window Lab — {active_name}")
    st.caption(
        "Drag the interactive sliders below (zero API calls) to simulate how Temperature, Humidity, PM2.5, UV, "
        "and Swell flip the exact same sky photo from safe fog into a hazardous trap."
    )

    sim_left, sim_right = st.columns([1, 1.45], gap="large")
    scan_tag = st.session_state.scan_counter

    with sim_left:
        st.markdown("#### 🎛️ What-If Atmospheric Simulator")
        sim_temp = st.slider(
            "Air Temperature (°C)", -10.0, 42.0,
            float(base_t.get("temperature_c") if base_t.get("temperature_c") is not None else 25.0),
            0.5, key=f"sim_temp_{scan_tag}",
        )
        sim_rh = st.slider(
            "Relative Humidity (%)", 15, 100,
            int(base_t.get("relative_humidity_pct") if base_t.get("relative_humidity_pct") is not None else 70),
            1, key=f"sim_rh_{scan_tag}",
        )
        sim_pm25 = st.slider(
            "PM2.5 Concentration (µg/m³)", 0.0, 150.0,
            float(min(150.0, base_t.get("pm2_5") if base_t.get("pm2_5") is not None else 35.0)),
            1.0, key=f"sim_pm25_{scan_tag}",
        )
        sim_uv = st.slider(
            "UV Index", 0.0, 12.0,
            float(min(12.0, base_t.get("uv_index") if base_t.get("uv_index") is not None else 5.0)),
            0.5, key=f"sim_uv_{scan_tag}",
        )
        sim_cloud = st.slider(
            "Cloud Cover (%)", 0, 100,
            int(base_t.get("cloud_cover_pct") if base_t.get("cloud_cover_pct") is not None else 50),
            5, key=f"sim_cloud_{scan_tag}",
        )
        sim_swell_p = st.slider(
            "Coastal Swell Period (s) — 0 = Inland", 0.0, 18.0,
            float(base_t.get("swell_wave_period_s") or 0.0),
            0.5, key=f"sim_swell_{scan_tag}",
        )

        sim_dp = round(calc_dew_point_c(sim_temp, sim_rh), 1)
        sim_dp_dep = round(sim_temp - sim_dp, 1)
        sim_cigs = calc_cigarette_equivalent(sim_pm25)
        sim_signal = classify_optical_signal(sim_dp_dep, sim_pm25, sim_rh)

        sim_telemetry = {
            "temperature_c": sim_temp,
            "apparent_temperature_c": round(sim_temp + (2.0 if sim_rh >= 75 and sim_temp >= 25 else (-4.0 if sim_temp <= 2 else 0.0)), 1),
            "relative_humidity_pct": sim_rh,
            "dew_point_c": sim_dp,
            "dew_point_depression_c": sim_dp_dep,
            "precipitation_mm": 0.5 if sim_rh >= 92 and sim_temp <= 2 else 0.0,
            "cloud_cover_pct": sim_cloud,
            "wind_speed_kmh": 25.0 if sim_temp <= 2 else 8.0,
            "pm2_5": sim_pm25,
            "cigarettes_per_day": sim_cigs,
            "uv_index": sim_uv,
            "wave_height_m": round(sim_swell_p * 0.14, 1) if sim_swell_p > 0 else None,
            "swell_wave_height_m": round(sim_swell_p * 0.11, 1) if sim_swell_p > 0 else None,
            "swell_wave_period_s": sim_swell_p if sim_swell_p > 0 else None,
        }
        sim_hazards = detect_invisible_hazards(sim_telemetry)

        st.info(
            f"**Computed Dew Point:** `{sim_dp}°C`  |  **T − Td:** `{sim_dp_dep}°C`  |  "
            f"**Signal:** `{sim_signal}`  |  **Cigarette Eq:** `~{sim_cigs}/day`"
        )

    with sim_right:
        radar_fig = build_physics_radar_chart(sim_dp_dep, sim_pm25, f"{active_name} (Sim)")
        st.plotly_chart(radar_fig, use_container_width=True)
        render_hazard_grid(sim_hazards)

    st.divider()

    # --- 48-Hour Live Safe Window Timeline ---
    st.markdown(f"#### ⏱️ Live 48-Hour Air Quality & UV Safe Outdoor Window ({active_name})")
    hourly_rows = res["hourly_rows"] if (res and res.get("hourly_rows")) else []
    safe_win = res["safe_window"] if res else None

    if not hourly_rows:
        try:
            with st.spinner("Loading live 48-hour Open-Meteo forecast..."):
                hourly_rows, safe_win = cached_fetch_hourly_forecast(active_lat, active_lon)
        except Exception as e:
            st.warning(f"48-hour forecast temporarily unavailable: {e}")

    if hourly_rows:
        if safe_win:
            st.markdown(
                f"""
                <div class="safe-callout">
                    ✅ <strong>Safest 3-Hour Outdoor Window:</strong>
                    <code>{safe_win['start_label']}</code> → <code>{safe_win['end_label']}</code> &nbsp;|&nbsp;
                    Avg PM2.5: <strong>{safe_win.get('avg_pm2_5', '—')} µg/m³</strong> &nbsp;|&nbsp;
                    Avg UV: <strong>{safe_win.get('avg_uv', '—')}</strong> &nbsp;|&nbsp;
                    Hazard Score: <strong>{safe_win.get('avg_risk_score', '—')}/100</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )
        timeline_fig = build_48h_timeline_chart(hourly_rows, safe_win)
        st.plotly_chart(timeline_fig, use_container_width=True)


# ==============================================================================
# TAB 3: 20-CASE BENCHMARK & MODEL CARD
# ==============================================================================
with tab_bench:
    st.markdown("### 📊 Controlled AI Hallucination Benchmark & Physics Audit")
    st.caption(
        "Quantitative proof using Optical Twins: the exact same sky/beach/road photographs paired with opposite "
        "atmospheric ground truths, plus 12 deterministic physics & edge-case unit tests."
    )

    if BENCHMARK_PATH.exists():
        bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
        s = bench.get("summary", {})

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Verified Cases", f"{s.get('total_cases', 0)}", delta="8 AI Twins + 12 Physics", delta_color="off")
        k2.metric("Naive Vision-Only Acc.", f"{s.get('naive_vision_accuracy_pct', 0)}%", delta="Blind pixels only", delta_color="off")
        k3.metric("SkyTruth Physics Acc.", f"{s.get('skytruth_accuracy_pct', 0)}%", delta="Sensor-grounded", delta_color="normal")
        k4.metric(
            "Dangerous False Safes",
            f"{s.get('skytruth_dangerous_false_safes', 0)}/{s.get('danger_cases_count', 4)}",
            delta=f"Naive missed {s.get('naive_dangerous_false_safes', 0)}/{s.get('danger_cases_count', 4)}",
            delta_color="inverse",
        )
        k5.metric("Physics Unit Audit", f"{s.get('physics_audit_passed', 0)}/{s.get('physics_audit_total', 12)}", delta="100% deterministic", delta_color="off")

        # Interactive Plotly Comparison Chart
        comp_fig = go.Figure()
        comp_fig.add_trace(
            go.Bar(
                name="Naive Vision-Only AI",
                x=["Overall Classification Accuracy (%)", "Hazard Catch Rate (%)"],
                y=[
                    s.get("naive_vision_accuracy_pct", 0),
                    round((1 - (s.get("naive_dangerous_false_safes", 0) / max(1, s.get("danger_cases_count", 1)))) * 100, 1),
                ],
                marker_color="#f87171",
                texttemplate="%{y:.1f}%",
                textposition="outside",
            )
        )
        comp_fig.add_trace(
            go.Bar(
                name="SkyTruth (Physics + Sensors)",
                x=["Overall Classification Accuracy (%)", "Hazard Catch Rate (%)"],
                y=[
                    s.get("skytruth_accuracy_pct", 0),
                    round((1 - (s.get("skytruth_dangerous_false_safes", 0) / max(1, s.get("danger_cases_count", 1)))) * 100, 1),
                ],
                marker_color="#38bdf8",
                texttemplate="%{y:.1f}%",
                textposition="outside",
            )
        )
        comp_fig.update_layout(
            title=f"Optical Twin Evaluation ({bench.get('generated_at_utc', '')})",
            barmode="group",
            yaxis=dict(range=[0, 118], title="Score (%)", gridcolor="rgba(148,163,184,0.12)"),
            template="plotly_dark",
            paper_bgcolor="rgba(15, 23, 42, 0.0)",
            plot_bgcolor="rgba(15, 23, 42, 0.75)",
            height=340,
            margin=dict(l=45, r=25, t=50, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(comp_fig, use_container_width=True)

        # Suite A Table
        st.markdown("#### Suite A — 8-Case Optical Twin Trial Results")
        trials_rows = []
        for row in bench.get("ai_trials", []):
            trials_rows.append(
                {
                    "Case ID": row["id"],
                    "Domain": row["domain"],
                    "Ground Truth": row["ground_truth_label"],
                    "Naive Vision Guess": f"{row['naive_condition']} ({row['naive_risk']})",
                    "Naive Result": "✅ OK" if row["naive_correct"] else ("🚨 FALSE SAFE" if row["naive_false_safe"] else "❌ FALSE ALARM"),
                    "SkyTruth Verdict": f"{row['skytruth_category']} ({row['skytruth_risk']})",
                    "SkyTruth Result": "✅ OK" if row["skytruth_correct"] else "❌ MISS",
                }
            )
        st.dataframe(trials_rows, use_container_width=True, hide_index=True)

        # Suite B Table
        with st.expander("Suite B — 12 Deterministic Physics & Edge-Case Unit Tests", expanded=False):
            audit_rows = [
                {
                    "Status": "✅ PASS" if c["passed"] else "❌ FAIL",
                    "Test Case": c["test"],
                    "Verified Output": c["detail"],
                }
                for c in bench.get("physics_audit", [])
            ]
            st.dataframe(audit_rows, use_container_width=True, hide_index=True)
    else:
        st.info("No `data/benchmark_results.json` found yet. Run `python benchmark.py` locally to populate live benchmark charts.")

    st.divider()

    # --- Transparent Model Card & AI Disclosure ---
    st.markdown("### 🧾 Architecture, Model Card & AI Disclosure")
    mc1, mc2 = st.columns([1.2, 1], gap="large")
    with mc1:
        st.markdown("**4-Stage Physics-Grounded Pipeline:**")
        st.code(
            "[1. Map Pin + Sky/Beach/Road Photo]\n"
            "      ├──► [Blind Track] Vision-Only Gemini (No Sensors) ──► Often guesses 'Safe / Fog'\n"
            "      ▼\n"
            "[2. Open-Meteo Weather + Air Quality + Marine APIs]\n"
            "      └──► T − Td (Dew-Point Depression), PM2.5, UV, Wind Chill, Swell Period\n"
            "      ▼\n"
            "[3. Pillow Optical Contrast Scan + Gemini Multimodal + Web Grounding]\n"
            "      ▼\n"
            "[4. Strict Pydantic Schema + Hallucination Detector]\n"
            "      └──► 4-Mode Hazard Radar + 48h Safe Window + 1080×1080 Alert Card",
            language="text",
        )
    with mc2:
        st.markdown(
            """
            **Scientific Foundations:**
            * **Fog vs. Dry Haze Physics:** Dew-Point Depression ($T - T_d$) with Magnus-Tetens fallback ($\\le 2.5^\\circ\\text{C}$ saturated fog vs. $> 3.0^\\circ\\text{C}$ dry particulate scattering).
            * **Health Translation:** Berkeley Earth equivalence ($22\\,\\mu\\text{g/m}^3\\text{ PM2.5} \\approx 1\\text{ cigarette/day}$).
            * **Coastal Safety:** Open-Meteo Marine long-period swell detection ($\\ge 10\\text{s}$ period surge / rip risk).

            **Known Limitations:**
            * Open-Meteo provides regional gridded telemetry (1–11 km resolution), not hyper-local indoor or street-canyon micro-sensors.
            * SkyTruth is an informational safety radar and does not replace official meteorological or lifeguard evacuation orders.

            **AI Disclosure (12 days of AI):**
            * Built solo using Python 3.12, Streamlit, Folium, Plotly, Pillow, Pydantic, Open-Meteo APIs, and the Google GenAI SDK with automatic multi-model fallback and `@st.cache_data` quota protection.
            * AI coding assistance was used during development for scaffolding, debugging, and refactoring; all architecture design, benchmark testing, API wiring, and cloud deployment were verified directly by the developer.
            """
        )