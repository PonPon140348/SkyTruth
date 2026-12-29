import math
import requests


def normalize_coords(lat: float, lon: float) -> tuple[float, float]:
    """Clamp latitude to [-90, 90] and wrap longitude into [-180, 180]."""
    clean_lat = round(max(-90.0, min(90.0, float(lat))), 4)
    clean_lon = round(((float(lon) + 180.0) % 360.0) - 180.0, 4)
    return clean_lat, clean_lon


def calc_dew_point_c(temp_c: float, rel_humidity: float) -> float:
    """Magnus-Tetens fallback to estimate dew point in Celsius."""
    rh = max(min(rel_humidity, 100.0), 1.0)
    a, b = 17.625, 243.04
    alpha = math.log(rh / 100.0) + (a * temp_c) / (b + temp_c)
    return (b * alpha) / (a - alpha)


def calc_cigarette_equivalent(pm25: float | None) -> float | None:
    """Berkeley Earth benchmark: ~22 ug/m3 of PM2.5 over 24h ≈ 1 cigarette/day."""
    if pm25 is None:
        return None
    return round(max(0.0, float(pm25)) / 22.0, 1)


def classify_optical_signal(
    dew_point_depression_c: float | None,
    pm25: float | None,
    rh: float | None,
) -> str:
    """Baseline heuristic comparing moisture vs. fine particulates before Gemini."""
    if pm25 is None or dew_point_depression_c is None:
        return "insufficient_data"

    if pm25 >= 55 and dew_point_depression_c > 3.0:
        return "likely_dry_haze_pm25"
    if pm25 >= 35 and dew_point_depression_c <= 3.0:
        return "mixed_fog_and_pm25"
    if pm25 < 35 and dew_point_depression_c <= 2.5 and (rh is None or rh >= 85):
        return "likely_natural_fog"
    if pm25 >= 35:
        return "elevated_pm25_caution"
    return "generally_clear"


def detect_invisible_hazards(data: dict) -> dict:
    """Evaluate 4 invisible environmental traps from telemetry data."""
    temp = data.get("temperature_c")
    feels = data.get("apparent_temperature_c")
    rh = data.get("relative_humidity_pct")
    dp_dep = data.get("dew_point_depression_c")
    wind = data.get("wind_speed_kmh") or 0.0
    precip = data.get("precipitation_mm") or 0.0
    cloud = data.get("cloud_cover_pct")
    pm25 = data.get("pm2_5")
    cigs = data.get("cigarettes_per_day")
    uv = data.get("uv_index")
    wave_h = data.get("wave_height_m")
    swell_h = data.get("swell_wave_height_m")
    swell_p = data.get("swell_wave_period_s")

    # 1. Optical Haze / PM2.5 Illusion
    if pm25 is None:
        haze_card = {
            "label": "🌫️ Haze / PM2.5",
            "status": "na",
            "headline": "No Data",
            "detail": "Air-quality station unavailable.",
        }
    elif pm25 >= 55:
        kind = "Dry Toxic Haze" if (dp_dep is not None and dp_dep > 3.0) else "Trapped Smog + Fog"
        haze_card = {
            "label": "🌫️ Haze / PM2.5",
            "status": "danger",
            "headline": kind,
            "detail": f"PM2.5 {pm25} µg/m³ (~{cigs} cigs/day), T−Td {dp_dep}°C.",
        }
    elif pm25 >= 35:
        haze_card = {
            "label": "🌫️ Haze / PM2.5",
            "status": "caution",
            "headline": "Elevated Fine Dust",
            "detail": f"PM2.5 {pm25} µg/m³ (~{cigs} cigs/day); sensitive groups limit exposure.",
        }
    elif dp_dep is not None and dp_dep <= 2.5 and (rh is None or rh >= 85):
        haze_card = {
            "label": "🌫️ Haze / PM2.5",
            "status": "clear",
            "headline": "Likely Natural Fog",
            "detail": f"Low PM2.5 ({pm25} µg/m³) with tight dew point ({dp_dep}°C).",
        }
    else:
        haze_card = {
            "label": "🌫️ Haze / PM2.5",
            "status": "clear",
            "headline": "Clean Air",
            "detail": f"PM2.5 {pm25} µg/m³ (~{cigs} cigs/day).",
        }

    # 2. Black Ice & Wind Chill Trap
    if temp is None:
        ice_card = {
            "label": "🧊 Black Ice / Chill",
            "status": "na",
            "headline": "No Data",
            "detail": "Temperature telemetry unavailable.",
        }
    elif (temp <= 2.0 and ((rh is not None and rh >= 80) or precip > 0 or (dp_dep is not None and dp_dep <= 2.0))) or (
        feels is not None and feels <= -5.0
    ):
        reason = "Black Ice Trap" if temp <= 2.0 and temp >= -4.0 else "Severe Wind Chill"
        ice_card = {
            "label": "🧊 Black Ice / Chill",
            "status": "danger",
            "headline": reason,
            "detail": f"Temp {temp}°C (feels {feels}°C), RH {rh}%, wind {wind} km/h.",
        }
    elif temp <= 4.0 and (wind >= 20 or (rh is not None and rh >= 85)):
        ice_card = {
            "label": "🧊 Black Ice / Chill",
            "status": "caution",
            "headline": "Frost / Chill Watch",
            "detail": f"Bridges/shaded roads may freeze; feels like {feels}°C.",
        }
    else:
        ice_card = {
            "label": "🧊 Black Ice / Chill",
            "status": "clear",
            "headline": "No Freeze Risk",
            "detail": f"Temp {temp}°C (feels {feels}°C).",
        }

    # 3. Cloudy-Day UV & Heat Illusion
    cloudy = cloud is not None and cloud >= 50
    if uv is None and feels is None:
        uv_card = {
            "label": "☀️ UV / Heat Trap",
            "status": "na",
            "headline": "No Data",
            "detail": "UV and heat telemetry unavailable.",
        }
    elif (uv is not None and uv >= 8) or (feels is not None and feels >= 38):
        trap = "Hidden Cloudy UV!" if (uv is not None and uv >= 8 and cloudy) else "Extreme UV / Heat"
        uv_card = {
            "label": "☀️ UV / Heat Trap",
            "status": "danger",
            "headline": trap,
            "detail": f"UV {uv}, feels {feels}°C (cloud cover {cloud}%).",
        }
    elif (uv is not None and uv >= 5) or (feels is not None and feels >= 33):
        trap = "Deceptive Cloud UV" if (uv is not None and uv >= 5 and cloudy) else "Moderate UV / Heat"
        uv_card = {
            "label": "☀️ UV / Heat Trap",
            "status": "caution",
            "headline": trap,
            "detail": f"UV {uv}, feels {feels}°C (cloud cover {cloud}%).",
        }
    else:
        uv_card = {
            "label": "☀️ UV / Heat Trap",
            "status": "clear",
            "headline": "Low UV & Heat",
            "detail": f"UV {uv if uv is not None else '—'}, feels {feels}°C.",
        }

    # 4. Coastal Rip Current & Long-Period Swell Trap (Open-Meteo Marine)
    if wave_h is None and swell_h is None:
        marine_card = {
            "label": "🌊 Coastal Swell",
            "status": "na",
            "headline": "Inland Location",
            "detail": "No ocean grid at this pin.",
        }
    elif (wave_h is not None and wave_h >= 1.8) or (
        swell_h is not None and swell_p is not None and swell_h >= 1.0 and swell_p >= 10.0
    ):
        marine_card = {
            "label": "🌊 Coastal Swell",
            "status": "danger",
            "headline": "Rip Current / Swell Trap",
            "detail": f"Wave {wave_h}m, swell {swell_h}m @ {swell_p}s period (strong surge).",
        }
    elif (wave_h is not None and wave_h >= 1.0) or (swell_p is not None and swell_p >= 9.0):
        marine_card = {
            "label": "🌊 Coastal Swell",
            "status": "caution",
            "headline": "Elevated Surf Energy",
            "detail": f"Wave {wave_h}m, swell {swell_h}m @ {swell_p}s.",
        }
    else:
        marine_card = {
            "label": "🌊 Coastal Swell",
            "status": "clear",
            "headline": "Calm Coastal Sea",
            "detail": f"Wave {wave_h}m, swell period {swell_p}s.",
        }

    return {
        "haze_pm25": haze_card,
        "black_ice_chill": ice_card,
        "uv_heat": uv_card,
        "coastal_swell": marine_card,
    }


def _fetch_marine(lat: float, lon: float) -> dict:
    """Fetch Open-Meteo Marine swell/wave data; gracefully returns Nones for inland pins."""
    marine_url = "https://marine-api.open-meteo.com/v1/marine"
    marine_params = {
        "latitude": lat,
        "longitude": lon,
        "current": "wave_height,wave_period,swell_wave_height,swell_wave_period",
        "timezone": "auto",
    }
    try:
        res = requests.get(marine_url, params=marine_params, timeout=6)
        if res.status_code != 200:
            return {}
        return res.json().get("current", {}) or {}
    except Exception:
        return {}


def fetch_environment(lat: float, lon: float) -> dict:
    """Fetch live Weather, Air Quality (+UV), and Marine telemetry from Open-Meteo."""
    lat, lon = normalize_coords(lat, lon)

    weather_url = "https://api.open-meteo.com/v1/forecast"
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,relative_humidity_2m,dew_point_2m,"
            "apparent_temperature,precipitation,visibility,"
            "cloud_cover,wind_speed_10m,weather_code"
        ),
        "timezone": "auto",
    }

    aq_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    aq_params = {
        "latitude": lat,
        "longitude": lon,
        "current": "pm2_5,pm10,us_aqi,uv_index",
        "timezone": "auto",
    }

    weather_res = requests.get(weather_url, params=weather_params, timeout=10)
    weather_res.raise_for_status()
    w_current = weather_res.json().get("current", {})

    aq_res = requests.get(aq_url, params=aq_params, timeout=10)
    aq_res.raise_for_status()
    aq_current = aq_res.json().get("current", {})

    marine_current = _fetch_marine(lat, lon)

    temp_c = w_current.get("temperature_2m")
    rh = w_current.get("relative_humidity_2m")
    dew_point_c = w_current.get("dew_point_2m")

    if dew_point_c is None and temp_c is not None and rh is not None:
        dew_point_c = round(calc_dew_point_c(temp_c, rh), 1)

    dp_depression = None
    if temp_c is not None and dew_point_c is not None:
        dp_depression = round(temp_c - dew_point_c, 1)

    pm25 = aq_current.get("pm2_5")
    visibility_m = w_current.get("visibility")
    visibility_km = round(visibility_m / 1000, 1) if visibility_m is not None else None

    result = {
        "latitude": lat,
        "longitude": lon,
        "observed_at": w_current.get("time"),
        "temperature_c": temp_c,
        "apparent_temperature_c": w_current.get("apparent_temperature"),
        "relative_humidity_pct": rh,
        "dew_point_c": dew_point_c,
        "dew_point_depression_c": dp_depression,
        "precipitation_mm": w_current.get("precipitation"),
        "visibility_km": visibility_km,
        "cloud_cover_pct": w_current.get("cloud_cover"),
        "wind_speed_kmh": w_current.get("wind_speed_10m"),
        "weather_code": w_current.get("weather_code"),
        "pm2_5": pm25,
        "pm10": aq_current.get("pm10"),
        "us_aqi": aq_current.get("us_aqi"),
        "uv_index": aq_current.get("uv_index"),
        "cigarettes_per_day": calc_cigarette_equivalent(pm25),
        "wave_height_m": marine_current.get("wave_height"),
        "wave_period_s": marine_current.get("wave_period"),
        "swell_wave_height_m": marine_current.get("swell_wave_height"),
        "swell_wave_period_s": marine_current.get("swell_wave_period"),
        "signal_hint": classify_optical_signal(dp_depression, pm25, rh),
    }

    result["hazards"] = detect_invisible_hazards(result)
    return result


if __name__ == "__main__":
    test_spots = [
        ("Bangkok (Inland)", 13.7563, 100.5018),
        ("Hiroshima", 34.3853, 132.4553),
        ("Okinawa Coast (Marine Test)", 26.2124, 127.6400),
    ]
    for name, lat, lon in test_spots:
        print(f"\n=== {name} ===")
        try:
            data = fetch_environment(lat, lon)
            print(
                f"  Temp: {data['temperature_c']}°C (feels {data['apparent_temperature_c']}°C) | "
                f"T-Td: {data['dew_point_depression_c']}°C | PM2.5: {data['pm2_5']} "
                f"(~{data['cigarettes_per_day']} cigs/day) | UV: {data['uv_index']}"
            )
            print(
                f"  Marine -> Wave: {data['wave_height_m']}m | "
                f"Swell: {data['swell_wave_height_m']}m @ {data['swell_wave_period_s']}s"
            )
            for h in data["hazards"].values():
                print(f"  [{h['status'].upper():7}] {h['label']}: {h['headline']} — {h['detail']}")
        except Exception as e:
            print(f"  Error: {e}")