import math
import requests


def calc_dew_point_c(temp_c: float, rel_humidity: float) -> float:
    """Magnus-Tetens fallback to estimate dew point in Celsius."""
    rh = max(min(rel_humidity, 100.0), 1.0)
    a, b = 17.625, 243.04
    alpha = math.log(rh / 100.0) + (a * temp_c) / (b + temp_c)
    return (b * alpha) / (a - alpha)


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


def fetch_environment(lat: float, lon: float) -> dict:
    """Fetch live weather and air quality metrics from Open-Meteo."""
    lat = round(max(-90.0, min(90.0, float(lat))), 4)
    lon = round(((float(lon) + 180.0) % 360.0) - 180.0, 4)

    weather_url = "https://api.open-meteo.com/v1/forecast"
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,relative_humidity_2m,dew_point_2m,"
            "visibility,cloud_cover,wind_speed_10m,weather_code"
        ),
        "timezone": "auto",
    }

    aq_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    aq_params = {
        "latitude": lat,
        "longitude": lon,
        "current": "pm2_5,pm10,us_aqi",
        "timezone": "auto",
    }

    weather_res = requests.get(weather_url, params=weather_params, timeout=10)
    weather_res.raise_for_status()
    w_current = weather_res.json().get("current", {})

    aq_res = requests.get(aq_url, params=aq_params, timeout=10)
    aq_res.raise_for_status()
    aq_current = aq_res.json().get("current", {})

    temp_c = w_current.get("temperature_2m")
    rh = w_current.get("relative_humidity_2m")
    dew_point_c = w_current.get("dew_point_2m")

    if dew_point_c is None and temp_c is not None and rh is not None:
        dew_point_c = round(calc_dew_point_c(temp_c, rh), 1)

    dp_depression = None
    if temp_c is not None and dew_point_c is not None:
        dp_depression = round(temp_c - dew_point_c, 1)

    pm25 = aq_current.get("pm2_5")
    pm10 = aq_current.get("pm10")
    us_aqi = aq_current.get("us_aqi")

    visibility_m = w_current.get("visibility")
    visibility_km = round(visibility_m / 1000, 1) if visibility_m is not None else None

    return {
        "latitude": lat,
        "longitude": lon,
        "observed_at": w_current.get("time"),
        "temperature_c": temp_c,
        "relative_humidity_pct": rh,
        "dew_point_c": dew_point_c,
        "dew_point_depression_c": dp_depression,
        "visibility_km": visibility_km,
        "cloud_cover_pct": w_current.get("cloud_cover"),
        "wind_speed_kmh": w_current.get("wind_speed_10m"),
        "weather_code": w_current.get("weather_code"),
        "pm2_5": pm25,
        "pm10": pm10,
        "us_aqi": us_aqi,
        "signal_hint": classify_optical_signal(dp_depression, pm25, rh),
    }


if __name__ == "__main__":
    test_spots = [
        ("Bangkok", 13.7563, 100.5018),
        ("Osaka", 34.3853, 132.4553),
    ]
    for name, lat, lon in test_spots:
        print(f"\n=== {name} ===")
        try:
            data = fetch_environment(lat, lon)
            for k, v in data.items():
                print(f"  {k}: {v}")
        except Exception as e:
            print(f"  Error: {e}")