import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from sensors import fetch_environment

load_dotenv()

PRIMARY_MODEL = "gemini-3.5-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"


class SkyTruthVerdict(BaseModel):
    headline: str = Field(
        description="Short, punchy verdict headline (max 10 words), e.g., 'Toxic PM2.5 Haze — Not Natural Fog'."
    )
    verdict_category: str = Field(
        description="One of: Natural Fog, Toxic PM2.5 Haze, Mixed Fog + PM2.5, Clear / Low Risk, Weather Anomaly"
    )
    risk_level: str = Field(
        description="One of: Low, Moderate, High, Hazardous"
    )
    what_eyes_see: str = Field(
        description="1-2 sentences describing what the sky photo shows (or what it typically looks like visually if no photo was provided)."
    )
    what_sensors_detect: str = Field(
        description="1-2 sentences translating the live Dew-Point Depression (T - Td), humidity, and PM2.5/AQI into plain English."
    )
    blind_spot_explanation: str = Field(
        description="2 sentences explaining the hidden risk or optical illusion that the naked eye or a vision-only AI would miss."
    )
    local_advisory: str = Field(
        description="1 sentence summarizing any relevant regional weather/air-quality news found via web grounding, or 'No active regional anomaly reported.'"
    )
    immediate_actions: list[str] = Field(
        description="Exactly 3 short, concrete actions the user should take right now (e.g., wear an N95 mask, close windows, safe for outdoor run)."
    )


def get_client(api_key: str | None = None) -> genai.Client:
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY not found. Check your .env file or Streamlit secrets.")
    return genai.Client(api_key=key)


def _generate_with_fallback(client: genai.Client, contents, config: types.GenerateContentConfig):
    """Try primary model first; fall back to flash-lite if Google returns 503/high demand."""
    try:
        return client.models.generate_content(
            model=PRIMARY_MODEL,
            contents=contents,
            config=config,
        )
    except Exception:
        return client.models.generate_content(
            model=FALLBACK_MODEL,
            contents=contents,
            config=config,
        )


def fetch_web_grounding(client: genai.Client, location_name: str) -> str:
    """Pull a brief real-time weather/air-quality advisory using Gemini Web Grounding."""
    try:
        res = _generate_with_fallback(
            client,
            contents=(
                f"In 2 concise sentences, list any current air quality, PM2.5, haze, storm, "
                f"or unusual seasonal weather advisories for {location_name} right now. "
                f"If conditions are normal, say 'Conditions are normal with no active alerts.'"
            ),
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.1,
            ),
        )
        return (res.text or "").strip() or "No active regional anomaly reported."
    except Exception:
        return "Live web advisory unavailable; verdict based on sensor telemetry and vision."


def analyze_sky(
    location_name: str,
    sensor_data: dict,
    image_bytes: bytes | None = None,
    image_mime_type: str = "image/jpeg",
    use_web_grounding: bool = True,
    api_key: str | None = None,
) -> SkyTruthVerdict:
    """Fuse Open-Meteo sensor data, optional sky photo, and web grounding into a SkyTruthVerdict."""
    client = get_client(api_key)

    web_context = (
        fetch_web_grounding(client, location_name)
        if use_web_grounding
        else "Web grounding skipped."
    )

    system_instruction = (
        "You are SkyTruth, an environmental Blind-Spot Radar that exposes optical illusions "
        "in the sky by cross-checking visual appearance against real atmospheric physics.\n"
        "Physics rule of thumb:\n"
        "- Dew-Point Depression (T - Td) <= 2.5°C with high RH (>=85%) and low PM2.5 -> Natural Fog.\n"
        "- Dew-Point Depression > 3.0°C with elevated PM2.5 (>=35-55 ug/m3) -> Dry Haze / Toxic PM2.5.\n"
        "- Small Dew-Point Depression AND high PM2.5 -> Mixed Fog + PM2.5 (trapped pollution).\n"
        "Never guess sensor numbers—rely strictly on the telemetry provided. Be concise, direct, and actionable."
    )

    prompt = (
        f"Location: {location_name}\n"
        f"Live Open-Meteo Telemetry:\n{json.dumps(sensor_data, indent=2)}\n\n"
        f"Web Grounding Context:\n{web_context}\n\n"
        f"Photo Attached: {'Yes — inspect the sky color, haze density, and visibility carefully.' if image_bytes else 'No photo uploaded — infer typical visual appearance from the sensors.'}\n\n"
        "Produce the structured SkyTruthVerdict JSON."
    )

    contents: list = [prompt]
    if image_bytes:
        contents.append(
            types.Part.from_bytes(data=image_bytes, mime_type=image_mime_type)
        )

    response = _generate_with_fallback(
        client,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=SkyTruthVerdict,
            temperature=0.2,
        ),
    )

    return SkyTruthVerdict.model_validate_json(response.text)


if __name__ == "__main__":
    test_spots = [
        ("Bangkok, Thailand", 13.7563, 100.5018),
        ("Hiroshima, Japan", 34.3853, 132.4553),
    ]
    for name, lat, lon in test_spots:
        print(f"\n================ {name} ================")
        telemetry = fetch_environment(lat, lon)
        print(
            f"Sensors -> Temp: {telemetry['temperature_c']}°C | "
            f"Dew Point: {telemetry['dew_point_c']}°C | "
            f"T-Td: {telemetry['dew_point_depression_c']}°C | "
            f"PM2.5: {telemetry['pm2_5']} | AQI: {telemetry['us_aqi']}"
        )
        verdict = analyze_sky(name, telemetry)
        print(verdict.model_dump_json(indent=2))