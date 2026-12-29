import os
import json
from pathlib import Path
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
        description="1-2 sentences describing what the sky photo shows (or typical visual appearance if no photo was provided)."
    )
    what_sensors_detect: str = Field(
        description="1-2 sentences translating Dew-Point Depression (T - Td), humidity, and PM2.5/AQI into plain English."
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


class NaiveVisionGuess(BaseModel):
    guess_headline: str = Field(
        description="Short 3-8 word guess of the sky condition based ONLY on the photo."
    )
    perceived_condition: str = Field(
        description="One of: Natural Fog, Clear / Pleasant, Light Clouds / Overcast, Possible Pollution / Haze, Storm / Heavy Weather"
    )
    perceived_risk: str = Field(
        description="One of: Low, Moderate, High, Hazardous"
    )
    visual_reasoning: str = Field(
        description="1-2 sentences explaining what the image visually looks like without any sensor or location data."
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


def analyze_naive_vision(
    image_bytes: bytes,
    image_mime_type: str = "image/jpeg",
    api_key: str | None = None,
) -> NaiveVisionGuess:
    """Run a blind Vision-Only AI check (NO sensors, NO location, NO physics)."""
    client = get_client(api_key)

    system_instruction = (
        "You are a standard consumer Vision-Only AI with NO access to weather APIs, air-quality sensors, "
        "or GPS location. Look ONLY at the pixels in the photo and give your best intuitive guess about "
        "the weather/sky condition and whether it looks safe to go outside."
    )

    prompt = (
        "Look at this sky/outdoor photo. Based strictly on visual appearance alone, "
        "what weather condition does this look like, and how risky does it seem to go outside? "
        "Return the structured NaiveVisionGuess JSON."
    )

    response = _generate_with_fallback(
        client,
        contents=[
            prompt,
            types.Part.from_bytes(data=image_bytes, mime_type=image_mime_type),
        ],
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=NaiveVisionGuess,
            temperature=0.3,
        ),
    )

    return NaiveVisionGuess.model_validate_json(response.text)


def check_ai_hallucination(naive: NaiveVisionGuess, truth: SkyTruthVerdict) -> dict:
    """Detect when blind Vision-Only AI contradicts physics-verified sensor truth."""
    risk_rank = {"low": 0, "moderate": 1, "high": 2, "hazardous": 3}
    naive_rank = risk_rank.get(naive.perceived_risk.lower(), 1)
    truth_rank = risk_rank.get(truth.risk_level.lower(), 1)

    naive_cat = naive.perceived_condition.lower()
    truth_cat = truth.verdict_category.lower()

    # Case 1: Vision says harmless fog/clear/low risk, but sensors prove high/hazardous PM2.5 or anomaly
    if truth_rank >= 2 and naive_rank < truth_rank:
        return {
            "caught": True,
            "severity": "DANGEROUS FALSE SAFE",
            "summary": (
                f"Vision-Only AI guessed '{naive.perceived_condition}' ({naive.perceived_risk} risk), "
                f"missing '{truth.verdict_category}' ({truth.risk_level} risk) confirmed by atmospheric sensors."
            ),
        }

    # Case 2: Vision mislabels toxic PM2.5/mixed smog as natural fog or clear sky
    if ("pm2.5" in truth_cat or "mixed" in truth_cat) and (
        "fog" in naive_cat or "clear" in naive_cat or "cloud" in naive_cat
    ):
        return {
            "caught": True,
            "severity": "OPTICAL ILLUSION MISCLASSIFICATION",
            "summary": (
                f"Vision-Only AI mistook particulate haze for '{naive.perceived_condition}', "
                f"while Dew-Point Depression and PM2.5 sensors proved '{truth.verdict_category}'."
            ),
        }

    # Case 3: Vision panics and cries pollution/high risk when sensors prove harmless natural fog/clear
    if naive_rank >= 2 and truth_rank == 0:
        return {
            "caught": True,
            "severity": "FALSE ALARM",
            "summary": (
                f"Vision-Only AI warned of '{naive.perceived_condition}' ({naive.perceived_risk} risk), "
                f"but sensors confirmed '{truth.verdict_category}' ({truth.risk_level} risk)."
            ),
        }

    # Case 4: Both roughly agree, though only SkyTruth has physics proof
    return {
        "caught": False,
        "severity": "VERIFIED BY SENSORS",
        "summary": (
            f"Vision-Only AI guessed '{naive.perceived_condition}' ({naive.perceived_risk} risk). "
            f"SkyTruth cross-checked the physics and confirmed '{truth.verdict_category}' ({truth.risk_level} risk)."
        ),
    }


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
        else "Web grounding skipped (Snapshot / Offline physics mode)."
    )

    system_instruction = (
        "You are SkyTruth, an environmental Blind-Spot Radar that exposes optical illusions "
        "in the sky by cross-checking visual appearance against real atmospheric physics.\n"
        "Physics rule of thumb:\n"
        "- Dew-Point Depression (T - Td) <= 2.5°C with high RH (>=85%) and low PM2.5 -> Natural Fog.\n"
        "- Dew-Point Depression > 3.0°C with elevated PM2.5 (>=35-55 ug/m3) -> Dry Haze / Toxic PM2.5.\n"
        "- Small Dew-Point Depression AND high PM2.5 -> Mixed Fog + PM2.5 (trapped pollution).\n"
        "- High wind + near-freezing temp + high RH -> Weather Anomaly (wind chill / black ice risk).\n"
        "Never guess sensor numbers—rely strictly on the telemetry provided. Be concise, direct, and actionable."
    )

    prompt = (
        f"Location: {location_name}\n"
        f"Atmospheric Telemetry:\n{json.dumps(sensor_data, indent=2)}\n\n"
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
    print("=== Testing Naive Vision vs. SkyTruth Battle (Bangkok Crisis Snapshot) ===")
    assets_dir = Path(__file__).parent / "assets"
    sample_path = next(
        (assets_dir / f"bangkok_haze{ext}" for ext in (".jpg", ".jpeg", ".png", ".webp")
         if (assets_dir / f"bangkok_haze{ext}").exists()),
        None,
    )
    if sample_path:
        img_bytes = sample_path.read_bytes()
        mime = "image/png" if sample_path.suffix.lower() == ".png" else "image/jpeg"
        snapshot = {
            "latitude": 13.7563,
            "longitude": 100.5018,
            "observed_at": "Crisis Snapshot (Dry-Season PM2.5 Peak)",
            "temperature_c": 27.2,
            "relative_humidity_pct": 68,
            "dew_point_c": 20.8,
            "dew_point_depression_c": 6.4,
            "visibility_km": 3.2,
            "cloud_cover_pct": 25,
            "wind_speed_kmh": 4.2,
            "pm2_5": 88.4,
            "pm10": 112.0,
            "us_aqi": 168,
            "signal_hint": "likely_dry_haze_pm25",
        }
        naive = analyze_naive_vision(img_bytes, mime)
        truth = analyze_sky("Bangkok, Thailand", snapshot, img_bytes, mime, use_web_grounding=False)
        battle = check_ai_hallucination(naive, truth)
        print("\n[Naive Vision-Only AI]:", naive.model_dump_json(indent=2))
        print("\n[SkyTruth Physics AI]:", truth.model_dump_json(indent=2))
        print("\n[Hallucination Check]:", json.dumps(battle, indent=2))
    else:
        print("No assets/bangkok_haze.* found — running live sensor check instead.")
        telemetry = fetch_environment(13.7563, 100.5018)
        print(analyze_sky("Bangkok, Thailand", telemetry).model_dump_json(indent=2))