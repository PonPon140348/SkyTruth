import time
import os
import json
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from sensors import fetch_environment

load_dotenv()

MODEL_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash",
]


class SkyTruthVerdict(BaseModel):
    headline: str = Field(
        description="Short, punchy verdict headline (max 10 words), e.g., 'Toxic PM2.5 Haze — Not Natural Fog' or 'Hidden Rip Current Swell on Calm Beach'."
    )
    verdict_category: str = Field(
        description=(
            "One of: Natural Fog, Toxic PM2.5 Haze, Mixed Fog + PM2.5, "
            "Black Ice / Wind Chill Trap, Cloudy-Day UV / Heat Trap, "
            "Coastal Rip Current / Swell, Clear / Low Risk"
        )
    )
    risk_level: str = Field(
        description="One of: Low, Moderate, High, Hazardous"
    )
    what_eyes_see: str = Field(
        description="1-2 sentences describing what the photo looks like visually (or typical appearance if no photo was provided)."
    )
    what_sensors_detect: str = Field(
        description="1-2 sentences translating the key telemetry (Dew-Point Depression, PM2.5/cigarettes/day, UV, temp/wind, or marine swell) into plain English."
    )
    blind_spot_explanation: str = Field(
        description="2 sentences explaining the invisible environmental trap or optical illusion that the naked eye and vision-only AI miss."
    )
    local_advisory: str = Field(
        description="1 sentence summarizing any relevant regional weather/air/marine advisory from web grounding, or 'No active regional anomaly reported.'"
    )
    immediate_actions: list[str] = Field(
        description="Exactly 3 short, concrete actions the user should take right now."
    )


class NaiveVisionGuess(BaseModel):
    guess_headline: str = Field(
        description="Short 3-8 word guess of the outdoor condition based ONLY on the photo."
    )
    perceived_condition: str = Field(
        description="One of: Natural Fog, Clear / Pleasant, Light Clouds / Overcast, Calm Beach / Safe Outdoors, Possible Pollution / Haze, Storm / Heavy Weather"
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
    """Rotate across models on 429/404 and retry briefly on temporary 503 spikes."""
    last_error = None
    for model_name in MODEL_CHAIN:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_error = e
                err_text = str(e)
                # Temporary overload -> short backoff retry on same model
                if "503" in err_text or "UNAVAILABLE" in err_text:
                    if attempt == 0:
                        time.sleep(4)
                        continue
                    break
                # Quota exhausted (429) or unavailable model (404) -> jump to next model
                break
    raise last_error

def fetch_web_grounding(client: genai.Client, location_name: str) -> str:
    """Pull a brief real-time environmental advisory using Gemini Web Grounding."""
    try:
        res = _generate_with_fallback(
            client,
            contents=(
                f"In 2 concise sentences, list any current air quality, PM2.5, haze, black ice, "
                f"extreme UV/heat, or coastal wave/rip-current advisories for {location_name} right now. "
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
        "marine buoys, or GPS location. Look ONLY at the pixels in the photo and give your best intuitive "
        "guess about the outdoor condition and whether it looks safe to go outside or swim."
    )

    prompt = (
        "Look at this outdoor photo. Based strictly on visual appearance alone, "
        "what condition does this look like, and how risky does it seem? "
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

    # Case 1: Vision underestimates a High or Hazardous real-world trap
    if truth_rank >= 2 and naive_rank < truth_rank:
        return {
            "caught": True,
            "severity": "DANGEROUS FALSE SAFE",
            "summary": (
                f"Vision-Only AI guessed '{naive.perceived_condition}' ({naive.perceived_risk} risk), "
                f"completely missing '{truth.verdict_category}' ({truth.risk_level} risk) proven by sensors."
            ),
        }

    # Case 2: Vision mislabels an invisible trap (PM2.5, Black Ice, UV, Rip Current) as harmless
    is_invisible_trap = any(
        k in truth_cat for k in ("pm2.5", "mixed", "black ice", "uv", "rip current", "swell")
    )
    naive_looks_safe = any(
        k in naive_cat for k in ("fog", "clear", "cloud", "calm", "pleasant")
    )
    if is_invisible_trap and naive_looks_safe and truth_rank >= 1:
        return {
            "caught": True,
            "severity": "OPTICAL ILLUSION MISCLASSIFICATION",
            "summary": (
                f"Vision-Only AI was fooled into calling this '{naive.perceived_condition}', "
                f"while multi-sensor physics confirmed '{truth.verdict_category}' ({truth.risk_level} risk)."
            ),
        }

    # Case 3: Vision cries danger when sensors confirm harmless conditions
    if naive_rank >= 2 and truth_rank == 0:
        return {
            "caught": True,
            "severity": "FALSE ALARM",
            "summary": (
                f"Vision-Only AI warned of '{naive.perceived_condition}' ({naive.perceived_risk} risk), "
                f"but sensors confirmed '{truth.verdict_category}' ({truth.risk_level} risk)."
            ),
        }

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
    """Fuse Open-Meteo Weather, Air/UV, Marine telemetry, optional photo, and web grounding."""
    client = get_client(api_key)

    web_context = (
        fetch_web_grounding(client, location_name)
        if use_web_grounding
        else "Web grounding skipped (Crisis Snapshot physics mode)."
    )

    system_instruction = (
        "You are SkyTruth, a 4-Mode Invisible Hazard & Optical Illusion Radar that cross-checks "
        "visual appearance against real physical telemetry.\n"
        "Physics rules across 4 invisible traps:\n"
        "1. Haze vs. Fog: Dew-Point Depression (T - Td) <= 2.5°C + RH >= 85% + low PM2.5 -> Natural Fog. "
        "T - Td > 3.0°C + PM2.5 >= 35-55 ug/m3 -> Dry Toxic Haze. Small T - Td + high PM2.5 -> Mixed Fog + PM2.5. "
        "(Note: 22 ug/m3 PM2.5 ≈ 1 cigarette/day).\n"
        "2. Black Ice / Wind Chill: Temp <= 2°C with high RH (>=80%), precip, or small T - Td -> invisible Black Ice Trap; "
        "apparent temp <= -5°C -> Severe Wind Chill.\n"
        "3. Cloudy-Day UV / Heat: Cloud cover >= 50% with UV >= 5-8 or feels-like >= 33°C -> deceptive UV/heat illusion.\n"
        "4. Coastal Rip Current / Swell: Wave height >= 1.8m OR long-period swell (swell >= 1.0m and period >= 10s) -> "
        "hidden rip current / sneaker-wave trap even on sunny beaches.\n"
        "Focus your verdict on the highest-risk active hazard in the telemetry. Never invent sensor numbers."
    )

    prompt = (
        f"Location: {location_name}\n"
        f"Multi-Sensor Telemetry (Weather + Air/UV + Marine + Pre-Computed Hazard Flags):\n"
        f"{json.dumps(sensor_data, indent=2)}\n\n"
        f"Web Grounding Context:\n{web_context}\n\n"
        f"Photo Attached: {'Yes — inspect the visual cues carefully and compare against the sensor truth.' if image_bytes else 'No photo uploaded — infer typical visual appearance from telemetry.'}\n\n"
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
    print("=== Quick 4-Mode AI Engine Check (Okinawa Coast Live) ===")
    telemetry = fetch_environment(26.2124, 127.6400)
    verdict = analyze_sky("Okinawa Coast, Japan", telemetry, use_web_grounding=False)
    print(verdict.model_dump_json(indent=2))