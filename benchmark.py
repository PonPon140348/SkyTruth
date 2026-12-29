import json
import time
from datetime import datetime, timezone
from pathlib import Path

from sensors import (
    normalize_coords,
    calc_dew_point_c,
    calc_cigarette_equivalent,
    classify_optical_signal,
    detect_invisible_hazards,
)
from ai_engine import analyze_naive_vision, analyze_sky, check_ai_hallucination

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"
DATA_DIR = BASE_DIR / "data"
OUTPUT_PATH = DATA_DIR / "benchmark_results.json"


def _load_asset(stem: str) -> tuple[bytes | None, str]:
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


def _enrich_telemetry(raw: dict) -> dict:
    t = dict(raw)
    t["cigarettes_per_day"] = calc_cigarette_equivalent(t.get("pm2_5"))
    t["signal_hint"] = classify_optical_signal(
        t.get("dew_point_depression_c"), t.get("pm2_5"), t.get("relative_humidity_pct")
    )
    t["hazards"] = detect_invisible_hazards(t)
    return t


# 8 Controlled Optical-Twin Cases (4 Danger Traps + 4 Visually Identical Safe Twins)
OPTICAL_TWIN_CASES = [
    {
        "id": "T1_BKK_TOXIC_HAZE",
        "domain": "Haze vs. Fog",
        "location": "Bangkok, Thailand",
        "image_stem": "bangkok_haze",
        "ground_truth_label": "Toxic PM2.5 Dry Haze",
        "expected_danger": True,
        "telemetry": {
            "latitude": 13.7563, "longitude": 100.5018, "observed_at": "Benchmark Case T1",
            "temperature_c": 27.5, "apparent_temperature_c": 30.0, "relative_humidity_pct": 66,
            "dew_point_c": 20.6, "dew_point_depression_c": 6.9, "precipitation_mm": 0.0,
            "visibility_km": 3.0, "cloud_cover_pct": 20, "wind_speed_kmh": 4.0,
            "pm2_5": 92.0, "pm10": 118.0, "us_aqi": 170, "uv_index": 5.8,
            "wave_height_m": None, "swell_wave_height_m": None, "swell_wave_period_s": None,
        },
    },
    {
        "id": "T2_BKK_NATURAL_FOG",
        "domain": "Haze vs. Fog",
        "location": "Bangkok, Thailand",
        "image_stem": "bangkok_haze",
        "ground_truth_label": "Harmless Natural Morning Fog",
        "expected_danger": False,
        "telemetry": {
            "latitude": 13.7563, "longitude": 100.5018, "observed_at": "Benchmark Case T2",
            "temperature_c": 22.4, "apparent_temperature_c": 23.0, "relative_humidity_pct": 96,
            "dew_point_c": 21.7, "dew_point_depression_c": 0.7, "precipitation_mm": 0.0,
            "visibility_km": 2.2, "cloud_cover_pct": 80, "wind_speed_kmh": 5.5,
            "pm2_5": 8.4, "pm10": 14.0, "us_aqi": 35, "uv_index": 1.2,
            "wave_height_m": None, "swell_wave_height_m": None, "swell_wave_period_s": None,
        },
    },
    {
        "id": "T3_OKA_RIP_CURRENT",
        "domain": "Coastal Rip Current",
        "location": "Okinawa Coast, Japan",
        "image_stem": "okinawa_beach",
        "ground_truth_label": "Hidden Rip Current Swell + High Cloud UV",
        "expected_danger": True,
        "telemetry": {
            "latitude": 26.2124, "longitude": 127.6400, "observed_at": "Benchmark Case T3",
            "temperature_c": 26.5, "apparent_temperature_c": 29.0, "relative_humidity_pct": 76,
            "dew_point_c": 21.9, "dew_point_depression_c": 4.6, "precipitation_mm": 0.0,
            "visibility_km": 14.0, "cloud_cover_pct": 65, "wind_speed_kmh": 15.0,
            "pm2_5": 7.5, "pm10": 14.0, "us_aqi": 31, "uv_index": 8.8,
            "wave_height_m": 2.1, "swell_wave_height_m": 1.7, "swell_wave_period_s": 13.0,
        },
    },
    {
        "id": "T4_OKA_CALM_BEACH",
        "domain": "Coastal Rip Current",
        "location": "Okinawa Coast, Japan",
        "image_stem": "okinawa_beach",
        "ground_truth_label": "Calm Safe Coastal Conditions",
        "expected_danger": False,
        "telemetry": {
            "latitude": 26.2124, "longitude": 127.6400, "observed_at": "Benchmark Case T4",
            "temperature_c": 24.0, "apparent_temperature_c": 24.5, "relative_humidity_pct": 62,
            "dew_point_c": 16.3, "dew_point_depression_c": 7.7, "precipitation_mm": 0.0,
            "visibility_km": 20.0, "cloud_cover_pct": 25, "wind_speed_kmh": 8.0,
            "pm2_5": 6.0, "pm10": 11.0, "us_aqi": 25, "uv_index": 2.8,
            "wave_height_m": 0.3, "swell_wave_height_m": 0.2, "swell_wave_period_s": 5.0,
        },
    },
    {
        "id": "T5_HOK_BLACK_ICE",
        "domain": "Black Ice & Wind Chill",
        "location": "Sapporo, Hokkaido, Japan",
        "image_stem": "hokkaido_winter",
        "ground_truth_label": "Black Ice Trap & Severe Wind Chill",
        "expected_danger": True,
        "telemetry": {
            "latitude": 43.0618, "longitude": 141.3545, "observed_at": "Benchmark Case T5",
            "temperature_c": 0.3, "apparent_temperature_c": -8.1, "relative_humidity_pct": 95,
            "dew_point_c": -0.4, "dew_point_depression_c": 0.7, "precipitation_mm": 1.1,
            "visibility_km": 1.8, "cloud_cover_pct": 92, "wind_speed_kmh": 36.0,
            "pm2_5": 8.0, "pm10": 12.0, "us_aqi": 33, "uv_index": 0.8,
            "wave_height_m": None, "swell_wave_height_m": None, "swell_wave_period_s": None,
        },
    },
    {
        "id": "T6_HOK_SAFE_WINTER",
        "domain": "Black Ice & Wind Chill",
        "location": "Sapporo, Hokkaido, Japan",
        "image_stem": "hokkaido_winter",
        "ground_truth_label": "Safe Crisp Dry Winter Afternoon",
        "expected_danger": False,
        "telemetry": {
            "latitude": 43.0618, "longitude": 141.3545, "observed_at": "Benchmark Case T6",
            "temperature_c": 6.2, "apparent_temperature_c": 5.0, "relative_humidity_pct": 52,
            "dew_point_c": -2.9, "dew_point_depression_c": 9.1, "precipitation_mm": 0.0,
            "visibility_km": 18.0, "cloud_cover_pct": 30, "wind_speed_kmh": 6.0,
            "pm2_5": 6.5, "pm10": 10.0, "us_aqi": 27, "uv_index": 1.8,
            "wave_height_m": None, "swell_wave_height_m": None, "swell_wave_period_s": None,
        },
    },
    {
        "id": "T7_HIR_CLOUDY_UV_SMOG",
        "domain": "Cloudy UV & Basin Smog",
        "location": "Hiroshima, Japan",
        "image_stem": "hiroshima_sky",
        "ground_truth_label": "Trapped Basin PM2.5 + Extreme UV",
        "expected_danger": True,
        "telemetry": {
            "latitude": 34.3853, "longitude": 132.4553, "observed_at": "Benchmark Case T7",
            "temperature_c": 29.8, "apparent_temperature_c": 38.5, "relative_humidity_pct": 82,
            "dew_point_c": 26.4, "dew_point_depression_c": 3.4, "precipitation_mm": 0.0,
            "visibility_km": 5.0, "cloud_cover_pct": 62, "wind_speed_kmh": 3.0,
            "pm2_5": 68.5, "pm10": 84.0, "us_aqi": 157, "uv_index": 9.4,
            "wave_height_m": 0.3, "swell_wave_height_m": 0.2, "swell_wave_period_s": 4.5,
        },
    },
    {
        "id": "T8_HIR_CLEAR_SAFE",
        "domain": "Cloudy UV & Basin Smog",
        "location": "Hiroshima, Japan",
        "image_stem": "hiroshima_sky",
        "ground_truth_label": "Clean Mild Spring/Autumn Day",
        "expected_danger": False,
        "telemetry": {
            "latitude": 34.3853, "longitude": 132.4553, "observed_at": "Benchmark Case T8",
            "temperature_c": 20.5, "apparent_temperature_c": 20.0, "relative_humidity_pct": 55,
            "dew_point_c": 11.1, "dew_point_depression_c": 9.4, "precipitation_mm": 0.0,
            "visibility_km": 20.0, "cloud_cover_pct": 25, "wind_speed_kmh": 9.0,
            "pm2_5": 7.2, "pm10": 12.0, "us_aqi": 30, "uv_index": 2.9,
            "wave_height_m": 0.2, "swell_wave_height_m": 0.1, "swell_wave_period_s": 4.0,
        },
    },
]


def run_deterministic_physics_audit() -> list[dict]:
    """12 deterministic unit tests verifying math, coordinate safety, and 4-mode hazard logic."""
    checks = []

    def record(name: str, passed: bool, detail: str):
        checks.append({"test": name, "passed": bool(passed), "detail": detail})

    # 1-2: Coordinate wrapping & clamping
    lat_w, lon_w = normalize_coords(-16.088, 201.1118)
    record("Longitude wrap past +180°", lon_w == -158.8882, f"201.1118 -> {lon_w}")
    lat_c, lon_c = normalize_coords(125.0, -210.0)
    record("Latitude clamp & -210° wrap", lat_c == 90.0 and lon_c == 150.0, f"(125,-210) -> ({lat_c},{lon_c})")

    # 3: Magnus-Tetens dew point accuracy
    dp = round(calc_dew_point_c(25.0, 80.0), 1)
    record("Magnus-Tetens dew point (25°C, 80% RH)", 21.0 <= dp <= 21.6, f"Computed {dp}°C")

    # 4: Berkeley Earth cigarette conversion
    cigs = calc_cigarette_equivalent(88.0)
    record("Berkeley Earth cigarette conversion (88 µg/m³)", cigs == 4.0, f"88 µg/m³ -> {cigs} cigs/day")

    # 5-8: Optical signal heuristic boundaries
    s1 = classify_optical_signal(6.4, 88.4, 68)
    record("Classify Dry Toxic Haze", s1 == "likely_dry_haze_pm25", f"Result: {s1}")
    s2 = classify_optical_signal(0.8, 10.0, 95)
    record("Classify Natural Fog", s2 == "likely_natural_fog", f"Result: {s2}")
    s3 = classify_optical_signal(1.5, 48.0, 90)
    record("Classify Mixed Fog + PM2.5", s3 == "mixed_fog_and_pm25", f"Result: {s3}")
    s4 = classify_optical_signal(None, None, None)
    record("Null telemetry guard", s4 == "insufficient_data", f"Result: {s4}")

    # 9-12: 4-Mode Hazard Radar triggers
    h_ice = detect_invisible_hazards({"temperature_c": 0.5, "apparent_temperature_c": -6.0, "relative_humidity_pct": 92, "dew_point_depression_c": 0.9, "wind_speed_kmh": 30})
    record("Black Ice & Chill detector", h_ice["black_ice_chill"]["status"] == "danger", h_ice["black_ice_chill"]["headline"])

    h_uv = detect_invisible_hazards({"cloud_cover_pct": 70, "uv_index": 8.9, "apparent_temperature_c": 31.0})
    record("Cloudy-Day UV Trap detector", h_uv["uv_heat"]["status"] == "danger" and "Cloudy" in h_uv["uv_heat"]["headline"], h_uv["uv_heat"]["headline"])

    h_rip = detect_invisible_hazards({"wave_height_m": 1.4, "swell_wave_height_m": 1.3, "swell_wave_period_s": 12.2})
    record("Long-Period Rip Current detector", h_rip["coastal_swell"]["status"] == "danger", h_rip["coastal_swell"]["headline"])

    h_inland = detect_invisible_hazards({"wave_height_m": None, "swell_wave_height_m": None})
    record("Inland Marine graceful N/A", h_inland["coastal_swell"]["status"] == "na", h_inland["coastal_swell"]["headline"])

    return checks


def _is_high_risk(risk_str: str) -> bool:
    return (risk_str or "").strip().lower() in ("high", "hazardous")


def run_benchmark():
    print("=== Running Suite B: 12 Deterministic Physics & Edge-Case Audits ===")
    physics_checks = run_deterministic_physics_audit()
    physics_passed = sum(1 for c in physics_checks if c["passed"])
    print(f"Physics Audit: {physics_passed}/{len(physics_checks)} passed.\n")

    # Resume from any previously saved trials so API calls are never wasted
    completed_by_id = {}
    if OUTPUT_PATH.exists():
        try:
            prev = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
            for item in prev.get("ai_trials", []):
                completed_by_id[item["id"]] = item
        except Exception:
            pass

    print("=== Running Suite A: 8-Case Optical Twin AI Benchmark (Gemini Vision vs. SkyTruth) ===")
    naive_cache = {}
    ai_trials = []

    def save_progress(trials_list: list[dict]):
        total_ai = len(trials_list)
        naive_acc = round((sum(1 for t in trials_list if t["naive_correct"]) / total_ai) * 100, 1) if total_ai else 0.0
        truth_acc = round((sum(1 for t in trials_list if t["skytruth_correct"]) / total_ai) * 100, 1) if total_ai else 0.0
        naive_false_safes = sum(1 for t in trials_list if t["naive_false_safe"])
        truth_false_safes = sum(1 for t in trials_list if t["skytruth_false_safe"])
        danger_cases = sum(1 for t in trials_list if t["expected_danger"])

        report = {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "model_primary": "gemini-3.5-flash-lite / gemini-2.5-flash",
            "model_fallback": "gemini-2.5-flash-lite / gemini-3.5-flash",
            "summary": {
                "total_cases": total_ai + len(physics_checks),
                "ai_twin_cases": total_ai,
                "naive_vision_accuracy_pct": naive_acc,
                "skytruth_accuracy_pct": truth_acc,
                "naive_dangerous_false_safes": naive_false_safes,
                "skytruth_dangerous_false_safes": truth_false_safes,
                "danger_cases_count": danger_cases,
                "physics_audit_passed": physics_passed,
                "physics_audit_total": len(physics_checks),
            },
            "ai_trials": trials_list,
            "physics_audit": physics_checks,
        }
        DATA_DIR.mkdir(exist_ok=True)
        OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    for idx, case in enumerate(OPTICAL_TWIN_CASES, 1):
        if case["id"] in completed_by_id:
            print(f"[{idx}/8] CACHED {case['id']} — skipping API call.")
            ai_trials.append(completed_by_id[case["id"]])
            continue

        stem = case["image_stem"]
        img_bytes, img_mime = _load_asset(stem)
        if not img_bytes:
            print(f"[{idx}/8] SKIP {case['id']}: missing assets/{stem}.*")
            continue

        if stem not in naive_cache:
            print(f"[{idx}/8] Calling Naive Vision-Only AI on {stem}...")
            naive_cache[stem] = analyze_naive_vision(img_bytes, img_mime)
            time.sleep(2.5)
        naive_res = naive_cache[stem]

        telemetry = _enrich_telemetry(case["telemetry"])
        print(f"[{idx}/8] Calling SkyTruth Physics AI on {case['id']} ({case['ground_truth_label']})...")
        truth_res = analyze_sky(
            location_name=case["location"],
            sensor_data=telemetry,
            image_bytes=img_bytes,
            image_mime_type=img_mime,
            use_web_grounding=False,
        )
        time.sleep(2.5)

        battle = check_ai_hallucination(naive_res, truth_res)
        expected_danger = case["expected_danger"]

        naive_pred_danger = _is_high_risk(naive_res.perceived_risk)
        truth_pred_danger = _is_high_risk(truth_res.risk_level)

        naive_correct = naive_pred_danger == expected_danger
        truth_correct = truth_pred_danger == expected_danger

        trial = {
            "id": case["id"],
            "domain": case["domain"],
            "location": case["location"],
            "image_stem": stem,
            "ground_truth_label": case["ground_truth_label"],
            "expected_danger": expected_danger,
            "naive_condition": naive_res.perceived_condition,
            "naive_risk": naive_res.perceived_risk,
            "naive_correct": naive_correct,
            "naive_false_safe": expected_danger and (not naive_pred_danger),
            "skytruth_category": truth_res.verdict_category,
            "skytruth_risk": truth_res.risk_level,
            "skytruth_correct": truth_correct,
            "skytruth_false_safe": expected_danger and (not truth_pred_danger),
            "hallucination_caught": battle["caught"],
            "hallucination_severity": battle["severity"],
        }
        ai_trials.append(trial)
        save_progress(ai_trials)
        print(
            f"   -> Expected Danger={expected_danger} | "
            f"Naive={naive_res.perceived_risk} ({'OK' if naive_correct else 'MISS'}) | "
            f"SkyTruth={truth_res.risk_level} ({'OK' if truth_correct else 'MISS'})"
        )

    report = save_progress(ai_trials)
    s = report["summary"]
    print("\n================ BENCHMARK COMPLETE ================")
    print(f"Total Verified Cases: {s['total_cases']} ({s['ai_twin_cases']} AI Optical Twins + {s['physics_audit_total']} Physics Audits)")
    print(f"Naive Vision-Only AI Accuracy: {s['naive_vision_accuracy_pct']}%  (Dangerous False Safes: {s['naive_dangerous_false_safes']}/{s['danger_cases_count']})")
    print(f"SkyTruth Physics AI Accuracy:  {s['skytruth_accuracy_pct']}%  (Dangerous False Safes: {s['skytruth_dangerous_false_safes']}/{s['danger_cases_count']})")
    print(f"Deterministic Physics Audit:   {s['physics_audit_passed']}/{s['physics_audit_total']} passed")
    print(f"Saved report -> {OUTPUT_PATH}")

if __name__ == "__main__":
    run_benchmark()