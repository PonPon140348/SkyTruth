import io
import textwrap
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps, ImageStat


def _load_font(size: int = 16):
    """Load Pillow's bundled scalable font (>=10.1) with a safe fallback."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def analyze_sky_image(image_bytes: bytes) -> dict:
    """Extract optical visibility and haze metrics from a sky photo using Pillow."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    sample = img.copy()
    sample.thumbnail((800, 800))

    gray = sample.convert("L")
    gray_stat = ImageStat.Stat(gray)
    mean_brightness = round(gray_stat.mean[0], 1)
    contrast_std = round(gray_stat.stddev[0], 1)

    hsv = sample.convert("HSV")
    hsv_stat = ImageStat.Stat(hsv)
    mean_sat_raw = hsv_stat.mean[1]
    saturation_pct = round((mean_sat_raw / 255.0) * 100, 1)

    rgb_stat = ImageStat.Stat(sample)
    r_mean, g_mean, b_mean = rgb_stat.mean

    if r_mean - b_mean > 14:
        color_cast = "Warm / Dusty Tint"
    elif b_mean - r_mean > 14:
        color_cast = "Cool / Clear Blue Cast"
    else:
        color_cast = "Neutral White / Gray Veil"

    low_contrast = max(0.0, min(1.0, 1.0 - (contrast_std / 65.0)))
    low_saturation = max(0.0, min(1.0, 1.0 - (mean_sat_raw / 110.0)))
    brightness_factor = max(0.0, min(1.0, mean_brightness / 210.0))

    haze_index = round(
        (0.50 * low_contrast + 0.35 * low_saturation + 0.15 * brightness_factor) * 100
    )

    if haze_index >= 70:
        haze_label = "Heavy Optical Veil"
    elif haze_index >= 45:
        haze_label = "Moderate Haze / Soft Contrast"
    else:
        haze_label = "Clear / High Contrast"

    return {
        "optical_haze_index": haze_index,
        "haze_label": haze_label,
        "contrast_std": contrast_std,
        "saturation_pct": saturation_pct,
        "brightness_pct": round((mean_brightness / 255.0) * 100, 1),
        "color_cast": color_cast,
    }


def create_haze_comparison(image_bytes: bytes, metrics: dict | None = None) -> bytes:
    """Create a side-by-side Original vs. Contrast-Revealed optical scan PNG."""
    if metrics is None:
        metrics = analyze_sky_image(image_bytes)

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = ImageOps.exif_transpose(img)

    max_w, max_h = 480, 380
    scale = min(max_w / img.width, max_h / img.height)
    w, h = max(240, int(img.width * scale)), max(180, int(img.height * scale))
    original = img.resize((w, h), Image.Resampling.LANCZOS)

    enhanced = ImageOps.autocontrast(original, cutoff=3)
    enhanced = ImageEnhance.Contrast(enhanced).enhance(1.35)
    enhanced = ImageEnhance.Color(enhanced).enhance(1.20)

    pad = 14
    gap = 14
    top_bar = 40
    bottom_bar = 54

    canvas_w = pad * 2 + w * 2 + gap
    canvas_h = top_bar + h + bottom_bar + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    title_font = _load_font(15)
    stat_font = _load_font(14)

    left_x = pad
    right_x = pad + w + gap
    img_y = top_bar
    canvas.paste(original, (left_x, img_y))
    canvas.paste(enhanced, (right_x, img_y))

    draw.text((left_x, 12), "WHAT YOUR EYES SEE (ORIGINAL)", fill=(226, 232, 240), font=title_font)
    draw.text((right_x, 12), "OPTICAL SCAN (CONTRAST REVEALED)", fill=(56, 189, 248), font=title_font)

    bar_y = top_bar + h + 16
    score = metrics["optical_haze_index"]
    score_color = (248, 113, 113) if score >= 70 else (251, 191, 36) if score >= 45 else (74, 222, 128)

    summary_line = (
        f"Optical Haze Index: {score}/100 ({metrics['haze_label']})   |   "
        f"Contrast: {metrics['contrast_std']}   |   "
        f"Saturation: {metrics['saturation_pct']}%   |   "
        f"Tint: {metrics['color_cast']}"
    )
    draw.text((pad, bar_y), summary_line, fill=score_color, font=stat_font)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def _clean_ascii(text: str) -> str:
    """Keep text crisp in Pillow's bundled font by normalizing unicode dashes/symbols."""
    replacements = {
        "—": "-",
        "–": "-",
        "−": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "°": " deg ",
        "µ": "u",
        "³": "3",
        "≈": "~",
        "•": "-",
    }
    out = str(text or "")
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out.encode("ascii", "ignore").decode("ascii").strip()


def create_alert_card(
    location_name: str,
    verdict_headline: str,
    verdict_category: str,
    risk_level: str,
    blind_spot_text: str,
    actions: list[str],
    telemetry: dict,
    hallucination: dict | None = None,
    safe_window: dict | None = None,
    image_bytes: bytes | None = None,
) -> bytes:
    """Generate a 1080x1080 mobile-ready Shareable Family Alert Card PNG."""
    W, H = 1080, 1080
    bg = (10, 15, 28)
    card_bg = (20, 30, 50)
    border_col = (51, 65, 85)

    risk_low = (risk_level or "moderate").lower()
    if "hazard" in risk_low or "high" in risk_low:
        accent = (239, 68, 68)
        badge_bg = (127, 29, 29)
    elif "moderate" in risk_low:
        accent = (245, 158, 11)
        badge_bg = (120, 53, 15)
    else:
        accent = (34, 197, 94)
        badge_bg = (20, 83, 45)

    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)

    # Top accent bar
    draw.rectangle([0, 0, W, 14], fill=accent)

    f_brand = _load_font(22)
    f_title = _load_font(38)
    f_sub = _load_font(22)
    f_badge = _load_font(20)
    f_sec = _load_font(20)
    f_body = _load_font(22)
    f_metric_lbl = _load_font(17)
    f_metric_val = _load_font(28)
    f_foot = _load_font(18)

    pad = 48

    # Header brand + risk pill
    draw.text((pad, 36), "SKYTRUTH // INVISIBLE HAZARD ALERT", fill=(56, 189, 248), font=f_brand)

    badge_text = f"RISK: {_clean_ascii(risk_level).upper()}"
    bbox = draw.textbbox((0, 0), badge_text, font=f_badge)
    bw = (bbox[2] - bbox[0]) + 34
    draw.rounded_rectangle([W - pad - bw, 30, W - pad, 68], radius=18, fill=badge_bg, outline=accent, width=2)
    draw.text((W - pad - bw + 17, 37), badge_text, fill=(255, 255, 255), font=f_badge)

    # Optional cropped photo thumbnail on top-right
    has_thumb = False
    thumb_w, thumb_h = 250, 165
    text_max_chars = 36
    if image_bytes:
        try:
            thumb = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            thumb = ImageOps.exif_transpose(thumb)
            thumb = ImageOps.fit(thumb, (thumb_w, thumb_h), Image.Resampling.LANCZOS)
            tx, ty = W - pad - thumb_w, 92
            draw.rounded_rectangle([tx - 3, ty - 3, tx + thumb_w + 3, ty + thumb_h + 3], radius=10, outline=accent, width=2)
            canvas.paste(thumb, (tx, ty))
            has_thumb = True
            text_max_chars = 28
        except Exception:
            has_thumb = False

    # Location + Verdict Headline
    y = 92
    draw.text((pad, y), _clean_ascii(location_name).upper()[:42], fill=(148, 163, 184), font=f_sub)
    y += 34

    headline_lines = textwrap.wrap(_clean_ascii(verdict_headline), width=text_max_chars)[:3]
    for line in headline_lines:
        draw.text((pad, y), line, fill=(248, 250, 252), font=f_title)
        y += 46

    y = max(y + 10, 276 if has_thumb else y + 10)
    draw.text((pad, y), f"Detected: {_clean_ascii(verdict_category)}", fill=accent, font=f_sub)
    y += 40

    # Hallucination Caught Banner (if triggered)
    if hallucination and hallucination.get("caught"):
        draw.rounded_rectangle([pad, y, W - pad, y + 64], radius=12, fill=(95, 20, 30), outline=(248, 113, 113), width=2)
        h_line = f"[!] AI HALLUCINATION CAUGHT: {_clean_ascii(hallucination.get('severity', ''))}"
        draw.text((pad + 18, y + 18), h_line[:70], fill=(254, 202, 202), font=f_sec)
        y += 82

    # 4 Key Physics Metric Tiles
    pm25 = telemetry.get("pm2_5")
    cigs = telemetry.get("cigarettes_per_day")
    dp_dep = telemetry.get("dew_point_depression_c")
    temp = telemetry.get("temperature_c")
    feels = telemetry.get("apparent_temperature_c")
    uv = telemetry.get("uv_index")
    wave = telemetry.get("wave_height_m")
    swell_p = telemetry.get("swell_wave_period_s")

    tiles = [
        ("PM2.5 / CIGARETTES", f"{pm25 if pm25 is not None else '-'} ug/m3", f"~{cigs} cigs/day" if cigs is not None else "No AQ data"),
        ("DEW-POINT (T - Td)", f"{dp_dep if dp_dep is not None else '-'} C", f"RH {telemetry.get('relative_humidity_pct', '-')}%"),
        ("TEMP / UV INDEX", f"{temp if temp is not None else '-'} C", f"Feels {feels}C | UV {uv}"),
        ("COASTAL SWELL", f"{wave} m" if wave is not None else "Inland", f"Period {swell_p}s" if swell_p is not None else "No ocean grid"),
    ]

    gap = 16
    tile_w = (W - pad * 2 - gap * 3) // 4
    tile_h = 122
    for idx, (lbl, val, sub) in enumerate(tiles):
        tx = pad + idx * (tile_w + gap)
        draw.rounded_rectangle([tx, y, tx + tile_w, y + tile_h], radius=12, fill=card_bg, outline=border_col, width=1)
        draw.text((tx + 14, y + 14), lbl, fill=(148, 163, 184), font=f_metric_lbl)
        draw.text((tx + 14, y + 46), _clean_ascii(val)[:13], fill=(248, 250, 252), font=f_metric_val)
        draw.text((tx + 14, y + 88), _clean_ascii(sub)[:20], fill=(56, 189, 248), font=f_metric_lbl)
    y += tile_h + 24

    # Blind-Spot Explanation Box
    bs_lines = textwrap.wrap(_clean_ascii(blind_spot_text), width=74)[:4]
    bs_box_h = 56 + len(bs_lines) * 30
    draw.rounded_rectangle([pad, y, W - pad, y + bs_box_h], radius=12, fill=card_bg, outline=border_col, width=1)
    draw.text((pad + 18, y + 14), "WHY EYES MISS THIS BLIND SPOT", fill=(56, 189, 248), font=f_sec)
    by = y + 46
    for line in bs_lines:
        draw.text((pad + 18, by), line, fill=(226, 232, 240), font=f_body)
        by += 30
    y += bs_box_h + 22

    # Immediate Actions Box
    clean_actions = [_clean_ascii(a) for a in (actions or [])[:3]]
    act_box_h = 56 + max(1, len(clean_actions)) * 42
    draw.rounded_rectangle([pad, y, W - pad, y + act_box_h], radius=12, fill=card_bg, outline=accent, width=2)
    draw.text((pad + 18, y + 14), "DO THIS RIGHT NOW", fill=accent, font=f_sec)
    ay = y + 48
    for i, act in enumerate(clean_actions, 1):
        wrapped = textwrap.wrap(f"{i}. {act}", width=72)[0]
        draw.text((pad + 18, ay), wrapped, fill=(248, 250, 252), font=f_body)
        ay += 40
    y += act_box_h + 20

    # Safe Window Strip (if 48h forecast available)
    if safe_window and y + 66 < H - 50:
        draw.rounded_rectangle([pad, y, W - pad, y + 58], radius=12, fill=(16, 55, 38), outline=(34, 197, 94), width=1)
        sw_text = (
            f"BEST 3H SAFE OUTDOOR WINDOW: {safe_window['start_label']} to {safe_window['end_label']}  "
            f"(Avg PM2.5: {safe_window.get('avg_pm2_5', '-')} ug/m3)"
        )
        draw.text((pad + 18, y + 17), _clean_ascii(sw_text)[:78], fill=(134, 239, 172), font=f_sec)

    # Footer
    obs = _clean_ascii(telemetry.get("observed_at", ""))
    draw.line([(pad, H - 56), (W - pad, H - 56)], fill=border_col, width=1)
    draw.text(
        (pad, H - 42),
        f"Verified via Open-Meteo Physics + Gemini  |  {obs[:48]}",
        fill=(148, 163, 184),
        font=f_foot,
    )

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    # Quick self-test for both optical comparison and Shareable Family Alert Card
    test_img = Image.new("RGB", (640, 420))
    draw = ImageDraw.Draw(test_img)
    for row in range(420):
        v = int(185 + (row / 420) * 35)
        draw.line([(0, row), (640, row)], fill=(v, v - 2, v - 6))
    draw.rectangle([60, 310, 140, 420], fill=(160, 162, 168))
    draw.rectangle([160, 270, 250, 420], fill=(152, 155, 162))

    raw_buf = io.BytesIO()
    test_img.save(raw_buf, format="JPEG")
    raw_bytes = raw_buf.getvalue()

    stats = analyze_sky_image(raw_bytes)
    print("Optical metrics:", stats)

    card_png = create_alert_card(
        location_name="Bangkok, Thailand",
        verdict_headline="Toxic PM2.5 Haze - Not Natural Morning Fog",
        verdict_category="Toxic PM2.5 Haze",
        risk_level="High",
        blind_spot_text=(
            "Low dew-point saturation (T-Td = 6.4 C) rules out natural fog. "
            "The milky skyline is suspended fine particulate pollution (~4.0 cigarettes/day)."
        ),
        actions=[
            "Wear a fitted N95/KF94 mask outdoors.",
            "Keep windows closed and run HEPA air purifier.",
            "Move outdoor exercise to the next safe window.",
        ],
        telemetry={
            "pm2_5": 88.4,
            "cigarettes_per_day": 4.0,
            "dew_point_depression_c": 6.4,
            "relative_humidity_pct": 68,
            "temperature_c": 27.2,
            "apparent_temperature_c": 29.8,
            "uv_index": 6.2,
            "wave_height_m": None,
            "swell_wave_period_s": None,
            "observed_at": "Crisis Snapshot - Dry Season Peak",
        },
        hallucination={"caught": True, "severity": "DANGEROUS FALSE SAFE"},
        safe_window={"start_label": "12-30 14:00", "end_label": "12-30 16:00", "avg_pm2_5": 24.5},
        image_bytes=raw_bytes,
    )
    with open("test_alert_card.png", "wb") as f:
        f.write(card_png)
    print("Saved test_alert_card.png — click it in Cursor to inspect your Family Alert Card!")