import io
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps, ImageStat


def _load_font(size: int = 16):
    """Load a scalable default font on Pillow 10.1+, with a safe fallback."""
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

    # Low contrast + low saturation + bright veil -> higher optical haze score (0-100)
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

    # Fit panel cleanly while preserving aspect ratio
    max_w, max_h = 480, 380
    scale = min(max_w / img.width, max_h / img.height)
    w, h = max(240, int(img.width * scale)), max(180, int(img.height * scale))
    original = img.resize((w, h), Image.Resampling.LANCZOS)

    # Dehaze-style contrast & saturation boost to reveal hidden sky layers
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

    # Paste both views
    left_x = pad
    right_x = pad + w + gap
    img_y = top_bar
    canvas.paste(original, (left_x, img_y))
    canvas.paste(enhanced, (right_x, img_y))

    # Top labels
    draw.text((left_x, 12), "WHAT YOUR EYES SEE (ORIGINAL)", fill=(226, 232, 240), font=title_font)
    draw.text((right_x, 12), "OPTICAL SCAN (CONTRAST REVEALED)", fill=(56, 189, 248), font=title_font)

    # Bottom optical metrics bar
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


if __name__ == "__main__":
    # Quick self-test with a generated hazy sky gradient (no external file needed yet)
    test_img = Image.new("RGB", (640, 420))
    draw = ImageDraw.Draw(test_img)
    for y in range(420):
        # Pale milky gray-white sky gradient simulating haze
        v = int(185 + (y / 420) * 35)
        draw.line([(0, y), (640, y)], fill=(v, v - 2, v - 6))
    # Faint city skyline silhouette at bottom
    draw.rectangle([60, 310, 140, 420], fill=(160, 162, 168))
    draw.rectangle([160, 270, 250, 420], fill=(152, 155, 162))
    draw.rectangle([300, 295, 410, 420], fill=(158, 160, 165))

    raw_buf = io.BytesIO()
    test_img.save(raw_buf, format="JPEG")
    raw_bytes = raw_buf.getvalue()

    stats = analyze_sky_image(raw_bytes)
    print("Optical metrics:", stats)

    comparison_png = create_haze_comparison(raw_bytes, stats)
    with open("test_haze_output.png", "wb") as f:
        f.write(comparison_png)
    print("Saved test_haze_output.png — click it in Cursor to preview!")