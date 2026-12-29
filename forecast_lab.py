import requests
import plotly.graph_objects as go
from sensors import normalize_coords


def fetch_hourly_forecast(lat: float, lon: float, hours: int = 48) -> list[dict]:
    """Fetch the next 48 hours of Weather + Air Quality/UV from Open-Meteo."""
    lat, lon = normalize_coords(lat, lon)

    w_res = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m",
            "hourly": "temperature_2m,dew_point_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m",
            "forecast_days": 3,
            "timezone": "auto",
        },
        timeout=10,
    )
    w_res.raise_for_status()
    w_json = w_res.json()

    aq_res = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": "pm2_5,us_aqi,uv_index",
            "forecast_days": 3,
            "timezone": "auto",
        },
        timeout=10,
    )
    aq_res.raise_for_status()
    aq_hourly = aq_res.json().get("hourly", {})

    # Map air quality data by ISO hour string for exact alignment
    aq_map = {}
    aq_times = aq_hourly.get("time", [])
    aq_pm25 = aq_hourly.get("pm2_5", [])
    aq_aqi = aq_hourly.get("us_aqi", [])
    aq_uv = aq_hourly.get("uv_index", [])
    for i, t_str in enumerate(aq_times):
        aq_map[t_str] = (
            aq_pm25[i] if i < len(aq_pm25) else None,
            aq_aqi[i] if i < len(aq_aqi) else None,
            aq_uv[i] if i < len(aq_uv) else None,
        )

    w_hourly = w_json.get("hourly", {})
    times = w_hourly.get("time", [])
    temps = w_hourly.get("temperature_2m", [])
    dews = w_hourly.get("dew_point_2m", [])
    rhs = w_hourly.get("relative_humidity_2m", [])
    feels = w_hourly.get("apparent_temperature", [])
    winds = w_hourly.get("wind_speed_10m", [])

    # Start right at the current local hour instead of midnight
    now_prefix = (w_json.get("current", {}).get("time") or "")[:13]
    start_idx = 0
    if now_prefix:
        for idx, t_str in enumerate(times):
            if t_str[:13] >= now_prefix:
                start_idx = idx
                break

    rows = []
    for i in range(start_idx, min(len(times), start_idx + hours)):
        t_str = times[i]
        temp = temps[i] if i < len(temps) else None
        dew = dews[i] if i < len(dews) else None
        rh = rhs[i] if i < len(rhs) else None
        feel = feels[i] if i < len(feels) else None
        wind = winds[i] if i < len(winds) else None
        pm25, aqi, uv = aq_map.get(t_str, (None, None, None))

        dp_dep = round(temp - dew, 1) if (temp is not None and dew is not None) else None

        # Composite Hazard Score (0 = safest, 100 = most hazardous)
        pm_val = pm25 if pm25 is not None else 0.0
        uv_val = uv if uv is not None else 0.0
        score = min(60.0, (pm_val / 75.0) * 60.0)
        score += min(25.0, max(0.0, uv_val - 3.0) * 4.5)
        if temp is not None and temp <= 2.0 and (rh or 0) >= 80:
            score += 20.0
        elif feel is not None and feel <= -3.0:
            score += 15.0
        if feel is not None and feel >= 36.0:
            score += 20.0
        elif feel is not None and feel >= 32.0:
            score += 10.0

        rows.append(
            {
                "time": t_str,
                "label": t_str.replace("T", " ")[5:],  # MM-DD HH:MM
                "hour_of_day": int(t_str[11:13]) if len(t_str) >= 13 else 12,
                "temperature_c": temp,
                "dew_point_c": dew,
                "dew_point_depression_c": dp_dep,
                "relative_humidity_pct": rh,
                "apparent_temperature_c": feel,
                "wind_speed_kmh": wind,
                "pm2_5": pm25,
                "us_aqi": aqi,
                "uv_index": uv,
                "risk_score": round(min(100.0, score), 1),
            }
        )

    return rows


def find_safe_window(hourly_rows: list[dict], window_hours: int = 3) -> dict | None:
    """Find the safest consecutive 3-hour outdoor window in the next 48 hours."""
    if len(hourly_rows) < window_hours:
        return None

    best_idx = 0
    best_cost = float("inf")

    for i in range(len(hourly_rows) - window_hours + 1):
        chunk = hourly_rows[i : i + window_hours]
        avg_risk = sum(r["risk_score"] for r in chunk) / window_hours
        # Slight penalty for late-night hours (22:00-05:00) so outdoor advice stays practical
        night_penalty = sum(
            8.0 for r in chunk if r["hour_of_day"] < 6 or r["hour_of_day"] >= 22
        ) / window_hours
        total_cost = avg_risk + night_penalty
        if total_cost < best_cost:
            best_cost = total_cost
            best_idx = i

    best_chunk = hourly_rows[best_idx : best_idx + window_hours]
    avg_pm = [r["pm2_5"] for r in best_chunk if r["pm2_5"] is not None]
    avg_uv = [r["uv_index"] for r in best_chunk if r["uv_index"] is not None]

    return {
        "start_time": best_chunk[0]["time"],
        "end_time": best_chunk[-1]["time"],
        "start_label": best_chunk[0]["label"],
        "end_label": best_chunk[-1]["label"],
        "avg_risk_score": round(sum(r["risk_score"] for r in best_chunk) / window_hours, 1),
        "avg_pm2_5": round(sum(avg_pm) / len(avg_pm), 1) if avg_pm else None,
        "avg_uv": round(sum(avg_uv) / len(avg_uv), 1) if avg_uv else None,
    }


def build_physics_radar_chart(
    dp_depression: float | None,
    pm25: float | None,
    location_name: str,
) -> go.Figure:
    """Interactive 2D Atmospheric Physics Quadrant Chart (T - Td vs. PM2.5)."""
    x_raw = dp_depression if dp_depression is not None else 3.0
    y_raw = pm25 if pm25 is not None else 15.0

    # Keep dot visible inside chart bounds while preserving exact values in hover text
    x_plot = max(0.2, min(11.7, float(x_raw)))
    y_plot = max(2.0, min(116.0, float(y_raw)))

    fig = go.Figure()

    # 4 Shaded Physics Quadrants
    quadrants = [
        (0, 2.5, 0, 35, "rgba(56, 189, 248, 0.16)", "NATURAL FOG<br>ZONE", 1.25, 17, "#7dd3fc"),
        (2.5, 12, 0, 35, "rgba(34, 197, 94, 0.12)", "CLEAR / SAFE AIR", 7.25, 17, "#86efac"),
        (0, 2.5, 35, 120, "rgba(251, 146, 60, 0.20)", "MIXED FOG<br>+ SMOG", 1.25, 82, "#fdba74"),
        (2.5, 12, 35, 120, "rgba(248, 113, 113, 0.20)", "DRY TOXIC PM2.5 HAZE<br>(OPTICAL ILLUSION ZONE)", 7.25, 82, "#fca5a5"),
    ]
    for x0, x1, y0, y1, fill, label, tx, ty, tcolor in quadrants:
        fig.add_shape(
            type="rect",
            x0=x0, x1=x1, y0=y0, y1=y1,
            fillcolor=fill,
            line=dict(color="rgba(148,163,184,0.25)", width=1),
            layer="below",
        )
        fig.add_annotation(
            x=tx, y=ty, text=f"<b>{label}</b>",
            showarrow=False, font=dict(size=11, color=tcolor),
        )

    # Threshold dashed lines
    fig.add_vline(x=2.5, line_dash="dash", line_color="rgba(148,163,184,0.55)")
    fig.add_hline(y=35, line_dash="dash", line_color="rgba(248,113,113,0.65)")

    # Target reticle marker for current pin
    fig.add_trace(
        go.Scatter(
            x=[x_plot],
            y=[y_plot],
            mode="markers+text",
            text=[f"  {location_name}"],
            textposition="middle right",
            textfont=dict(color="#f8fafc", size=12),
            marker=dict(
                size=18,
                color="#ef4444" if y_raw >= 35 else "#38bdf8",
                line=dict(color="#ffffff", width=2.5),
                symbol="circle",
            ),
            hovertemplate=(
                f"<b>{location_name}</b><br>"
                f"Dew-Point Depression (T − Td): {x_raw}°C<br>"
                f"PM2.5: {y_raw} µg/m³<extra></extra>"
            ),
            showlegend=False,
        )
    )

    fig.update_layout(
        title="2D Atmospheric Physics Radar (Fog vs. Dry Toxic Haze)",
        xaxis=dict(title="Dew-Point Depression T − Td (°C) — Lower = Higher Moisture", range=[0, 12], gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(title="PM2.5 Concentration (µg/m³)", range=[0, 120], gridcolor="rgba(148,163,184,0.12)"),
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.75)",
        height=390,
        margin=dict(l=55, r=25, t=48, b=50),
    )
    return fig


def build_48h_timeline_chart(hourly_rows: list[dict], safe_window: dict | None) -> go.Figure:
    """Interactive 48-Hour PM2.5 + UV Forecast Timeline with highlighted Safe Window."""
    times = [r["time"] for r in hourly_rows]
    pm25 = [r["pm2_5"] for r in hourly_rows]
    uv = [r["uv_index"] for r in hourly_rows]

    fig = go.Figure()

    if safe_window:
        fig.add_vrect(
            x0=safe_window["start_time"],
            x1=safe_window["end_time"],
            fillcolor="rgba(34, 197, 94, 0.22)",
            line_color="#22c55e",
            line_width=1.5,
            annotation_text="✅ Best 3h Safe Window",
            annotation_position="top left",
            annotation_font=dict(color="#86efac", size=11),
        )

    fig.add_trace(
        go.Scatter(
            x=times,
            y=pm25,
            name="PM2.5 (µg/m³)",
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(248, 113, 113, 0.16)",
            line=dict(color="#f87171", width=2.5),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=times,
            y=uv,
            name="UV Index",
            mode="lines",
            yaxis="y2",
            line=dict(color="#fbbf24", width=2, dash="dot"),
        )
    )

    fig.add_hline(
        y=35,
        line_dash="dash",
        line_color="rgba(248,113,113,0.6)",
        annotation_text="WHO/EPA Caution (35 µg/m³)",
        annotation_font=dict(size=10, color="#fca5a5"),
    )

    fig.update_layout(
        title="48-Hour Air Quality & UV Forecast (Safe Outdoor Window)",
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.0)",
        plot_bgcolor="rgba(15, 23, 42, 0.75)",
        height=350,
        margin=dict(l=55, r=55, t=48, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(title="PM2.5 (µg/m³)", gridcolor="rgba(148,163,184,0.12)"),
        yaxis2=dict(title="UV Index", overlaying="y", side="right", range=[0, 12], showgrid=False),
        xaxis=dict(gridcolor="rgba(148,163,184,0.10)"),
        hovermode="x unified",
    )
    return fig


if __name__ == "__main__":
    for city, lat, lon in [("Bangkok", 13.7563, 100.5018), ("Hiroshima", 34.3853, 132.4553)]:
        print(f"\n=== 48h Forecast Test: {city} ===")
        rows = fetch_hourly_forecast(lat, lon)
        best = find_safe_window(rows)
        print(f"  Hours loaded: {len(rows)} ({rows[0]['label']} -> {rows[-1]['label']})")
        print(f"  Best 3h Safe Window: {best}")