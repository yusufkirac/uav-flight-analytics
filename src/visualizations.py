"""Plotly grafikleri ve token gerektirmeyen OpenStreetMap haritası."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

TEMPLATE = "plotly_dark"
COLOR_LINE = "#4FC3F7"
COLOR_ANOMALY = "#FF1744"
COLOR_MAP_ANOMALY = "#FFC107"
COLOR_START = "#00E676"
COLOR_END = "#FF1744"
GL_THRESHOLD = 5000  # bu satır sayısından sonra WebGL (Scattergl) kullan
MAP_HEIGHT = 650
CHART_HEIGHT = 420


def _anomaly_values(df: pd.DataFrame, anomalies: pd.DataFrame, column: str) -> pd.DataFrame:
    """Anomali zamanlarına karşılık gelen sinyal değerlerini döndürür."""
    if anomalies is None or anomalies.empty:
        return pd.DataFrame(columns=["timestamp", "y", "text"])
    series = df.drop_duplicates("timestamp").set_index("timestamp")[column]
    sel = anomalies[anomalies["timestamp"].isin(series.index)]
    return pd.DataFrame({
        "timestamp": sel["timestamp"].to_numpy(),
        "y": series.reindex(sel["timestamp"]).to_numpy(),
        "text": (sel["type"] + " (" + sel["severity"] + ")").to_numpy(),
    })


def time_series_figure(df: pd.DataFrame, column: str, title: str, y_label: str,
                       anomalies: pd.DataFrame | None = None,
                       hlines: dict[str, float] | None = None) -> go.Figure:
    """Zaman serisi grafiği; anomali noktaları kırmızı işaretlenir."""
    scatter = go.Scattergl if len(df) > GL_THRESHOLD else go.Scatter
    fig = go.Figure()
    fig.add_trace(scatter(x=df["timestamp"], y=df[column], mode="lines", name=y_label,
                          line=dict(color=COLOR_LINE, width=2)))
    pts = _anomaly_values(df, anomalies, column) if anomalies is not None else None
    if pts is not None and not pts.empty:
        fig.add_trace(go.Scatter(
            x=pts["timestamp"], y=pts["y"], mode="markers", name="Anomali", text=pts["text"],
            marker=dict(color=COLOR_ANOMALY, size=10, symbol="x", line=dict(width=1, color="white")),
            hovertemplate="%{text}<br>%{x}<br>%{y:.2f}<extra></extra>",
        ))
    for label, y in (hlines or {}).items():
        fig.add_hline(y=y, line_dash="dash", line_color="#FFA726",
                      annotation_text=label, annotation_position="top left")
    fig.update_layout(template=TEMPLATE, title=title, xaxis_title="Zaman", yaxis_title=y_label,
                      height=CHART_HEIGHT, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.1, x=1, xanchor="right"), hovermode="x unified")
    return fig


def altitude_figure(df: pd.DataFrame, anomalies: pd.DataFrame | None = None) -> go.Figure:
    return time_series_figure(df, "altitude_m", "İrtifa – Zaman", "İrtifa (m)", anomalies)


def speed_figure(df: pd.DataFrame, anomalies: pd.DataFrame | None = None) -> go.Figure:
    return time_series_figure(df, "speed_ms", "Hız – Zaman", "Hız (m/s)", anomalies)


def battery_figure(df: pd.DataFrame, anomalies: pd.DataFrame | None = None,
                   warning_pct: float = 20.0, critical_pct: float = 10.0) -> go.Figure:
    fig = time_series_figure(df, "battery_pct", "Batarya – Zaman", "Batarya (%)", anomalies,
                             hlines={f"Uyarı %{warning_pct:g}": warning_pct,
                                     f"Kritik %{critical_pct:g}": critical_pct})
    fig.update_yaxes(range=[0, 105])
    return fig


def compute_map_view(lat: pd.Series, lon: pd.Series) -> tuple[dict[str, float], float]:
    """Rota sınırlarından harita merkezi ve yaklaşık zoom seviyesi."""
    lat_min, lat_max = float(lat.min()), float(lat.max())
    lon_min, lon_max = float(lon.min()), float(lon.max())
    center = {"lat": (lat_min + lat_max) / 2, "lon": (lon_min + lon_max) / 2}
    span = max(lat_max - lat_min, (lon_max - lon_min) * np.cos(np.radians(center["lat"])), 1e-5)
    zoom = float(np.clip(np.log2(360.0 / span) - 1.2, 1.0, 18.0))
    return center, zoom


def route_map(df: pd.DataFrame, anomalies: pd.DataFrame | None = None) -> go.Figure:
    """GPS rotası: hıza göre renkli, başlangıç yeşil, bitiş kırmızı, anomaliler ayrı."""
    center, zoom = compute_map_view(df["latitude"], df["longitude"])
    fig = go.Figure()
    fig.add_trace(go.Scattermapbox(
        lat=df["latitude"], lon=df["longitude"], mode="lines", name="Rota",
        line=dict(width=2, color="rgba(200,200,200,0.5)"), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scattermapbox(
        lat=df["latitude"], lon=df["longitude"], mode="markers", name="Hız",
        marker=dict(size=6, color=df["speed_ms"], colorscale="Turbo", showscale=True,
                    colorbar=dict(title="Hız (m/s)", thickness=14)),
        customdata=np.column_stack([df["altitude_m"], df["battery_pct"]]),
        text=df["timestamp"].dt.strftime("%H:%M:%S"),
        hovertemplate="%{text}<br>Hız: %{marker.color:.1f} m/s<br>İrtifa: %{customdata[0]:.0f} m"
                      "<br>Batarya: %{customdata[1]:.0f}%<extra></extra>"))
    if anomalies is not None and not anomalies.empty:
        sel = anomalies[anomalies["row_index"].between(0, len(df) - 1)]
        rows = df.iloc[sel["row_index"].to_numpy()]
        fig.add_trace(go.Scattermapbox(
            lat=rows["latitude"], lon=rows["longitude"], mode="markers", name="Anomali",
            marker=dict(size=13, color=COLOR_MAP_ANOMALY),
            text=(sel["type"] + " – " + sel["severity"]).to_numpy(),
            hovertemplate="%{text}<extra></extra>"))
    first, last = df.iloc[0], df.iloc[-1]
    for row, name, color in ((first, "Başlangıç", COLOR_START), (last, "Bitiş", COLOR_END)):
        fig.add_trace(go.Scattermapbox(
            lat=[row["latitude"]], lon=[row["longitude"]], mode="markers", name=name,
            marker=dict(size=16, color=color), hovertemplate=name + "<extra></extra>"))
    fig.update_layout(
        template=TEMPLATE, mapbox=dict(style="open-street-map", center=center, zoom=zoom),
        height=MAP_HEIGHT, margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(orientation="h", y=1.02, x=0))
    return fig
