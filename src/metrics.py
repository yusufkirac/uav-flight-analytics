"""Mesafe, hız, irtifa, süre ve batarya metrikleri."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_008.8
CLIMB_SMOOTH_WINDOW = 5  # tırmanış hesabı öncesi medyan filtre penceresi
CLIMB_HYSTERESIS_M = 1.0  # bu değerden küçük irtifa dalgalanmaları tırmanış sayılmaz
RANGE_RESERVE_PCT = 10.0  # menzil tahmininde ayrılan batarya rezervi


def haversine_m(lat1, lon1, lat2, lon2):
    """İki nokta arasındaki büyük daire mesafesi (metre). Skaler ve vektör girdi destekler."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = phi2 - phi1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Türetilmiş sütunları ekler (girdi değişmez).

    Eklenenler: ``dt_s, elapsed_s, step_distance_m, cumulative_distance_m,
    vertical_speed_ms, accel_ms2, battery_drop_pct_s``.
    """
    out = df.copy()
    ts = out["timestamp"]
    dt = ts.diff().dt.total_seconds().fillna(0.0)
    safe_dt = dt.where(dt > 0)
    out["dt_s"] = dt
    out["elapsed_s"] = (ts - ts.iloc[0]).dt.total_seconds()
    step = haversine_m(out["latitude"].shift(), out["longitude"].shift(), out["latitude"], out["longitude"])
    out["step_distance_m"] = pd.Series(step, index=out.index).fillna(0.0)
    out["cumulative_distance_m"] = out["step_distance_m"].cumsum()
    out["vertical_speed_ms"] = (out["altitude_m"].diff() / safe_dt).fillna(0.0)
    out["accel_ms2"] = (out["speed_ms"].diff() / safe_dt).fillna(0.0)
    out["battery_drop_pct_s"] = (-out["battery_pct"].diff() / safe_dt).fillna(0.0)
    return out


def total_climb_m(altitude: pd.Series) -> float:
    """Toplam tırmanış (m): medyan filtre + histerezisli pozitif irtifa artışı toplamı."""
    smooth = altitude.rolling(CLIMB_SMOOTH_WINDOW, center=True, min_periods=1).median().to_numpy()
    if len(smooth) == 0:
        return 0.0
    climb, ref, climbing = 0.0, smooth[0], False
    for a in smooth[1:]:
        if climbing:
            if a >= ref:
                climb += a - ref
                ref = a
            elif ref - a >= CLIMB_HYSTERESIS_M:  # belirgin alçalma: tırmanış bitti
                climbing, ref = False, a
        elif a < ref:
            ref = a
        elif a - ref >= CLIMB_HYSTERESIS_M:
            climb += a - ref
            ref, climbing = a, True
    return float(climb)


@dataclass(frozen=True)
class FlightMetrics:
    """Uçuş özet metrikleri."""

    samples: int
    duration_s: float
    distance_m: float
    avg_speed_ms: float
    max_speed_ms: float
    max_altitude_m: float
    avg_altitude_m: float
    total_climb_m: float
    battery_start_pct: float
    battery_end_pct: float
    battery_used_pct: float
    estimated_total_range_km: float | None  # %100 → %0 varsayımıyla
    estimated_remaining_range_km: float | None  # bitiş bataryasından, rezerv hariç
    estimated_endurance_min: float | None  # %100 batarya ile tahmini uçuş süresi

    def as_dict(self) -> dict:
        return asdict(self)


def compute_metrics(df: pd.DataFrame) -> FlightMetrics:
    """Temizlenmiş uçuş verisinden özet metrikleri hesaplar."""
    if len(df) < 2:
        raise ValueError("Metrik hesabı için en az 2 satır gerekli.")
    d = add_derived_columns(df)
    duration = float(d["elapsed_s"].iloc[-1])
    distance = float(d["step_distance_m"].sum())
    b0, b1 = float(df["battery_pct"].iloc[0]), float(df["battery_pct"].iloc[-1])
    used = max(b0 - b1, 0.0)

    total_range = remaining = endurance = None
    if used > 0 and distance > 0:
        km_per_pct = distance / 1000.0 / used
        total_range = km_per_pct * 100.0
        remaining = km_per_pct * max(b1 - RANGE_RESERVE_PCT, 0.0)
        endurance = duration / 60.0 / used * 100.0

    return FlightMetrics(
        samples=len(df),
        duration_s=duration,
        distance_m=distance,
        avg_speed_ms=float(df["speed_ms"].mean()),
        max_speed_ms=float(df["speed_ms"].max()),
        max_altitude_m=float(df["altitude_m"].max()),
        avg_altitude_m=float(df["altitude_m"].mean()),
        total_climb_m=total_climb_m(df["altitude_m"]),
        battery_start_pct=b0,
        battery_end_pct=b1,
        battery_used_pct=used,
        estimated_total_range_km=total_range,
        estimated_remaining_range_km=remaining,
        estimated_endurance_min=endurance,
    )
