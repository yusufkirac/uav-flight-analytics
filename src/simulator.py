"""Gerçekçi sahte İHA uçuş verisi üreticisi.

Fazlar: kalkış → tırmanış → seyir (waypoint rotası) → alçalış → iniş.
Konum, hız profilinin entegrasyonundan türetilir; bu yüzden hız ile
GPS'ten hesaplanan mesafe birbiriyle tutarlıdır.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

METERS_PER_DEG_LAT = 111_320.0


@dataclass(frozen=True)
class SimulationConfig:
    """Simülasyon parametreleri."""

    duration_s: int = 1200
    sample_rate_hz: float = 1.0
    start_lat: float = 41.0082
    start_lon: float = 28.9784
    seed: int = 42
    inject_anomalies: bool = False
    start_time: str = "2025-06-01T09:00:00"
    cruise_altitude_m: float = 100.0
    cruise_speed_ms: float = 12.0
    takeoff_altitude_m: float = 10.0
    n_waypoints: int = 4
    start_battery_pct: float = 100.0
    battery_drain_pct_per_min: float = 3.5
    battery_floor_pct: float = 8.0  # anomalisiz uçuşun bitiş bataryası alt sınırı
    # Faz oranları: kalkış, tırmanış, seyir, alçalış, iniş
    phase_fractions: tuple[float, ...] = (0.05, 0.10, 0.65, 0.15, 0.05)
    # Gürültü standart sapmaları
    gps_noise_m: float = 0.3
    altitude_noise_m: float = 0.3
    speed_noise_ms: float = 0.25
    heading_noise_deg: float = 1.0
    battery_noise_pct: float = 0.03
    # Enjekte edilen anomali büyüklükleri
    battery_drop_pct: float = 12.0
    altitude_jump_m: float = 40.0
    speed_spike_ms: float = 15.0

    def validate(self) -> None:
        if self.duration_s < 60:
            raise ValueError("Uçuş süresi en az 60 saniye olmalı.")
        if not 0.1 <= self.sample_rate_hz <= 10:
            raise ValueError("Örnekleme hızı 0.1–10 Hz aralığında olmalı.")
        if not -90 <= self.start_lat <= 90 or not -180 <= self.start_lon <= 180:
            raise ValueError("Kalkış koordinatı geçersiz.")
        if not 2 <= self.n_waypoints <= 10:
            raise ValueError("Waypoint sayısı 2–10 arasında olmalı.")
        if len(self.phase_fractions) != 5 or abs(sum(self.phase_fractions) - 1.0) > 1e-6:
            raise ValueError("Faz oranları 5 değer olmalı ve toplamı 1 olmalı.")


def _phase_knots(cfg: SimulationConfig) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(cfg.phase_fractions)])


def _build_route(rng: np.random.Generator, n_waypoints: int) -> np.ndarray:
    """Birim ölçekli kapalı rota (başlangıç → waypoint'ler → başlangıç)."""
    angles = np.sort(rng.uniform(0.3, 2 * np.pi - 0.3, n_waypoints))
    radii = rng.uniform(0.6, 1.0, n_waypoints)
    wps = np.column_stack([0.7 + radii * np.cos(angles + np.pi), radii * np.sin(angles + np.pi)])
    origin = np.zeros((1, 2))
    return np.vstack([origin, wps, origin])  # sütunlar: doğu, kuzey


def _position_along_route(route: np.ndarray, progress: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """0..1 ilerlemeye karşılık (x, y, rota yönü [derece]) döndürür."""
    seg = np.diff(route, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    s = progress * cum[-1]
    x = np.interp(s, cum, route[:, 0])
    y = np.interp(s, cum, route[:, 1])
    idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    heading = np.degrees(np.arctan2(seg[idx, 0], seg[idx, 1])) % 360.0
    return x, y, heading


def _inject_anomalies(
    cfg: SimulationConfig, rng: np.random.Generator, alt: np.ndarray, spd: np.ndarray, bat: np.ndarray
) -> dict[str, int]:
    """Seyir fazında üç tip anomali enjekte eder; indeksleri döndürür."""
    n = len(alt)
    bounds = {"battery_drop": (0.25, 0.38), "altitude_jump": (0.40, 0.50), "speed_spike": (0.52, 0.62)}
    idx = {k: int(rng.integers(int(n * lo), int(n * hi))) for k, (lo, hi) in bounds.items()}
    bat[idx["battery_drop"]:] = np.clip(bat[idx["battery_drop"]:] - cfg.battery_drop_pct, 0.0, 100.0)
    alt[idx["altitude_jump"]: idx["altitude_jump"] + 2] += cfg.altitude_jump_m
    spd[idx["speed_spike"]] += cfg.speed_spike_ms
    return idx


def simulate_flight(config: SimulationConfig | None = None) -> pd.DataFrame:
    """Sahte uçuş telemetrisi üretir (aynı ``seed`` → aynı çıktı).

    Returns:
        Şema sütunlarına sahip DataFrame. Enjekte edilen anomali satır
        indeksleri ``df.attrs["injected"]`` içinde tutulur.
    """
    cfg = config or SimulationConfig()
    cfg.validate()
    rng = np.random.default_rng(cfg.seed)

    n = int(cfg.duration_s * cfg.sample_rate_hz) + 1
    dt = 1.0 / cfg.sample_rate_hz
    t = np.arange(n) * dt
    frac = t / t[-1]
    knots = _phase_knots(cfg)

    # İrtifa profili
    alt_knots = [0.0, cfg.takeoff_altitude_m, cfg.cruise_altitude_m, cfg.cruise_altitude_m,
                 cfg.takeoff_altitude_m, 0.0]
    alt = np.interp(frac, knots, alt_knots)
    cruise_w = np.interp(frac, knots, [0, 0, 1, 1, 0, 0])
    alt = alt + 3.0 * np.sin(2 * np.pi * t / 120.0) * cruise_w
    alt = np.clip(alt + rng.normal(0, cfg.altitude_noise_m, n), 0.0, None)

    # Hız profili (gerçek / gürültüsüz)
    c = cfg.cruise_speed_ms
    spd_true = np.interp(frac, knots, [0.0, 1.0, 0.7 * c, c, 0.4 * c, 0.0])
    spd_true = spd_true + 1.0 * np.sin(2 * np.pi * t / 90.0 + 1.0) * cruise_w
    spd_true = np.clip(spd_true, 0.0, None)
    spd = np.clip(spd_true + rng.normal(0, cfg.speed_noise_ms, n), 0.0, None)

    # Konum: hız entegrasyonu → rota boyunca ilerleme
    travelled = np.concatenate([[0.0], np.cumsum(spd_true[1:] * dt)])
    total = travelled[-1]
    progress = travelled / total if total > 0 else np.zeros(n)
    route = _build_route(rng, cfg.n_waypoints)
    route_len = float(np.hypot(*np.diff(route, axis=0).T).sum())
    scale = total / route_len  # birim → metre
    x, y, heading = _position_along_route(route, progress)
    east = x * scale + rng.normal(0, cfg.gps_noise_m, n)
    north = y * scale + rng.normal(0, cfg.gps_noise_m, n)
    lat = cfg.start_lat + north / METERS_PER_DEG_LAT
    lon = cfg.start_lon + east / (METERS_PER_DEG_LAT * np.cos(np.radians(cfg.start_lat)))
    heading = (heading + rng.normal(0, cfg.heading_noise_deg, n)) % 360.0

    # Batarya: lineer tüketim (+ küçük gürültü, monoton azalan)
    duration_min = cfg.duration_s / 60.0
    max_drain = max((cfg.start_battery_pct - cfg.battery_floor_pct) / duration_min, 0.0)
    drain = min(cfg.battery_drain_pct_per_min, max_drain)
    bat = cfg.start_battery_pct - drain / 60.0 * t
    bat = np.minimum.accumulate(bat + rng.normal(0, cfg.battery_noise_pct, n))

    injected: dict[str, int] = {}
    if cfg.inject_anomalies:
        injected = _inject_anomalies(cfg, rng, alt, spd, bat)

    timestamps = pd.Timestamp(cfg.start_time) + pd.to_timedelta(t, unit="s")
    df = pd.DataFrame({
        "timestamp": timestamps,
        "latitude": np.round(lat, 6),
        "longitude": np.round(lon, 6),
        "altitude_m": np.round(alt, 2),
        "speed_ms": np.round(spd, 2),
        "battery_pct": np.round(np.clip(bat, 0, 100), 2),
        "heading_deg": np.round(heading, 1),
    })
    df.attrs["injected"] = injected
    return df
