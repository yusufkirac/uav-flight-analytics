"""Anomali tespiti: kural tabanlı eşikler + rolling z-score."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import add_derived_columns

# Anomali türleri
T_BATTERY_DROP = "Ani Batarya Düşüşü"
T_ALTITUDE = "Ani İrtifa Değişimi"
T_SPEED = "Hız Sıçraması"
T_LOW_BATTERY = "Düşük Batarya"
T_CRIT_BATTERY = "Kritik Batarya"
T_ZSCORE = "İstatistiksel Anomali (z-score)"

# Şiddet seviyeleri (düşükten yükseğe)
SEVERITY_ORDER: tuple[str, ...] = ("Düşük", "Orta", "Yüksek", "Kritik")

ANOMALY_COLUMNS = ["timestamp", "type", "severity", "value", "description", "row_index"]


@dataclass(frozen=True)
class AnomalyThresholds:
    """Ayarlanabilir anomali eşikleri."""

    battery_drop_pct_per_s: float = 2.0
    vertical_speed_ms: float = 8.0
    accel_ms2: float = 5.0
    battery_warning_pct: float = 20.0
    battery_critical_pct: float = 10.0
    zscore_window: int = 30
    zscore_threshold: float = 4.0
    # z-score için alt standart sapma sınırları (sabit sinyallerde sahte alarmı önler)
    min_std_speed: float = 0.5
    min_std_altitude: float = 0.5
    min_std_battery: float = 0.1
    # Oran → şiddet eşikleri (değer / eşik)
    ratio_high: float = 2.0
    ratio_critical: float = 3.0


def _severity_from_ratio(ratio: float, th: AnomalyThresholds) -> str:
    if ratio >= th.ratio_critical:
        return "Kritik"
    if ratio >= th.ratio_high:
        return "Yüksek"
    return "Orta"


def _rate_events(d: pd.DataFrame, col: str, threshold: float, type_: str, label: str,
                 unit: str, th: AnomalyThresholds, signed: bool) -> pd.DataFrame:
    """Bir türev sütunu eşikle karşılaştırıp olay tablosu üretir."""
    vals = d[col] if signed else d[col].abs()
    mask = vals > threshold
    rows = []
    for idx in d.index[mask]:
        v = float(d.at[idx, col])
        rows.append({
            "timestamp": d.at[idx, "timestamp"],
            "type": type_,
            "severity": _severity_from_ratio(abs(v) / threshold, th),
            "value": round(v, 3),
            "description": f"{label}: {v:+.2f} {unit} (eşik: {threshold:g} {unit})",
            "row_index": int(idx),
        })
    return pd.DataFrame(rows, columns=ANOMALY_COLUMNS)


def _low_battery_events(d: pd.DataFrame, th: AnomalyThresholds) -> pd.DataFrame:
    """Batarya seviyesinin eşiklerin altına ilk düştüğü noktaları işaretler."""
    rows = []
    for limit, type_, sev in ((th.battery_warning_pct, T_LOW_BATTERY, "Orta"),
                              (th.battery_critical_pct, T_CRIT_BATTERY, "Kritik")):
        below = d.index[d["battery_pct"] < limit]
        if len(below):
            i = below[0]
            rows.append({
                "timestamp": d.at[i, "timestamp"], "type": type_, "severity": sev,
                "value": round(float(d.at[i, "battery_pct"]), 2),
                "description": f"Batarya %{limit:g} seviyesinin altına düştü "
                               f"(%{d.at[i, 'battery_pct']:.1f}).",
                "row_index": int(i),
            })
    return pd.DataFrame(rows, columns=ANOMALY_COLUMNS)


def _zscore_events(d: pd.DataFrame, th: AnomalyThresholds) -> pd.DataFrame:
    """Geçmiş pencereye göre rolling z-score ile istatistiksel sapmaları bulur."""
    window = max(int(th.zscore_window), 5)
    channels = (
        ("speed_ms", "Hız", "m/s", th.min_std_speed),
        ("altitude_m", "İrtifa", "m", th.min_std_altitude),
        ("battery_pct", "Batarya", "%", th.min_std_battery),
    )
    frames = []
    for col, label, unit, min_std in channels:
        past = d[col].shift(1).rolling(window, min_periods=max(window // 2, 3))
        std = past.std().clip(lower=min_std)
        z = (d[col] - past.mean()) / std
        hit = z.abs() > th.zscore_threshold
        for idx in d.index[hit.fillna(False)]:
            zv = float(z.at[idx])
            sev = "Orta" if abs(zv) >= 1.5 * th.zscore_threshold else "Düşük"
            frames.append({
                "timestamp": d.at[idx, "timestamp"], "type": T_ZSCORE, "severity": sev,
                "value": round(zv, 2),
                "description": f"{label} son {window} örneğe göre olağandışı: z={zv:+.1f} "
                               f"({d.at[idx, col]:.2f} {unit})",
                "row_index": int(idx),
            })
    return pd.DataFrame(frames, columns=ANOMALY_COLUMNS)


def detect_anomalies(df: pd.DataFrame, thresholds: AnomalyThresholds | None = None) -> pd.DataFrame:
    """Tüm anomali kurallarını çalıştırır.

    Returns:
        Zamana göre sıralı tablo: ``timestamp, type, severity, value, description, row_index``.
        ``row_index`` girdi DataFrame'indeki konumdur.
    """
    th = thresholds or AnomalyThresholds()
    if len(df) < 2:
        return pd.DataFrame(columns=ANOMALY_COLUMNS)
    d = add_derived_columns(df.reset_index(drop=True))

    rule_events = [
        _rate_events(d, "battery_drop_pct_s", th.battery_drop_pct_per_s, T_BATTERY_DROP,
                     "Batarya düşüş hızı", "%/s", th, signed=True),
        _rate_events(d, "vertical_speed_ms", th.vertical_speed_ms, T_ALTITUDE,
                     "Dikey hız", "m/s", th, signed=False),
        _rate_events(d, "accel_ms2", th.accel_ms2, T_SPEED, "Hız değişimi", "m/s²", th, signed=False),
        _low_battery_events(d, th),
    ]
    rules = pd.concat([e for e in rule_events if not e.empty], ignore_index=True) \
        if any(not e.empty for e in rule_events) else pd.DataFrame(columns=ANOMALY_COLUMNS)

    z = _zscore_events(d, th)
    if not z.empty and not rules.empty:  # kuralların zaten yakaladığı satırları tekrarlama
        z = z[~z["row_index"].isin(rules["row_index"])]

    parts = [p for p in (rules, z) if not p.empty]
    if not parts:
        return pd.DataFrame(columns=ANOMALY_COLUMNS)
    result = pd.concat(parts, ignore_index=True)
    result = result.sort_values(["timestamp", "type"], kind="stable").reset_index(drop=True)
    return result[ANOMALY_COLUMNS]


def severity_counts(anomalies: pd.DataFrame) -> dict[str, int]:
    """Şiddet seviyesine göre anomali sayıları (tüm seviyeler dahil)."""
    counts = anomalies["severity"].value_counts() if not anomalies.empty else {}
    return {s: int(counts.get(s, 0)) for s in SEVERITY_ORDER}
