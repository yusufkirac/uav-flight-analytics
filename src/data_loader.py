"""CSV okuma, şema doğrulama ve temizleme.

Beklenen şema: ``timestamp, latitude, longitude, altitude_m, speed_ms,
battery_pct, heading_deg``.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Union

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "latitude",
    "longitude",
    "altitude_m",
    "speed_ms",
    "battery_pct",
    "heading_deg",
)
NUMERIC_COLUMNS: tuple[str, ...] = REQUIRED_COLUMNS[1:]

MIN_ROWS = 2
GAP_FACTOR = 10.0  # medyan örnekleme aralığının kaç katı "veri boşluğu" sayılır
LAT_RANGE = (-90.0, 90.0)
LON_RANGE = (-180.0, 180.0)
BATTERY_RANGE = (0.0, 100.0)

Source = Union[str, Path, bytes, IO[bytes], IO[str]]


class DataValidationError(ValueError):
    """Telemetri verisi kullanılamayacak kadar bozuk olduğunda fırlatılır."""


@dataclass
class LoadResult:
    """Yükleme sonucu: temiz veri + kullanıcıya gösterilecek uyarılar."""

    data: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    rows_raw: int = 0

    @property
    def rows_dropped(self) -> int:
        return self.rows_raw - len(self.data)


def _read_raw(source: Source) -> pd.DataFrame:
    """Kaynağı ham DataFrame olarak okur; ``;`` ayracını otomatik dener."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        df = pd.read_csv(source)
        if df.shape[1] == 1 and ";" in str(df.columns[0]):
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, sep=";")
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("CSV dosyası boş.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"CSV ayrıştırılamadı: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError("Dosya kodlaması okunamadı (UTF-8 bekleniyor).") from exc
    except FileNotFoundError as exc:
        raise DataValidationError(f"Dosya bulunamadı: {source}") from exc
    return df


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Sütun adlarını normalleştirir ve eksik sütunları kontrol eder."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(
            "Eksik sütun(lar): " + ", ".join(missing)
            + ". Beklenen şema: " + ", ".join(REQUIRED_COLUMNS)
        )
    return df[list(REQUIRED_COLUMNS)]


def clean_flight_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Veriyi tiplendirir, geçersiz satırları atar, zamana göre sıralar.

    Returns:
        (temiz DataFrame, uyarı mesajları)
    """
    df = validate_schema(df)
    warnings: list[str] = []
    n0 = len(df)
    if n0 == 0:
        raise DataValidationError("CSV dosyasında hiç veri satırı yok.")

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    for col in NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # NaN / ayrıştırılamayan değerler
    bad = out.isna().any(axis=1)
    if bad.any():
        warnings.append(f"{int(bad.sum())} satır NaN veya okunamayan değer içerdiği için silindi.")
        out = out[~bad]

    # Geçersiz aralıklar
    invalid = (
        ~out["latitude"].between(*LAT_RANGE)
        | ~out["longitude"].between(*LON_RANGE)
        | ~out["battery_pct"].between(*BATTERY_RANGE)
        | (out["speed_ms"] < 0)
    )
    if invalid.any():
        warnings.append(
            f"{int(invalid.sum())} satır geçersiz değer içerdiği için silindi "
            "(enlem ∉ [-90, 90], boylam ∉ [-180, 180], batarya ∉ [0, 100] veya negatif hız)."
        )
        out = out[~invalid]

    if len(out) < MIN_ROWS:
        raise DataValidationError(
            f"Temizleme sonrası yalnızca {len(out)} geçerli satır kaldı; en az {MIN_ROWS} gerekli."
        )

    # Zaman sırası
    if not out["timestamp"].is_monotonic_increasing:
        warnings.append("Zaman damgaları sırasızdı; veri zamana göre yeniden sıralandı.")
    out = out.sort_values("timestamp", kind="stable")

    dup = out["timestamp"].duplicated(keep="first")
    if dup.any():
        warnings.append(f"{int(dup.sum())} yinelenen zaman damgalı satır silindi.")
        out = out[~dup]

    out["heading_deg"] = out["heading_deg"] % 360.0
    out = out.reset_index(drop=True)

    # Veri boşlukları
    dt = out["timestamp"].diff().dt.total_seconds().dropna()
    if len(dt) >= 2:
        median_dt = float(dt.median())
        if median_dt > 0 and (dt > GAP_FACTOR * median_dt).any():
            warnings.append(
                f"{int((dt > GAP_FACTOR * median_dt).sum())} yerde belirgin veri boşluğu var "
                "(örnekleme aralığının 10 katından uzun)."
            )

    if len(out) < n0 and not warnings:
        warnings.append(f"{n0 - len(out)} satır temizlendi.")
    return out, warnings


def load_flight_csv(source: Source) -> LoadResult:
    """CSV'yi okur, doğrular ve temizler.

    Args:
        source: Dosya yolu, bayt dizisi veya dosya benzeri nesne.

    Raises:
        DataValidationError: Şema veya veri kullanılamazsa.
    """
    raw = _read_raw(source)
    clean, warnings = clean_flight_data(raw)
    return LoadResult(data=clean, warnings=warnings, rows_raw=len(raw))
