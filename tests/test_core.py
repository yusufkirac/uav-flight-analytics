"""Haversine, metrik, simülatör ve şema testleri."""
import io

import numpy as np
import pandas as pd
import pytest

from src.data_loader import DataValidationError, REQUIRED_COLUMNS, load_flight_csv
from src.metrics import compute_metrics, haversine_m, total_climb_m
from src.simulator import SimulationConfig, simulate_flight


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


@pytest.fixture(scope="module")
def flight() -> pd.DataFrame:
    return simulate_flight(SimulationConfig(duration_s=600, seed=1))


# ---- haversine
def test_haversine_zero():
    assert haversine_m(41.0, 29.0, 41.0, 29.0) == pytest.approx(0.0, abs=1e-6)


def test_haversine_one_degree_latitude():
    assert haversine_m(0.0, 0.0, 1.0, 0.0) == pytest.approx(111_195, rel=1e-3)


def test_haversine_istanbul_ankara():
    d = haversine_m(41.0082, 28.9784, 39.9334, 32.8597)
    assert d / 1000 == pytest.approx(350, abs=5)


def test_haversine_symmetric_and_vectorized():
    a = haversine_m(np.array([10.0, 20.0]), np.array([30.0, 40.0]), 11.0, 31.0)
    b = haversine_m(11.0, 31.0, np.array([10.0, 20.0]), np.array([30.0, 40.0]))
    assert a.shape == (2,) and np.allclose(a, b)


# ---- şema doğrulama
def test_load_valid_roundtrip(flight):
    res = load_flight_csv(_csv(flight))
    assert list(res.data.columns) == list(REQUIRED_COLUMNS)
    assert len(res.data) == len(flight)
    assert res.warnings == []


def test_missing_column_raises(flight):
    with pytest.raises(DataValidationError, match="Eksik sütun"):
        load_flight_csv(_csv(flight.drop(columns=["speed_ms"])))


def test_empty_file_raises():
    with pytest.raises(DataValidationError):
        load_flight_csv(io.BytesIO(b""))


def test_unsorted_timestamps_sorted_with_warning(flight):
    shuffled = flight.sample(frac=1.0, random_state=0)
    res = load_flight_csv(_csv(shuffled))
    assert res.data["timestamp"].is_monotonic_increasing
    assert any("sırasız" in w for w in res.warnings)


def test_invalid_coordinates_and_nan_dropped(flight):
    bad = flight.copy()
    bad.loc[3, "latitude"] = 95.0
    bad.loc[5, "longitude"] = -200.0
    bad.loc[7, "altitude_m"] = np.nan
    res = load_flight_csv(_csv(bad))
    assert len(res.data) == len(flight) - 3
    assert res.rows_dropped == 3 and res.warnings


def test_too_few_valid_rows_raises(flight):
    bad = flight.head(3).copy()
    bad["latitude"] = 100.0
    with pytest.raises(DataValidationError):
        load_flight_csv(_csv(bad))


def test_semicolon_delimiter(flight):
    data = flight.to_csv(index=False, sep=";").encode()
    assert len(load_flight_csv(data).data) == len(flight)


# ---- simülatör
def test_simulator_deterministic():
    cfg = SimulationConfig(duration_s=300, seed=7, inject_anomalies=True)
    pd.testing.assert_frame_equal(simulate_flight(cfg), simulate_flight(cfg))


def test_simulator_different_seed_differs():
    a = simulate_flight(SimulationConfig(duration_s=300, seed=1))
    b = simulate_flight(SimulationConfig(duration_s=300, seed=2))
    assert not a.equals(b)


def test_simulator_phases_and_battery(flight):
    assert flight["altitude_m"].iloc[0] < 2 and flight["altitude_m"].iloc[-1] < 2
    assert flight["altitude_m"].max() > 90
    assert flight["battery_pct"].is_monotonic_decreasing
    assert len(flight) == 601


def test_simulator_invalid_config():
    with pytest.raises(ValueError):
        simulate_flight(SimulationConfig(duration_s=10))


def test_simulator_injection_recorded():
    df = simulate_flight(SimulationConfig(duration_s=600, inject_anomalies=True))
    assert set(df.attrs["injected"]) == {"battery_drop", "altitude_jump", "speed_spike"}


# ---- metrikler
def test_metrics_distance_matches_speed(flight):
    m = compute_metrics(flight)
    assert m.duration_s == 600
    expected = flight["speed_ms"].sum()  # 1 Hz
    assert m.distance_m == pytest.approx(expected, rel=0.08)


def test_metrics_basic_values():
    ts = pd.date_range("2025-01-01", periods=5, freq="s")
    df = pd.DataFrame({
        "timestamp": ts, "latitude": 40.0, "longitude": np.linspace(29.0, 29.001, 5),
        "altitude_m": [0, 10, 20, 20, 10], "speed_ms": [0, 5, 10, 10, 5],
        "battery_pct": [100, 99, 98, 97, 96], "heading_deg": 90.0,
    })
    m = compute_metrics(df)
    assert m.max_speed_ms == 10 and m.max_altitude_m == 20
    assert m.avg_speed_ms == pytest.approx(6.0)
    assert m.battery_used_pct == pytest.approx(4.0)
    assert m.distance_m == pytest.approx(haversine_m(40, 29, 40, 29.001), rel=1e-6)
    assert m.estimated_total_range_km == pytest.approx(m.distance_m / 1000 / 4 * 100)


def test_total_climb_monotone_and_noise():
    assert total_climb_m(pd.Series(np.linspace(0, 100, 101))) == pytest.approx(100, abs=3)  # medyan filtre kenar etkisi
    noise = pd.Series(50 + np.random.default_rng(0).normal(0, 0.2, 500))
    assert total_climb_m(noise) < 5
