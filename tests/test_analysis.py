"""Anomali, rapor ve uygulama duman testleri."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.anomaly import (AnomalyThresholds, T_ALTITUDE, T_BATTERY_DROP, T_CRIT_BATTERY,
                         T_LOW_BATTERY, T_SPEED, T_ZSCORE, detect_anomalies)
from src.metrics import compute_metrics
from src.report import build_report, compute_health_score
from src.simulator import SimulationConfig, simulate_flight

ROOT = Path(__file__).resolve().parent.parent


def test_injected_anomalies_detected():
    df = simulate_flight(SimulationConfig(duration_s=900, seed=3, inject_anomalies=True))
    inj = df.attrs["injected"]
    an = detect_anomalies(df)

    def near(type_, idx, tol=2):
        sub = an[an["type"] == type_]
        return ((sub["row_index"] - idx).abs() <= tol).any()

    assert near(T_BATTERY_DROP, inj["battery_drop"])
    assert near(T_ALTITUDE, inj["altitude_jump"])
    assert near(T_SPEED, inj["speed_spike"])


def test_clean_flight_has_no_rule_anomalies():
    df = simulate_flight(SimulationConfig(duration_s=900, seed=3, inject_anomalies=False))
    an = detect_anomalies(df)
    assert not an["type"].isin([T_BATTERY_DROP, T_ALTITUDE, T_SPEED]).any()
    assert len(an) <= 3


def test_low_and_critical_battery():
    df = simulate_flight(SimulationConfig(duration_s=3600, battery_floor_pct=5.0, seed=1))
    an = detect_anomalies(df)
    assert {T_LOW_BATTERY, T_CRIT_BATTERY} <= set(an["type"])
    assert (an[an["type"] == T_CRIT_BATTERY]["severity"] == "Kritik").all()


def test_thresholds_adjustable():
    df = simulate_flight(SimulationConfig(duration_s=900, seed=3, inject_anomalies=True))
    strict = detect_anomalies(df, AnomalyThresholds(vertical_speed_ms=100, accel_ms2=100,
                                                   battery_drop_pct_per_s=100))
    assert not strict["type"].isin([T_BATTERY_DROP, T_ALTITUDE, T_SPEED]).any()


def test_zscore_catches_subtle_outlier():
    n = 200
    rng = np.random.default_rng(0)
    speed = 10 + rng.normal(0, 0.1, n)
    speed[120] += 3.0  # ivme eşiğinin (5 m/s²) altında ama istatistiksel olarak belirgin
    df = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n, freq="s"),
        "latitude": 40.0, "longitude": 29.0, "altitude_m": 50.0, "speed_ms": speed,
        "battery_pct": np.linspace(100, 60, n), "heading_deg": 0.0,
    })
    an = detect_anomalies(df)
    z = an[an["type"] == T_ZSCORE]
    assert (z["row_index"] == 120).any()
    assert not (an["type"] == T_SPEED).any()


def test_empty_result_has_columns():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=60, freq="s"),
        "latitude": 40.0, "longitude": 29.0, "altitude_m": 50.0, "speed_ms": 10.0,
        "battery_pct": np.linspace(100, 90, 60), "heading_deg": 0.0,
    })
    an = detect_anomalies(df)
    assert an.empty and "severity" in an.columns


def test_health_score_bounds_and_monotonic():
    clean = compute_health_score(pd.DataFrame(columns=["severity"]))
    assert clean.score == 100 and clean.grade == "Mükemmel"
    some = compute_health_score(pd.DataFrame({"severity": ["Kritik", "Yüksek"]}))
    assert some.score == 85
    many = compute_health_score(pd.DataFrame({"severity": ["Kritik"] * 100 + ["Yüksek"] * 100
                                              + ["Orta"] * 100 + ["Düşük"] * 100}))
    assert many.score == 0 and many.grade == "Riskli"


def test_report_formats():
    df = simulate_flight(SimulationConfig(duration_s=600, inject_anomalies=True))
    an = detect_anomalies(df)
    rep = build_report(df, compute_metrics(df), an)
    md, html, txt = rep.to_markdown(), rep.to_html(), rep.to_text()
    assert "Uçuş Sağlık Skoru" in md and "| Zaman |" in md
    assert html.startswith("<!DOCTYPE html>") and "<table>" in html
    assert "Toplam mesafe" in txt


def test_sample_csv_loads():
    from src.data_loader import load_flight_csv
    res = load_flight_csv(ROOT / "data" / "sample_flight.csv")
    assert len(res.data) > 1000


def test_app_runs_without_exception():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 5
