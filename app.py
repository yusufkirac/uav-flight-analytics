"""UAV Flight Analytics – Streamlit arayüzü."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.anomaly import AnomalyThresholds, detect_anomalies, severity_counts
from src.data_loader import DataValidationError, load_flight_csv
from src.metrics import FlightMetrics, compute_metrics
from src.report import SCORE_EXPLANATION, build_report, format_duration
from src.simulator import SimulationConfig, simulate_flight
from src.visualizations import altitude_figure, battery_figure, route_map, speed_figure

SAMPLE_PATH = Path(__file__).parent / "data" / "sample_flight.csv"
SRC_UPLOAD, SRC_SAMPLE, SRC_SIM = "CSV yükle", "Örnek uçuşu kullan", "Yeni simüle uçuş üret"
TABLE_LABELS = {"timestamp": "Zaman", "type": "Tür", "severity": "Şiddet",
                "value": "Değer", "description": "Açıklama"}

st.set_page_config(page_title="UAV Flight Analytics", page_icon="🛩️", layout="wide")


# ---------------------------------------------------------------- Önbellekli işlemler
@st.cache_data(show_spinner="CSV okunuyor…")
def cached_load_bytes(content: bytes) -> tuple[pd.DataFrame, list[str]]:
    res = load_flight_csv(content)
    return res.data, res.warnings


@st.cache_data(show_spinner="Örnek uçuş yükleniyor…")
def cached_load_sample(path: str) -> tuple[pd.DataFrame, list[str]]:
    res = load_flight_csv(path)
    return res.data, res.warnings


@st.cache_data(show_spinner="Uçuş simüle ediliyor…")
def cached_simulate(cfg: SimulationConfig) -> pd.DataFrame:
    return simulate_flight(cfg)


@st.cache_data(show_spinner="Anomaliler aranıyor…")
def cached_anomalies(df: pd.DataFrame, th: AnomalyThresholds) -> pd.DataFrame:
    return detect_anomalies(df, th)


@st.cache_data(show_spinner=False)
def cached_metrics(df: pd.DataFrame) -> FlightMetrics:
    return compute_metrics(df)


def show_chart(fig) -> None:
    """Streamlit sürümleri arası uyumlu Plotly gösterimi."""
    try:
        st.plotly_chart(fig, width="stretch", theme=None)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, theme=None)


# ---------------------------------------------------------------- Kenar çubuğu
def sidebar_data_source() -> tuple[pd.DataFrame, list[str], str]:
    """Veri kaynağını seçtirir ve (veri, uyarılar, etiket) döndürür."""
    st.sidebar.header("📂 Veri Kaynağı")
    uploaded = st.sidebar.file_uploader("Telemetri CSV dosyası", type=["csv"])
    if uploaded is not None:
        df, warns = cached_load_bytes(uploaded.getvalue())
        return df, warns, f"Yüklenen dosya: {uploaded.name}"

    choice = st.sidebar.radio("Dosya yüklenmedi, kaynak seçin:", [SRC_SAMPLE, SRC_SIM])
    if choice == SRC_SAMPLE:
        if not SAMPLE_PATH.exists():
            raise DataValidationError("Örnek veri bulunamadı: data/sample_flight.csv")
        df, warns = cached_load_sample(str(SAMPLE_PATH))
        return df, warns, "Örnek uçuş (data/sample_flight.csv)"

    with st.sidebar.expander("Simülasyon ayarları", expanded=True):
        minutes = st.slider("Süre (dakika)", 2, 180, 20)
        lat = st.number_input("Kalkış enlemi", -90.0, 90.0, 41.0082, format="%.4f")
        lon = st.number_input("Kalkış boylamı", -180.0, 180.0, 28.9784, format="%.4f")
        seed = int(st.number_input("Rastgele tohum", 0, 2**31 - 1, 42))
        inject = st.checkbox("Anomali enjekte et", value=True)
    cfg = SimulationConfig(duration_s=minutes * 60, start_lat=lat, start_lon=lon,
                           seed=seed, inject_anomalies=inject)
    return cached_simulate(cfg), [], f"Simüle uçuş (süre={minutes} dk, tohum={seed})"


def sidebar_thresholds() -> AnomalyThresholds:
    """Anomali eşiklerini kenar çubuğundan alır."""
    d = AnomalyThresholds()
    st.sidebar.header("⚠️ Anomali Eşikleri")
    return AnomalyThresholds(
        battery_drop_pct_per_s=st.sidebar.slider("Ani batarya düşüşü (%/s)", 0.1, 10.0, d.battery_drop_pct_per_s, 0.1),
        vertical_speed_ms=st.sidebar.slider("Dikey hız (m/s)", 1.0, 30.0, d.vertical_speed_ms, 0.5),
        accel_ms2=st.sidebar.slider("Hız değişimi / ivme (m/s²)", 1.0, 20.0, d.accel_ms2, 0.5),
        battery_warning_pct=st.sidebar.slider("Düşük batarya uyarısı (%)", 5, 50, int(d.battery_warning_pct)),
        battery_critical_pct=st.sidebar.slider("Kritik batarya (%)", 1, 30, int(d.battery_critical_pct)),
        zscore_window=st.sidebar.slider("z-score pencere (örnek)", 10, 120, d.zscore_window),
        zscore_threshold=st.sidebar.slider("z-score eşiği", 2.0, 8.0, d.zscore_threshold, 0.5),
    )


# ---------------------------------------------------------------- Sekmeler
def metric_cards(m: FlightMetrics, n_anom: int, score: float, grade: str) -> None:
    c = st.columns(4)
    c[0].metric("Toplam süre", format_duration(m.duration_s))
    c[1].metric("Toplam mesafe", f"{m.distance_m / 1000:.2f} km")
    c[2].metric("Ort. / Maks. hız", f"{m.avg_speed_ms:.1f} / {m.max_speed_ms:.1f} m/s")
    c[3].metric("Maks. irtifa", f"{m.max_altitude_m:.0f} m")
    c = st.columns(4)
    c[0].metric("Batarya", f"%{m.battery_start_pct:.0f} → %{m.battery_end_pct:.0f}",
                f"-{m.battery_used_pct:.1f} puan", delta_color="inverse")
    c[1].metric("Toplam tırmanış", f"{m.total_climb_m:.0f} m")
    c[2].metric("Anomali sayısı", n_anom)
    c[3].metric("Uçuş Sağlık Skoru", f"{score:.0f} / 100", grade, delta_color="off")


def tab_overview(df: pd.DataFrame, m: FlightMetrics, label: str, warns: list[str]) -> None:
    st.caption(label)
    for w in warns:
        st.warning(w)
    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Ham veri önizleme")
        st.dataframe(df.head(200), hide_index=True)
    with c2:
        st.subheader("İstatistikler")
        st.dataframe(df.drop(columns="timestamp").describe().T.round(2))
        st.write(f"**Kayıt sayısı:** {m.samples:,}  \n**Zaman aralığı:** {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")


def tab_charts(df: pd.DataFrame, an: pd.DataFrame, th: AnomalyThresholds) -> None:
    show_chart(altitude_figure(df, an))
    show_chart(speed_figure(df, an))
    show_chart(battery_figure(df, an, th.battery_warning_pct, th.battery_critical_pct))


def tab_anomalies(an: pd.DataFrame) -> None:
    if an.empty:
        st.success("Seçili eşiklerle anomali tespit edilmedi. ✅")
        return
    counts = severity_counts(an)
    cols = st.columns(len(counts))
    for col, (sev, n) in zip(cols, counts.items()):
        col.metric(sev, n)
    table = an.drop(columns="row_index").rename(columns=TABLE_LABELS)
    st.dataframe(table, hide_index=True)
    st.download_button("⬇️ Anomalileri CSV indir", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="anomaliler.csv", mime="text/csv")


def tab_report(df: pd.DataFrame, m: FlightMetrics, an: pd.DataFrame) -> None:
    report = build_report(df, m, an)
    st.markdown(report.to_markdown())
    with st.expander("Skor nasıl hesaplanır?"):
        st.write(SCORE_EXPLANATION)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Markdown indir", report.to_markdown().encode("utf-8"),
                       file_name="ucus_raporu.md", mime="text/markdown")
    c2.download_button("⬇️ HTML indir", report.to_html().encode("utf-8"),
                       file_name="ucus_raporu.html", mime="text/html")


# ---------------------------------------------------------------- Ana akış
def main() -> None:
    st.title("🛩️ UAV Flight Analytics")
    st.caption("İHA uçuş telemetrisi analizi, anomali tespiti ve performans raporu")
    try:
        df, warns, label = sidebar_data_source()
    except DataValidationError as exc:
        st.error(f"Veri hatası: {exc}")
        st.info("Beklenen sütunlar: timestamp, latitude, longitude, altitude_m, speed_ms, battery_pct, heading_deg")
        st.stop()
    except ValueError as exc:
        st.error(f"Geçersiz ayar: {exc}")
        st.stop()
    except Exception as exc:  # noqa: BLE001 - kullanıcıya anlaşılır mesaj
        st.error(f"Beklenmeyen hata: {exc}")
        st.stop()

    th = sidebar_thresholds()
    if th.battery_critical_pct >= th.battery_warning_pct:
        st.sidebar.warning("Kritik batarya eşiği, uyarı eşiğinden küçük olmalı.")

    metrics = cached_metrics(df)
    anomalies = cached_anomalies(df, th)
    report = build_report(df, metrics, anomalies)
    metric_cards(metrics, len(anomalies), report.score.score, report.score.grade)

    tabs = st.tabs(["Genel Bakış", "Grafikler", "Harita", "Anomaliler", "Rapor"])
    with tabs[0]:
        tab_overview(df, metrics, label, warns)
    with tabs[1]:
        tab_charts(df, anomalies, th)
    with tabs[2]:
        show_chart(route_map(df, anomalies))
    with tabs[3]:
        tab_anomalies(anomalies)
    with tabs[4]:
        tab_report(df, metrics, anomalies)


main()
