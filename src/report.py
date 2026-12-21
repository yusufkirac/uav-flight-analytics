"""Uçuş performans raporu: Sağlık Skoru + metin / Markdown / HTML çıktıları."""
from __future__ import annotations

import html
from dataclasses import dataclass, field

import pandas as pd

from .anomaly import SEVERITY_ORDER, severity_counts
from .metrics import FlightMetrics

# Skor parametreleri: şiddet başına (anomali başı ceza, toplam ceza tavanı)
SEVERITY_PENALTY: dict[str, tuple[float, float]] = {
    "Kritik": (10.0, 50.0),
    "Yüksek": (5.0, 30.0),
    "Orta": (2.0, 15.0),
    "Düşük": (0.5, 5.0),
}
GRADES: tuple[tuple[float, str], ...] = ((90, "Mükemmel"), (75, "İyi"), (50, "Orta"), (0, "Riskli"))

SCORE_EXPLANATION = (
    "Skor 100 puanla başlar. Tespit edilen her anomali şiddetine göre puan düşürür "
    "(Kritik −10, Yüksek −5, Orta −2, Düşük −0,5). Tek bir şiddet seviyesinin toplam cezası "
    "sınırlıdır (Kritik en çok −50, Yüksek −30, Orta −15, Düşük −5); böylece tekrar eden "
    "alarmlar skoru tek başına sıfırlamaz. Sonuç 0–100 aralığına kırpılır. "
    "Not: ≥90 Mükemmel, ≥75 İyi, ≥50 Orta, <50 Riskli."
)


@dataclass(frozen=True)
class HealthScore:
    score: float
    grade: str
    penalties: dict[str, float] = field(default_factory=dict)  # şiddet → uygulanan ceza


def compute_health_score(anomalies: pd.DataFrame) -> HealthScore:
    """Anomali şiddetlerinden 0–100 Uçuş Sağlık Skoru hesaplar."""
    counts = severity_counts(anomalies)
    penalties: dict[str, float] = {}
    for sev in SEVERITY_ORDER:
        per, cap = SEVERITY_PENALTY[sev]
        penalties[sev] = min(counts[sev] * per, cap)
    score = max(0.0, min(100.0, 100.0 - sum(penalties.values())))
    grade = next(name for limit, name in GRADES if score >= limit)
    return HealthScore(score=round(score, 1), grade=grade, penalties=penalties)


def format_duration(seconds: float) -> str:
    """Saniyeyi ``SS:DD:SS`` biçimine çevirir."""
    s = int(round(seconds))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _fmt(value: float | None, unit: str = "", digits: int = 1) -> str:
    return "—" if value is None else f"{value:,.{digits}f}{(' ' + unit) if unit else ''}"


@dataclass(frozen=True)
class FlightReport:
    """Rapor verisi; farklı biçimlere dönüştürülebilir."""

    title: str
    metrics: FlightMetrics
    score: HealthScore
    anomalies: pd.DataFrame
    start_time: pd.Timestamp
    end_time: pd.Timestamp

    def rows(self) -> list[tuple[str, str]]:
        """(etiket, değer) çiftleri — tüm biçimlerin ortak kaynağı."""
        m = self.metrics
        return [
            ("Başlangıç", str(self.start_time)),
            ("Bitiş", str(self.end_time)),
            ("Toplam süre", format_duration(m.duration_s)),
            ("Toplam mesafe", _fmt(m.distance_m / 1000, "km", 2)),
            ("Ortalama hız", _fmt(m.avg_speed_ms, "m/s")),
            ("Maksimum hız", _fmt(m.max_speed_ms, "m/s")),
            ("Maksimum irtifa", _fmt(m.max_altitude_m, "m")),
            ("Ortalama irtifa", _fmt(m.avg_altitude_m, "m")),
            ("Toplam tırmanış", _fmt(m.total_climb_m, "m", 0)),
            ("Batarya (başlangıç)", _fmt(m.battery_start_pct, "%")),
            ("Batarya (bitiş)", _fmt(m.battery_end_pct, "%")),
            ("Batarya tüketimi", _fmt(m.battery_used_pct, "%")),
            ("Tahmini toplam menzil (%100 batarya)", _fmt(m.estimated_total_range_km, "km")),
            ("Tahmini kalan menzil (%10 rezerv)", _fmt(m.estimated_remaining_range_km, "km")),
            ("Tahmini dayanıklılık", _fmt(m.estimated_endurance_min, "dk")),
            ("Anomali sayısı", str(len(self.anomalies))),
        ]

    def anomaly_rows(self) -> list[tuple[str, str, str, str, str]]:
        a = self.anomalies
        return [(str(r.timestamp), r.type, r.severity, f"{r.value:g}", r.description)
                for r in a.itertuples(index=False)]

    # ---- Biçimler -------------------------------------------------------
    def to_text(self) -> str:
        lines = [self.title, "=" * len(self.title), ""]
        lines += [f"{k}: {v}" for k, v in self.rows()]
        lines += ["", f"Uçuş Sağlık Skoru: {self.score.score:.0f}/100 ({self.score.grade})",
                  SCORE_EXPLANATION, "", "Anomaliler:"]
        lines += [f"- {t} | {ty} | {sv} | {d}" for t, ty, sv, _, d in self.anomaly_rows()] \
            or ["- Anomali tespit edilmedi."]
        return "\n".join(lines)

    def to_markdown(self) -> str:
        md = [f"# {self.title}", "", "## Özet Metrikler", "", "| Metrik | Değer |", "|---|---|"]
        md += [f"| {k} | {v} |" for k, v in self.rows()]
        md += ["", "## Uçuş Sağlık Skoru", "",
               f"**{self.score.score:.0f} / 100 — {self.score.grade}**", "",
               SCORE_EXPLANATION, "", "| Şiddet | Uygulanan ceza |", "|---|---|"]
        md += [f"| {s} | −{p:g} |" for s, p in self.score.penalties.items()]
        md += ["", "## Anomaliler", ""]
        rows = self.anomaly_rows()
        if rows:
            md += ["| Zaman | Tür | Şiddet | Değer | Açıklama |", "|---|---|---|---|---|"]
            md += [f"| {t} | {ty} | {sv} | {v} | {d.replace('|', '/')} |" for t, ty, sv, v, d in rows]
        else:
            md.append("Anomali tespit edilmedi.")
        return "\n".join(md) + "\n"

    def to_html(self) -> str:
        e = html.escape
        metric_rows = "".join(f"<tr><td>{e(k)}</td><td>{e(v)}</td></tr>" for k, v in self.rows())
        pen_rows = "".join(f"<tr><td>{e(s)}</td><td>−{p:g}</td></tr>" for s, p in self.score.penalties.items())
        an_rows = "".join(
            "<tr>" + "".join(f"<td>{e(c)}</td>" for c in row) + "</tr>" for row in self.anomaly_rows()
        ) or '<tr><td colspan="5">Anomali tespit edilmedi.</td></tr>'
        return f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>{e(self.title)}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#222}}
h1{{border-bottom:3px solid #0288d1;padding-bottom:.3rem}} table{{border-collapse:collapse;width:100%;margin:1rem 0}}
th,td{{border:1px solid #ccc;padding:6px 10px;text-align:left;font-size:.92rem}} th{{background:#eceff1}}
.score{{font-size:2.4rem;font-weight:700;color:#0288d1}} .note{{color:#555;font-size:.9rem}}
</style></head><body>
<h1>{e(self.title)}</h1>
<h2>Özet Metrikler</h2><table><tr><th>Metrik</th><th>Değer</th></tr>{metric_rows}</table>
<h2>Uçuş Sağlık Skoru</h2>
<p class="score">{self.score.score:.0f} / 100 <small>— {e(self.score.grade)}</small></p>
<p class="note">{e(SCORE_EXPLANATION)}</p>
<table><tr><th>Şiddet</th><th>Uygulanan ceza</th></tr>{pen_rows}</table>
<h2>Anomaliler</h2>
<table><tr><th>Zaman</th><th>Tür</th><th>Şiddet</th><th>Değer</th><th>Açıklama</th></tr>{an_rows}</table>
</body></html>"""


def build_report(df: pd.DataFrame, metrics: FlightMetrics, anomalies: pd.DataFrame,
                 title: str = "İHA Uçuş Performans Raporu") -> FlightReport:
    """Metrik ve anomalilerden rapor nesnesi oluşturur."""
    return FlightReport(
        title=title, metrics=metrics, score=compute_health_score(anomalies), anomalies=anomalies,
        start_time=df["timestamp"].iloc[0], end_time=df["timestamp"].iloc[-1],
    )
