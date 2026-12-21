# 🛩️ UAV Flight Analytics – İHA Uçuş Analiz Sistemi

İHA (drone) telemetri verilerini CSV'den okuyup analiz eden, etkileşimli grafik ve haritayla görselleştiren, anormallikleri tespit eden ve **Uçuş Sağlık Skoru** içeren performans raporu üreten bir Streamlit uygulaması.

> 📸 **Ekran görüntüsü:** `docs/screenshot.png` *(yer tutucu – uygulamayı çalıştırıp ekran görüntüsünü buraya ekleyin)*
>
> `![Uygulama ekran görüntüsü](docs/screenshot.png)`

## Özellikler

- **Veri yükleme:** CSV yükleme; yüklenmezse örnek uçuş veya yeni simüle uçuş (süre, kalkış koordinatı, tohum, anomali enjeksiyonu).
- **Şema doğrulama ve temizleme:** eksik sütun, NaN, geçersiz koordinat, sırasız/yinelenen zaman damgası ve veri boşluğu için anlaşılır hata/uyarı.
- **Simülatör:** kalkış → tırmanış → seyir (waypoint rotası) → alçalış → iniş; gürültü, lineer batarya tüketimi, isteğe bağlı anomali enjeksiyonu. Aynı tohum → aynı veri.
- **Etkileşimli Plotly grafikleri:** irtifa, hız, batarya (anomaliler kırmızı).
- **Harita:** token gerektirmeyen OpenStreetMap; rota hıza göre renkli, başlangıç yeşil, bitiş kırmızı, anomaliler ayrı işaretli.
- **Anomali tespiti:** ayarlanabilir eşikler + rolling z-score; tablo ve CSV indirme.
- **Performans raporu:** süre, mesafe (haversine), hız, irtifa, tırmanış, batarya, tahmini menzil, Sağlık Skoru; **Markdown/HTML indirme**.
- Geniş layout, 5 sekme, `st.metric` kartları, koyu tema, Türkçe arayüz, `st.cache_data` ile 10.000+ satırda akıcı çalışma.

## Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Python 3.10+ gerekir.

## CSV Formatı

| Sütun | Tip | Açıklama |
|---|---|---|
| `timestamp` | ISO 8601 | Örn. `2025-06-01T09:00:00` |
| `latitude` | float | −90…90 |
| `longitude` | float | −180…180 |
| `altitude_m` | float | metre |
| `speed_ms` | float | m/s, ≥ 0 |
| `battery_pct` | float | 0…100 |
| `heading_deg` | float | derece (mod 360 alınır) |

Geçersiz/NaN satırlar silinir, veri zamana göre sıralanır, yinelenen zaman damgaları atılır; her işlem için uyarı gösterilir. `;` ayracı otomatik algılanır.

## Anomali Mantığı

| Tür | Kural (varsayılan) |
|---|---|
| Ani Batarya Düşüşü | düşüş hızı > 2 %/s |
| Ani İrtifa Değişimi | \|dikey hız\| > 8 m/s |
| Hız Sıçraması | \|ivme\| > 5 m/s² |
| Düşük / Kritik Batarya | ilk kez < %20 (Orta) / < %10 (Kritik) |
| İstatistiksel (z-score) | son 30 örneğe göre \|z\| > 4 (hız, irtifa, batarya); kurallarca yakalanan satırlar tekrarlanmaz |

Şiddet: değer/eşik oranı ≥ 3 Kritik, ≥ 2 Yüksek, aksi halde Orta. Tüm eşikler kenar çubuğundan ayarlanır.

### Uçuş Sağlık Skoru
100 puanla başlar; her anomali şiddetine göre puan düşürür (Kritik −10, Yüksek −5, Orta −2, Düşük −0,5). Her şiddet seviyesi için ceza tavanı vardır (50/30/15/5). Not: ≥90 Mükemmel, ≥75 İyi, ≥50 Orta, <50 Riskli.

## Mimari

```mermaid
flowchart LR
    CSV[CSV yükleme] --> DL[data_loader]
    SIM[simulator] --> DF[(Temiz DataFrame)]
    DL --> DF
    DF --> M[metrics]
    DF --> A[anomaly]
    M --> R[report]
    A --> R
    DF --> V[visualizations]
    A --> V
    M --> APP[app.py - Streamlit]
    A --> APP
    V --> APP
    R --> APP
    APP --> OUT[Grafik / Harita / MD-HTML / CSV]
```

```
uav-flight-analytics/
├── app.py            # Streamlit arayüzü
├── src/              # data_loader, simulator, metrics, anomaly, visualizations, report
├── data/sample_flight.csv
└── tests/            # pytest
```

## Varsayımlar

- Zaman damgaları UTC kabul edilir; tz-aware değerler UTC'ye çevrilir.
- Hız/ivme/dikey hız, ardışık örnekler arasındaki farktan hesaplanır.
- Toplam tırmanış medyan filtre + 1 m histerezisle hesaplanır (GPS/baro gürültüsünü saymamak için).
- Tahmini menzil, uçuşun ortalama km/%batarya verimliliğinin sabit kaldığını varsayar; kalan menzil %10 rezerv bırakır.
- Simülasyonda anomali enjeksiyonu seyir fazında yapılır; konumlar hız profilinden türetilir.

## Testler

```bash
python -m pytest -q
```

Haversine, şema doğrulama, anomali tespiti (enjekte edilenlerin bulunması), simülatör determinizmi, metrikler, rapor ve Streamlit `AppTest` duman testi içerir.

## Gelecek Planlar

- Gerçek MAVLink / DJI log desteği
- ML tabanlı anomali tespiti (Isolation Forest, LSTM autoencoder)
- Canlı telemetri akışı
- Çoklu uçuş karşılaştırma

## Lisans

[MIT](LICENSE)
