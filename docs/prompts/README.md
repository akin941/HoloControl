# OpenCode implementation prompt pack

Her dosya OpenCode'a (MiniMax M3 / OpenRouter) tek başına yapıştırılacak
şekilde yazıldı: bağlam, birebir kod, testler, doğrulama komutları ve "bitti"
kriteri promptun içinde.

> **Durum (8 Eylül 2026).** T01–T12, T15 ve T16 kodlandı: 604 test geçiyor,
> ruff ve mypy temiz, `Session` artık bütün kararları tek yerde veriyor.
> Ama **hâlâ hiçbir kamera doğrulaması yapılmadı**. Çift tık yarıçapları,
> pinch kilidi süresi, sürükleme eşiği; hepsi gerekçelendirilmiş varsayılan.
> Aşağıdaki **Faz 0** bu yüzden var ve atlanmamalı.

## Nasıl kullanılır

1. OpenCode'u `/Users/akndgs/Desktop/Projects/HoloControl` içinde aç.
2. **Her oturumun başında** `00_SYSTEM_PROMPT.md` içeriğini sistem talimatı
   olarak ver. Onsuz zayıf model güvenlik kurallarını çiğniyor.
3. Sıradaki görev dosyasını mesaj olarak yapıştır. **Bir oturumda tek görev.**
4. Bitince `uv run pytest -q` çıktısını iste ve **DONE WHEN** listesini
   kontrol et.
5. Kamera testi olan görevlerde sondaki Türkçe kontrol listesini sen uygula.

## Faz 0 — Ölçüm (kod yok, bunu sen yaparsın)

Yeni özelliğe geçmeden önce T08–T11'in işe yarayıp yaramadığını öğrenmemiz
lazım.

```bash
uv run holocontrol --pinch-calibrate --save-profile pinch_profile_v2.json
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --pinch-profile pinch_profile_v2.json --trace ~/holo_validate.jsonl
uv run holocontrol-replay ~/holo_validate.jsonl --double-click-report
```

Yirmi kez çift pinch yap, kaçının açıldığını say, raporu bana ver. Eşikler
oradan ayarlanacak.

## Faz 1 — Temel (arayüzün dayandığı katman)

| # | Dosya | Ne yapar | Durum |
|---|-------|----------|-------|
| T13 | `T13_session_metrics.md` | Oturum sonu ölçüm özeti | bekliyor |
| T14 | `T14_settings_and_profiles.md` | Ayar dosyası + profil yönetimi | bekliyor |
| T17 | `T17_engage_disengage.md` | Açma/kapama jesti, güvenli başlangıç | bekliyor |

T14 önce gelmeli: log dosyası, token dosyası ve profiller hep onun açtığı
uygulama dizinine yazılacak. T17 arayüzden önce gelmeli: sayfa fareyi
açabiliyorsa, fareyi fiziksel bir jestle kapatabilmek şart.

## Faz 2 — Dijital test ortamı (kamerasız doğrulama)

| # | Dosya | Ne yapar | Durum |
|---|-------|----------|-------|
| T23 | `T23_frame_sources.md` | Video dosyası / kare klasöründen çalıştırma | bekliyor |
| T24 | `T24_scenario_harness.md` | Senaryo betikleri + regresyon korpusu | bekliyor |

Tasarım gerekçesi: `docs/analysis/DIGITAL_TESTING.md`. T24 bu paketteki en
yüksek getirili iş: şimdiye kadarki bütün hatalar zamanlama ve eşik
etkileşimlerindeydi ve oraya kamerasız ulaşmanın tek yolu bu.

## Faz 3 — Kontrol düzlemi ve arayüz

| # | Dosya | Ne yapar | Durum |
|---|-------|----------|-------|
| T25 | `T25_structured_logging.md` | JSONL log + gizlilik koruması | bekliyor |
| T26 | `T26_capability_router.md` | Çalışma anında yetenek aç/kapa | bekliyor |
| T27 | `T27_control_server.md` | localhost sunucu (token'lı, bağımlılıksız) | bekliyor |
| T28 | `T28_web_ui.md` | Debug + ayar sayfası | bekliyor |

Tasarım ve güvenlik gerekçesi: `docs/analysis/CONTROL_PLANE.md`. Sıra
önemli: arayüz dörtlünün sonuncusu, ilki değil.

## Faz 4 — Yüz analizi

| # | Dosya | Ne yapar | Durum |
|---|-------|----------|-------|
| T29 | `T29_face_perception.md` | Yüz modeli, varsayılan kapalı, düşük hızda | bekliyor |
| T30 | `T30_face_context.md` | Dikkat / yorgunluk / ifade sinyalleri | bekliyor |

İkisi de sunucudan sonra, çünkü açma kapama anahtarının yaşayacağı yer orası.
Yüz verisi el verisinden daha hassas: T29 beş gizlilik kuralını kodla
zorunlu kılıyor, sözle değil.

## Faz 5 — Jest sözlüğü

| # | Dosya | Ne yapar | Durum |
|---|-------|----------|-------|
| T18 | `T18_pose_calibration.md` | Poz kalibrasyonu + karışıklık matrisi | bekliyor |
| T19 | `T19_right_click.md` | Başparmak-orta parmak ile sağ tık | bekliyor |
| T20 | `T20_scroll.md` | Kaydırma | bekliyor |

T18 diğer ikisinden önce: poz sınıflandırıcının hata oranı ölçülmeden onun
üstüne jest kurmak tahmine dayanır.

## Faz 6 — Ürünleşme

| # | Dosya | Ne yapar | Durum |
|---|-------|----------|-------|
| T21 | `T21_headless_and_hud.md` | Penceresiz mod + yerel durum paneli | bekliyor |
| T22 | `T22_adr_app_shell.md` | Paketleme kararı (ADR) + sonraki promptlar | bekliyor |

## Bitmiş görevler

T01 commit, T02 overlay hatası, T03 belge düzeni, T04 ruff/mypy/CI,
T05 trace kaydı, T06 replay, T07 çift tık sebepleri, T08 pinch kilidi,
T09 snap, T10 priming, T11 kalibrasyon gürültüsü, T12 + T16 `Session`,
T15 belge senkronu.

## Kamera testi yaparken

Gerçek fare hareket eden komutları **sen** çalıştır, model değil. Model
sadece `--real-cursor-dry-run`, `--fake-output` ve `uv run pytest`
çalıştırabilir.

## Model bir şeyi yapamazsa

Promptların hepsinde "yapamıyorsan dur ve raporla" kuralı var. Model
uydurmaya başlarsa oturumu kes ve aynı promptu yeni oturumda tekrar ver.
T15'te bunun bir örneği yaşandı: model `config.py`'yi okumak yerine dört
eşik değerini uydurup belgeye yazdı. Kod değişmediği için test yakalamadı;
belgeye yazılan sayıları da doğrula.
