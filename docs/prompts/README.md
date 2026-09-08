# OpenCode implementation prompt pack

Bu klasör, HoloControl'ü prototipten çalışan bir ürüne taşıyan **sıralı görev
promptlarını** içerir. Her dosya OpenCode'a (MiniMax M3 / OpenRouter) tek
başına yapıştırılacak şekilde yazıldı: bağlam, birebir kod, testler, doğrulama
komutları ve "bitti" kriteri her promptun içinde.

> **Durum (8 Eylül 2026).** T01–T12 kodlandı ve commit edildi: 604 test
> geçiyor, ruff ve mypy temiz. Ama **hiçbir kamera doğrulaması yapılmadı**.
> Çift tık yarıçapları, pinch kilidi süresi, sürükleme eşiği; hepsi
> gerekçelendirilmiş varsayılan, ölçülmüş değer değil. Sıradaki en değerli iş
> yeni kod değil, ölçüm: T15 ve T16'dan sonra bir kalibrasyon ve doğrulama
> oturumu yapın.

## Nasıl kullanılır

1. OpenCode'u projenin ana klasöründe aç:
   `/Users/akndgs/Desktop/Projects/HoloControl`
2. **Her oturumun başında** `00_SYSTEM_PROMPT.md` içeriğini sistem/kalıcı
   talimat olarak ver (OpenCode'da `AGENTS.md` veya system prompt alanı).
   Bu dosya projenin dokunulmaz kurallarını içerir; onsuz zayıf model
   güvenlik kurallarını çiğner.
3. Sonra sıradaki görev dosyasını mesaj olarak yapıştır.
4. Model bitirdiğinde `uv run pytest -q` çıktısını iste, sonra promptun
   sonundaki **DONE WHEN** listesini kontrol et.
5. Kamerayla test gerektiren görevlerde promptun sonunda sana özel bir
   **kontrol listesi** var; onu uygula ve sonucu bir sonraki göreve taşı.
6. Görev tamamlanınca commit'le, sonra bir sonraki dosyaya geç.

**Bir oturumda tek görev çalıştır.** Zayıf modele iki görevi birden verirsen
ikisini de yarım bırakır.

## Sıra ve durum

| # | Dosya | Ne yapar | Durum | Kamera |
|---|-------|----------|-------|--------|
| T01 | `T01_commit_phase4.md` | Bekleyen Phase 4.1–4.2.3 işini commit'ler | bitti | hayır |
| T02 | `T02_fix_debug_view_bug.md` | Overlay'deki gizli NameError'ı düzeltir | bitti | hayır |
| T03 | `T03_repo_hygiene.md` | Raporları taşır, CHANGELOG, README | bitti | hayır |
| T04 | `T04_lint_typecheck_ci.md` | ruff + mypy + GitHub Actions | bitti | hayır |
| T05 | `T05_trace_recorder.md` | `--trace` ile JSONL kayıt (sadece sayılar) | bitti | **evet** |
| T06 | `T06_trace_replay.md` | Kaydı offline oynatan CLI + test altyapısı | bitti | hayır |
| T07 | `T07_double_click_reason.md` | "Çift tık neden olmadı" sebep kodları | bitti | **evet** |
| T08 | `T08_pinch_lock_drag_slop.md` | Pinch anında imleç kilidi + sürükleme eşiği | bitti | **evet** |
| T09 | `T09_second_click_snap.md` | İkinci tıkı ilk tık noktasına çeker | bitti | **evet** |
| T10 | `T10_primed_confirm.md` | Tık sonrası hızlandırılmış onay kareleri | bitti | **evet** |
| T11 | `T11_calibration_noise_guard.md` | Kalibrasyona gürültü payı koyar | bitti | **evet** |
| T12 | `T12_session_extraction.md` | `main.py`'yi `Session` sınıfına böler | bitti (yarım) | hayır |
| **T15** | `T15_documentation_sync.md` | Belgeleri kodla eşitler | **sıradaki** | hayır |
| **T16** | `T16_finish_session_extraction.md` | Buton mantığını `Session`'a taşır, tekrarı siler | bekliyor | **evet** |
| T13 | `T13_session_metrics.md` | Oturum sonu ölçüm özeti | bekliyor | hayır |
| T14 | `T14_settings_and_profiles.md` | Ayar dosyası + profil yönetimi | bekliyor | hayır |
| T17 | `T17_engage_disengage.md` | Açma/kapama jesti, güvenli başlangıç | bekliyor | **evet** |
| T18 | `T18_pose_calibration.md` | Poz kalibrasyonu + karışıklık matrisi | bekliyor | **evet** |
| T19 | `T19_right_click.md` | Başparmak-orta parmak ile sağ tık | bekliyor | **evet** |
| T20 | `T20_scroll.md` | Kaydırma | bekliyor | **evet** |
| T21 | `T21_headless_and_hud.md` | Penceresiz mod + yerel durum paneli | bekliyor | **evet** |
| T22 | `T22_adr_app_shell.md` | Paketleme kararı (ADR) + sonraki promptlar | bekliyor | hayır |

### Neden bu sıra

T15 ve T16 önce, çünkü belgeler kodla çelişiyor ve buton mantığı iki yerde
birden duruyor; ikisi de yeni özellik eklemeyi riskli yapıyor. Sonra bir
**kalibrasyon ve doğrulama oturumu** yapın (aşağıda), çünkü T08–T11'in işe
yarayıp yaramadığı hâlâ bilinmiyor. T17 yeni jestlerden önce, çünkü açma
kapama düğmesi olmadan daha fazla güç eklemek güvenli değil. T18 hem T19 hem
T20'den önce, çünkü poz sınıflandırıcının hata oranı ölçülmeden onun üstüne
jest kurmak tahmine dayanır.

## Ara adım: kalibrasyon ve doğrulama oturumu

T16'dan sonra, yeni özelliklere geçmeden önce bunu **sen** yap:

```bash
uv run holocontrol --pinch-calibrate --save-profile pinch_profile_v2.json
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --pinch-profile pinch_profile_v2.json --trace ~/holo_validate.jsonl
```

Yirmi kez çift pinch yap, kaçının açıldığını say. Sonra:

```bash
uv run holocontrol-replay ~/holo_validate.jsonl --double-click-report
```

Bu rapor bütün T08–T11 çalışmasının işe yarayıp yaramadığını söyler. Sonucu
bana ya da modele ver; eşikler oradan ayarlanacak.

## Kamera testi yaparken

Gerçek fare hareket eden komutları **sen** çalıştır, model değil:

```bash
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --pinch-profile pinch_profile_v2.json
```

Model sadece `--real-cursor-dry-run` ve `uv run pytest` çalıştırabilir.

## Model bir şeyi yapamazsa

Promptların hepsinde "eğer yapamıyorsan dur ve raporla" kuralı var. Model
uydurmaya başlarsa (olmayan dosya, olmayan fonksiyon), oturumu kes, aynı
promptu yeni oturumda tekrar ver. Bölünmüş bağlam zayıf modelde en büyük
hata kaynağı.
