# OpenCode implementation prompt pack

Bu klasör, HoloControl'ü prototipten çalışan bir ürüne taşıyan **sıralı görev
promptlarını** içerir. Her dosya OpenCode'a (MiniMax M3 / OpenRouter) tek
başına yapıştırılacak şekilde yazıldı: bağlam, birebir kod, testler, doğrulama
komutları ve "bitti" kriteri her promptun içinde.

## Nasıl kullanılır

1. OpenCode'u projenin ana klasöründe aç:
   `/Users/akndgs/Desktop/Projects/HoloControl`
2. **Her oturumun başında** `00_SYSTEM_PROMPT.md` içeriğini sistem/kalıcı
   talimat olarak ver (OpenCode'da `AGENTS.md` veya system prompt alanı).
   Bu dosya projenin dokunulmaz kurallarını içerir; onsuz zayıf model
   güvenlik kurallarını çiğner.
3. Sonra sıradaki görev dosyasını (`T01...`, `T02...`) mesaj olarak yapıştır.
4. Model bitirdiğinde `uv run pytest -q` çıktısını iste, sonra promptun
   sonundaki **DONE WHEN** listesini kontrol et.
5. Kamerayla test gerektiren görevlerde promptun sonunda sana özel bir
   **kontrol listesi** var; onu uygula ve sonucu bir sonraki göreve taşı.
6. Görev tamamlanınca commit'le, sonra bir sonraki dosyaya geç.

**Bir oturumda tek görev çalıştır.** Zayıf modele iki görevi birden verirsen
ikisini de yarım bırakır.

## Sıra ve bağımlılıklar

| # | Dosya | Ne yapar | Kamera testi |
|---|-------|----------|--------------|
| T01 | `T01_commit_phase4.md` | Bekleyen Phase 4.1–4.2.3 işini commit'ler | hayır |
| T02 | `T02_fix_debug_view_bug.md` | Overlay'deki gizli NameError'ı düzeltir | hayır |
| T03 | `T03_repo_hygiene.md` | Raporları `docs/reports/`e taşır, CHANGELOG, README | hayır |
| T04 | `T04_lint_typecheck_ci.md` | ruff + mypy + GitHub Actions | hayır |
| T05 | `T05_trace_recorder.md` | `--trace` ile JSONL kayıt (sadece sayılar) | **evet** |
| T06 | `T06_trace_replay.md` | Kaydı offline oynatan CLI + test altyapısı | hayır |
| T07 | `T07_double_click_reason.md` | "Çift tık neden olmadı" sebep kodları | **evet** |
| T08 | `T08_pinch_lock_drag_slop.md` | Pinch anında imleç kilidi + sürükleme eşiği | **evet** |
| T09 | `T09_second_click_snap.md` | İkinci tıkı ilk tık noktasına çeker | **evet** |
| T10 | `T10_primed_confirm.md` | Tık sonrası hızlandırılmış onay kareleri | **evet** |
| T11 | `T11_calibration_noise_guard.md` | Kalibrasyona gürültü payı koyar | **evet** |
| T12 | `T12_session_extraction.md` | `main.py`'yi `Session` sınıfına böler | hayır |
| T13 | `T13_session_metrics.md` | Oturum sonu ölçüm özeti | hayır |
| T14 | `T14_settings_and_profiles.md` | Ayar dosyası + profil yönetimi | hayır |

T05 ve T06 kritik: onlar bitmeden T07–T11'i yapma. Çift tıklama sorununu
tahminle değil, kayıtla çözeceğiz.

## Bu paketten önce yapılacak tek şey

Bu dokümanlar `claude/hand-tracking-control-review-296caa` dalında.
Ana dala almak için (T01 bunu zaten anlatıyor):

```bash
cd /Users/akndgs/Desktop/Projects/HoloControl
git merge --no-ff claude/hand-tracking-control-review-296caa
```

## Kamera testi yaparken

Gerçek fare hareket eden komutları **sen** çalıştır, model değil:

```bash
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --pinch-profile pinch_profile_mp01021.json
```

Model sadece `--real-cursor-dry-run` ve `uv run pytest` çalıştırabilir.

## Model bir şeyi yapamazsa

Promptların hepsinde "eğer yapamıyorsan dur ve raporla" kuralı var. Model
uydurmaya başlarsa (olmayan dosya, olmayan fonksiyon), oturumu kes, aynı
promptu yeni oturumda tekrar ver. Bölünmüş bağlam zayıf modelde en büyük
hata kaynağı.
