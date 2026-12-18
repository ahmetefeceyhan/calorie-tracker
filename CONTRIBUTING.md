# Katkı Kuralları

Klasörler, bağımlılık yönü ve adlandırma: [docs/YAPI.md](docs/YAPI.md). Bu belge iş akışını anlatır.

## Branch
- `main` korumalı: doğrudan push yok; PR + yeşil CI + branch `main` ile güncel olmalı. Onay zorunlu değil: CI yeşilse PR sahibi kendi merge eder.
- Zorunlu CI kontrolleri: `python-test`, `flutter-test`, `android` (her PR'da çalışır). `ios` yalnızca `main`'e merge sonrası
  çalışır (macOS dakikası pahalı); kırmızı olursa düzeltme PR'ı öncelikli.
- Branch adı: `<rol>/<modül>-<kısa-açıklama>` → `a/m7-slider`, `b/m1-litert`, `c/m3-knn`.

## Commit
`<modül>: <ne yaptı>` → `m3: kapalı form posterior güncellemesi`, `contracts: geometry v2`, `ci: android build`.

## PR
- Küçük tut (< ~400 satır). Bir PR = bir iş (bir issue).
- PR açmadan önce `make lint` ve `make test`.
- `contracts/` veya `app/lib/core/` değişikliği **ayrı PR**; merge etmeden önce diğer iki kişi PR'a bakar (GitHub zorlamıyor, ekip kuralı). Uyumsuz değişiklikte `schema_version` artar.
- Büyük model/veri dosyası commit'lenmez; ağırlıklar GitHub Releases'a (SHA-256 ile).
- Yeni paket = onu ilk kullanan PR; `pubspec.lock` da commit'lenir.

## Ortam
- Python 3.11: `cd ml && pip install -e ".[dev]"`. Eğitim için `.[train]`, ajan fine-tune için `.[agent]`.
- Flutter 3.50.3. iOS build için macOS gerekir — kimin Mac'i varsa iOS testi ondan.
- Biçim: `make format` (ruff + dart format, satır 120). CI biçim farkında kırılır.

## Python ↔ Dart eşdeğerliği
M1 ön işleme, M2, M3, M4 Python'da prototiplenir, Dart'a modülün **sahibi** tarafından port edilir.
Her port için `contracts/examples/` altına golden girdi/çıktı eklenir ve iki tarafta da test edilir.
