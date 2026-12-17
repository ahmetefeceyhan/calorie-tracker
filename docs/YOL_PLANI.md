# Yol Planı (sıkıştırılmış takvim — teslim 30 Aralık)

**17 Aralık 2026 kararı:** teslim **30 Aralık** olabilir; plan kapsamdan hiçbir şey çıkarılmadan 17–30 Aralık'a (14 gün)
sıkıştırıldı. Aşamalar 1–3 gün, hafta sonu ve tatillerde normal çalışılır. Teslim tarihi kesinleşmedi; değişirse bu belge,
`scripts/issues.yaml` ve GitHub milestone'ları birlikte kaydırılır.

Kurallar:
- **Arayüzler 18 Aralık akşamı donar** (`contracts/` + `app/lib/core/ports.dart`). Bundan sonra herkes yalnızca kendi modülünde çalışır.
- **27 Aralık'tan (MVP) sonra yeni özellik yok.** Stretch işler yalnızca MVP sağlamsa H5'te.
- Uzun süren işler **bugün başlar** ve arka planda koşar: SigLIP2 fine-tune (B), FPB/N5k hazırlığı (C), FunctionGemma test seti +
  diyalog üretimi (A, H2'de).
- Python prototipi ile Dart portu **paralel** yürür: Python'da biten fonksiyon aynı gün golden örneğiyle Dart'a geçer.
- Rapor bölümü modül bittikçe yazılır; H6'da yalnızca birleştirme ve demo yapılır.
- Senkron: her gün 15 dk (biten / takılan / arayüz değişikliği → `docs/toplanti-notlari.md`).

Ayrıntılı, kabul kriterli listeler: [`docs/checklist/`](checklist/). GitHub'da her aşama bir milestone.

| Aşama | Tarih | Gün | Milestone |
|---|---|---|---|
| H1 Temeller | 17–18 Aralık | 2 | `H1 Temeller` → arayüzler v1 |
| H2 | 19–21 Aralık | 3 | `H2` |
| H3 | 22–24 Aralık | 3 | `H3` |
| H4 MVP | 25–27 Aralık | 3 | `H4 MVP` → `v0.1-mvp` |
| H5 Değerlendirme | 28–29 Aralık | 2 | `H5 Değerlendirme` |
| H6 Rapor ve Demo | 30 Aralık | 1 | `H6 Rapor ve Demo` → `v1.0` |

## H1 · 17–18 Aralık — Temeller
- [ ] **A:** Flutter iskeleti, iOS + Android build, modül arayüzleri (`core/ports.dart`) + sahte modüller, CI
- [ ] **B:** TurkishFoods-25 bölümleri, fine-tune'u başlatma, ilk doğruluk değerleri, hazır SigLIP2 LiteRT modeliyle cihazda hız denemesi
- [ ] **C:** FPB ve Nutrition5k hazırlığı, 25 yemek için besin tablosu taslağı, TürKomp erişim kontrolü
- [ ] **Hep birlikte:** `contracts/` JSON şemaları, araç imzaları ve `core/ports.dart` donar (v1)

## H2 · 19–21 Aralık
- [ ] **A:** Kamera → sonuç ekranı, `contracts.dart` tam eşleme + `AgentTools` implementasyonu (sahte modüllerle uçtan uca)
- [ ] **B:** Temperature scaling, LiteRT dönüşümü ve quantization hattı, geometri Python prototipi (elips, homografi, maske)
- [ ] **C:** Genel gramaj öncülü fit'i, sanal kullanıcı simülatörü

## H3 · 22–24 Aralık
- [ ] **A:** Slider ve günlük ekranları, SQLite şeması, durum makinesi v1
- [ ] **B:** Geometrinin FPB'de değerlendirilmesi, quantization doğruluk ölçümü, cihazda LiteRT sınıflandırıcı (`FoodClassifier`)
- [ ] **C:** Kişisel Bayesçi model, k-NN hafızası, öğrenme eğrisi deneyleri (0/1/3/5/10 etiket)

## H4 · 25–27 Aralık — MVP DONAR
- [ ] **A:** Sentetik diyalog üretimi + FunctionGemma fine-tune, `flutter_edge_ai` entegrasyonu, model indirme ekranı
- [ ] **B:** Geometrinin Dart portu (opencv_dart)
- [ ] **C:** Bandit; M3 + M4'ün Dart'a taşınması + golden testler
- [ ] **Hep birlikte:** uçtan uca akış iki platformda çalışıyor → `v0.1-mvp` tag'i

## H5 · 28–29 Aralık — Değerlendirme
- [ ] **A:** LLM düşme senaryoları, performans / bellek / pil ölçümleri
- [ ] **B:** Stretch: derinlikten tabak çapı, çoklu yemek
- [ ] **C:** Simülasyon deneyleri, anchoring ve bandit ablation'ları

## H6 · 30 Aralık — Rapor ve demo
- [ ] **Hep birlikte:** rapor, demo senaryosu + prova, lisans kontrolü, açık kaynak yayını (`v1.0`)

## MVP tanımı (H4 sonu, 27 Aralık kabul kriteri)
1. Fotoğraf → top-k → slider → günlük akışı iOS ve Android'de LLM **olmadan** çalışıyor.
2. Slider değeri M3 posterior'unu güncelliyor; bir sonraki tahmin değişiyor.
3. Günlük ekranında kcal + makrolar doğru toplanıyor.
4. Tüm sözleşme testleri (Python + Dart) yeşil.
