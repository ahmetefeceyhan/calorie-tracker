# Yol Planı (sıkıştırılmış takvim)

**17 Aralık 2026 kararı:** depo 16 Aralık'ta kuruldu; plan kapsamdan hiçbir şey çıkarılmadan 17 Aralık–13 Ocak'a
sıkıştırıldı. Her aşama ~5 gün, tatillerde normal çalışılır. **Teslim tarihi henüz kesin değil — 13 Ocak varsayılıyor;**
tarih netleşince bu belge, `scripts/issues.yaml` ve GitHub milestone'ları birlikte kaydırılır.

Kurallar:
- **4 Ocak'tan (MVP) sonra yeni özellik yok.** Stretch işler yalnızca MVP sağlamsa H5'te.
- Uzun süren işler (SigLIP2 fine-tune, sentetik diyalog üretimi, FunctionGemma fine-tune) **erken başlatılır** ve arka planda
  koşarken diğer işlere devam edilir.
- Rapor bölümü, modül bittikçe yazılır; H6'ya bırakılmaz.
- Senkron: her aşamanın son günü 30 dk (biten / takılan / arayüz değişikliği → `docs/toplanti-notlari.md`).

Ayrıntılı, kabul kriterli listeler: [`docs/checklist/`](checklist/). GitHub'da her aşama bir milestone.

| Aşama | Tarih | Gün | Milestone |
|---|---|---|---|
| H1 Temeller | 17–20 Aralık | 4 | `H1 Temeller` |
| H2 | 21–25 Aralık | 5 | `H2` |
| H3 | 26–30 Aralık | 5 | `H3` |
| H4 MVP | 31 Aralık–4 Ocak | 5 | `H4 MVP` → `v0.1-mvp` |
| H5 Değerlendirme | 5–9 Ocak | 5 | `H5 Değerlendirme` |
| H6 Rapor ve Demo | 10–13 Ocak | 4 | `H6 Rapor ve Demo` → `v1.0` |

## H1 · 17–20 Aralık — Temeller
- [ ] **A:** Flutter iskeleti, iOS + Android build, modül arayüzleri (`core/ports.dart`) + sahte modüller, CI
- [ ] **B:** TurkishFoods-25 bölümleri, fine-tune'u başlatma, ilk doğruluk değerleri, hazır SigLIP2 LiteRT modeliyle cihazda hız denemesi
- [ ] **C:** FPB ve Nutrition5k hazırlığı, 25 yemek için besin tablosu taslağı, TürKomp erişim kontrolü
- [ ] **Hep birlikte:** `contracts/` JSON şemaları, araç imzaları ve `core/ports.dart` donar (v1)

## H2 · 21–25 Aralık
- [ ] **A:** Kamera → sonuç ekranı, `contracts.dart` tam eşleme + `AgentTools` implementasyonu (sahte modüllerle uçtan uca)
- [ ] **B:** Temperature scaling, LiteRT dönüşümü ve quantization hattı, geometri Python prototipi (elips, homografi, maske)
- [ ] **C:** Genel gramaj öncülü fit'i, sanal kullanıcı simülatörü

## H3 · 26–30 Aralık
- [ ] **A:** Slider ve günlük ekranları, SQLite şeması, durum makinesi v1
- [ ] **B:** Geometrinin FPB'de değerlendirilmesi, quantization doğruluk ölçümü, cihazda LiteRT sınıflandırıcı (`FoodClassifier`)
- [ ] **C:** Kişisel Bayesçi model, k-NN hafızası, öğrenme eğrisi deneyleri (0/1/3/5/10 etiket)

## H4 · 31 Aralık–4 Ocak — MVP DONAR
- [ ] **A:** Sentetik diyalog üretimi + FunctionGemma fine-tune, `flutter_edge_ai` entegrasyonu, model indirme ekranı
- [ ] **B:** Geometrinin Dart portu (opencv_dart)
- [ ] **C:** Bandit; M3 + M4'ün Dart'a taşınması + golden testler
- [ ] **Hep birlikte:** uçtan uca akış iki platformda çalışıyor → `v0.1-mvp` tag'i

## H5 · 5–9 Ocak — Değerlendirme
- [ ] **A:** LLM düşme senaryoları, performans / bellek / pil ölçümleri
- [ ] **B:** Stretch: derinlikten tabak çapı, çoklu yemek
- [ ] **C:** Simülasyon deneyleri, anchoring ve bandit ablation'ları

## H6 · 10–13 Ocak — Rapor ve demo
- [ ] **Hep birlikte:** rapor, demo senaryosu + prova, lisans kontrolü, açık kaynak yayını (`v1.0`)

## MVP tanımı (H4 sonu, 4 Ocak kabul kriteri)
1. Fotoğraf → top-k → slider → günlük akışı iOS ve Android'de LLM **olmadan** çalışıyor.
2. Slider değeri M3 posterior'unu güncelliyor; bir sonraki tahmin değişiyor.
3. Günlük ekranında kcal + makrolar doğru toplanıyor.
4. Tüm sözleşme testleri (Python + Dart) yeşil.
