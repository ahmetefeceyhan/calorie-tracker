# Haftalık Yol Planı

30 Aralık'tan sonra yeni özellik yok. Stretch işler yalnızca MVP sağlamsa 5. haftada. GitHub'da her hafta bir milestone (`scripts/issues.yaml` ile otomatik oluşturulur).
Ayrıntılı, kabul kriterli listeler: [`docs/checklist/`](checklist/).

> **Takvim uyarısı (16 Aralık):** depo bugün kuruluyor; Hafta 1–2 tarihleri geçti. Ekip yeni tarihlere karar verince bu belge ve `scripts/issues.yaml` birlikte güncellenmeli.

## Hafta 1 · 3–9 Aralık — Temeller
- [ ] **A:** Flutter iskeleti, iOS + Android build, modül arayüzleri (`core/ports.dart`) + sahte modüller, CI
- [ ] **B:** TurkishFoods-25 bölümleri, fine-tune'u başlatma, ilk doğruluk değerleri, hazır SigLIP2 LiteRT modeliyle cihazda hız denemesi
- [ ] **C:** FPB ve Nutrition5k hazırlığı, 25 yemek için besin tablosu taslağı, TürKomp erişim kontrolü
- [ ] **Hep birlikte:** `contracts/` JSON şemaları, araç imzaları ve `core/ports.dart` donar (v1)

## Hafta 2 · 10–16 Aralık
- [ ] **A:** Kamera → sonuç ekranı, `contracts.dart` tam eşleme + `AgentTools` implementasyonu (sahte modüllerle uçtan uca)
- [ ] **B:** Temperature scaling, LiteRT dönüşümü ve quantization hattı, geometri Python prototipi (elips, homografi, maske)
- [ ] **C:** Genel gramaj öncülü fit'i, sanal kullanıcı simülatörü

## Hafta 3 · 17–23 Aralık
- [ ] **A:** Slider ve günlük ekranları, SQLite şeması, durum makinesi v1
- [ ] **B:** Geometrinin FPB'de değerlendirilmesi, quantization doğruluk ölçümü, cihazda LiteRT sınıflandırıcı (`FoodClassifier`)
- [ ] **C:** Kişisel Bayesçi model, k-NN hafızası, öğrenme eğrisi deneyleri (0/1/3/5/10 etiket)

## Hafta 4 · 24–30 Aralık — MVP DONAR
- [ ] **A:** Sentetik diyalog üretimi + FunctionGemma fine-tune, `flutter_edge_ai` entegrasyonu, model indirme ekranı
- [ ] **B:** Geometrinin Dart portu (opencv_dart)
- [ ] **C:** Bandit; M3 + M4'ün Dart'a taşınması + golden testler
- [ ] **Hep birlikte:** uçtan uca akış iki platformda çalışıyor → `v0.1-mvp` tag'i

## Hafta 5 · 31 Aralık–6 Ocak — Değerlendirme
- [ ] **A:** LLM düşme senaryoları, performans / bellek / pil ölçümleri
- [ ] **B:** Stretch: derinlikten tabak çapı, çoklu yemek
- [ ] **C:** Simülasyon deneyleri, anchoring ve bandit ablation'ları

## Hafta 6 · 7–13 Ocak — Rapor ve demo
- [ ] **Hep birlikte:** rapor, demo senaryosu + prova, lisans kontrolü, açık kaynak yayını (`v1.0`)

## MVP tanımı (Hafta 4 sonu kabul kriteri)
1. Fotoğraf → top-k → slider → günlük akışı iOS ve Android'de LLM **olmadan** çalışıyor.
2. Slider değeri M3 posterior'unu güncelliyor; bir sonraki tahmin değişiyor.
3. Günlük ekranında kcal + makrolar doğru toplanıyor.
4. Tüm sözleşme testleri (Python + Dart) yeşil.
