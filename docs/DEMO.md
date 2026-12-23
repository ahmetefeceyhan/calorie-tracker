# Demo senaryosu (#40) — taslak

Süre hedefi: 6–8 dakika. Gerekenler:
- Bir iPhone ve bir Android, ikisinde de modeller önceden indirilmiş. Demo sırasında internet gerekmez; uçak modu
  gösterilebilir.
- Mutfak tartısı.
- Üç tabak:
  1. tek yemek (ör. kuru fasulye),
  2. tabağı küçük olan bir yemek (ör. kısır),
  3. iki kaplı bir sofra (ör. yemek + tatlı).
- Projektöre ekran yansıtma.

## Akış

| # | Ne gösteriliyor | Ne söyleniyor | Modül |
|---|---|---|---|
| 1 | Uçak modu açık, uygulama açılıyor | "Her şey telefonda; fotoğraf ve günlük cihazdan çıkmıyor." | M7 |
| 2 | Tabak 1'in fotoğrafı → top-k çipleri | "SigLIP2 tabanlı sınıflandırıcı, 25 Türk yemeği, kalibre olasılık." | M1 |
| 3 | Doğru yemek seçilir → slider | "Gramaj: tabak elipsinden alan oranı + kişisel model; %90 aralık slider'ın sınırları." | M2, M3 |
| 4 | Tabak önce tartıda, sonra "Tarttım" ile gerçek gram girilir | "Kullanıcı tartarsa model bunu en güçlü etiket olarak öğrenir." | M3 |
| 5 | Aynı yemeğin ikinci fotoğrafı | "Tahmin değişti, aralık daraldı: model bu kullanıcıyı öğrendi." | M3 |
| 6 | Tabak 2 → politika tabak çapını soruyor ya da geniş slider açıyor | "Her soru bir maliyet; bandit hangi soruyu soracağını öğreniyor." | M4 |
| 7 | Tabak 3 → "2 ayrı kap buldum" | "Birden çok kap ayrı öğün olarak kaydedilir." | M2 (#36) |
| 8 | "Hiçbiri" → serbest metin ("gözlemeydi") | "Dil modeli varsa metni araç çağrısına çevirir; yoksa ya da hata verirse durum makinesi devam eder." | M5 |
| 9 | Günlük ekranı: kcal + makrolar | "Besin değerleri USDA FDC'den, tarif varsayımıyla." | M6, M7 |
| 10 | Ayarlar → yedekle / lisanslar | "Veri kullanıcının; yedeği kendisi alır." | M7 |

## Prova kontrol listesi

- [ ] Her iki telefonda akış baştan sona en az 2 kez denendi
- [ ] Tartılı 5–10 örnek: tahmin, aralık ve gerçek gram tabloya yazıldı (→ `docs/rapor/09-degerlendirme.md`).
  Her örnekte: fotoğraf → doğru yemek → slider'ın iki ucunu not et → **Tarttım** → tartıdaki gram. Sonra Ayarlar →
  Yedekle, JSON'u bilgisayara al ve `python -m kalori.eval_weighed yedek.json --intervals araliklar.csv` (`sira,lo,hi`)
- [ ] Adım 5'teki "öğrenme" önceden aynı yemekle 3–4 öğün girilerek garanti edildi (yeni kurulumda öncül geniştir)
- [ ] Dil modeli yoksa adım 8 durum makinesiyle gösteriliyor (bunu da söylemek bir artı: düşme tasarımı)
- [ ] Yedek plan: canlı akış bozulursa ekran kaydı videosu hazır
- [ ] Süre ölçüldü

## Bilinen tuzaklar (iPhone denemesinden, 23 Aralık)

- İçecek bardağı "kap" sayılabiliyor ve gram soruluyor (sınıflarda içecek yok) → demoda bardak kadraja girmesin.
- Tek tabakta birden çok yemek tek öğün olarak kaydediliyor → demo tabaklarında tek yemek olsun.
