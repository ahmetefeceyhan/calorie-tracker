# Sınırlılıklar

_Sahibi: Hep birlikte (taslak: Rol C)_

Modüllerin kendi sınırları ilgili bölümlerde ayrıntılı yazılıdır ([04](04-m1-tanima.md), [05](05-m2-geometri.md),
[06](06-m3-kisisel-model.md), [07](07-m4-bandit.md), [08](08-m5-ajan.md)). Burada bütün sistemi ilgilendirenler var.

## Uçtan uca doğruluk ölçülmedi

Modüller ayrı ayrı ölçüldü. Gerçek kullanım fotoğrafları üzerinde, tartılmış gramla **fotoğraftan günlüğe** doğruluk
henüz ölçülmedi ([rapor 09](09-degerlendirme.md)). Bu yüzden "uygulama gramı şu hatayla tahmin eder" diyemiyoruz.

## Porsiyon tahmini görüntüden çok öncüle ve etikete dayanıyor

- Food Portion Benchmark'ta geometrik alan oranı aynı yemeğin porsiyonlarını şans düzeyinin pek üstünde sıralayamadı;
  derinlikli hacim sıralamayı 0,65'e çıkardı ama tabak bulunamayan fotoğraflarda hiç yok ([rapor 05](05-m2-geometri.md)).
- Kişisel modelde bütün görüntü özelliklerinin katsayısı sıfırdır (β = 0). Kullanıcı hiç etiket vermediyse tahmin sınıf
  öncülüdür ([rapor 06](06-m3-kisisel-model.md)).
- 25 sınıfın 14'ünde öncül, veriden değil varsayılan tipik porsiyondan gelir.

## Kişiselleştirme ve soru politikası simülasyonla ölçüldü

Kullanıcılar sanaldır. Alışkanlık büyüklüğü, çapalama, tartma sıklığı, soru maliyeti ve yanlış sınıfın hep fark edildiği
varsayımları gerçek kullanıcıyla doğrulanmadı. Simülasyon havuzu 10 sınıflıdır. Sayılar yöntemlerin birbirine göre
durumunu gösterir; gerçek kullanımdaki hata değerleri olarak okunmamalıdır.

## Veri

- Tanıma tek bir veri setine dayanıyor; fotoğraflar çoğunlukla tarif sitelerinden ve telefon fotoğraflarına aktarım
  ölçülmedi. Test görüntülerinin bir kısmının eğitim setinde kopyası var ([rapor 04](04-m1-tanima.md)).
- TurkishFoods-25 görsellerinin kaynağı ve hakkı doğrulanamadı ([lisans envanteri](../LISANSLAR.md)).
- Besin değerleri tarif varsayımına dayanır; aynı adlı yemeğin gerçek tarifi belirgin farklı olabilir. 25 sınıf dışındaki
  yiyecekler tabloda yoktur.

## Cihaz ve dil modeli

- Hız ve bellek iki cihazda ölçüldü: bir iPhone ve orta sınıf bir Android tablet; pil ölçülmedi. Tablette
  çıkarım iPhone'dan 7–9 kat yavaş, kullanıcının beklediği süre ~1,4 sn. Bellek tepesi 1,0–1,4 GB; düşük RAM'li
  telefonlarda risk ([rapor 09](09-degerlendirme.md)).
- Dil modeli 72 elle yazılmış cümleyle değerlendirildi: fine-tune sonrası araç adı %85, tam eşleşme %65. Sayı, miktar ve
  zaman ifadelerinde zayıf; seçili yemeği yanlışlıkla kaydettiği iki örnek koruma kuralından da geçiyor
  ([rapor 08](08-m5-ajan.md)). Cihazdaki gecikme ve düşme oranı henüz ölçülmedi.

## Lisans

M3 asset'leri CC BY-NC 4.0 verisinden türetildiği için uygulama bu hâliyle ticari kullanıma kapalıdır. Derinlik modelinin
(metric checkpoint) lisansı doğrulanamadı ([lisans envanteri](../LISANSLAR.md)).
