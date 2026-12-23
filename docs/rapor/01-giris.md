# Giriş

_Sahibi: Hep birlikte (taslak: Rol C)_

## Problem

Kalori takibinde zor olan yalnız yemeğin adı değil, **miktarıdır**. Fotoğraftan yemek sınıfı bugün yüksek doğrulukla
tanınabiliyor; porsiyonun kaç gram olduğu ise tek bir fotoğrafta büyük ölçüde belirsiz kalıyor ve kişiden kişiye
değişiyor. Elle gram girmek de kullanıcıyı yoruyor. Bu projenin sorusu şu: **kullanıcıyı en az rahatsız ederek, kişiye
uyum sağlayan bir porsiyon tahmini telefonda yapılabilir mi?**

## Hedef

Fotoğraf çek → yemek tanınsın → gramaj tahmin edilsin → gerekiyorsa soru sorulsun → öğün günlüğe yazılsın.
Her şey cihazda çalışır (iOS ve Android); sunucu ve API yoktur. İnternet yalnız ilk açılışta model dosyalarını indirmek
için gerekir. Kapsam 25 Türk yemeği sınıfıdır (TurkishFoods-25).

## Katkılar

1. **Agentic akış (M5).** Ajan, görüntü araçlarını çağırır ve kullanıcıya yalnız politikanın gerekli gördüğü soruyu sorar.
   Varsayılan yol deterministik bir durum makinesidir; küçük bir dil modeli (FunctionGemma 270M) yalnız serbest metin için
   devreye girecek şekilde tasarlandı ve başarısız olursa akış durum makinesinde sürer ([rapor 08](08-m5-ajan.md)).
2. **Kişiselleştirilmiş gramaj (M2 + M3).** Tabağı referans alan, eğitim gerektirmeyen geometri
   ([rapor 05](05-m2-geometri.md)) ve genel bir öncülden başlayıp kullanıcının etiketleriyle güncellenen Bayesçi model ile
   k-NN belleği ([rapor 06](06-m3-kisisel-model.md)).
3. **Soru sorma politikası (M4).** Kullanıcı eforu ile tahmin hatası arasındaki dengeyi öğrenmeyi deneyen lineer Thompson
   sampling bandit'i ([rapor 07](07-m4-bandit.md)).

## Sistem özeti

| Modül | Görev | Rapor |
|---|---|---|
| M1 | Yemek tanıma (SigLIP2-base, fine-tune, LiteRT) | [04](04-m1-tanima.md) |
| M2 | Tabak ve yemek geometrisi, isteğe bağlı derinlik | [05](05-m2-geometri.md) |
| M3 | Kişisel porsiyon modeli | [06](06-m3-kisisel-model.md) |
| M4 | Soru sorma politikası | [07](07-m4-bandit.md) |
| M5 | Ajan | [08](08-m5-ajan.md) |
| M6 | Besin tablosu (USDA FoodData Central + tarif varsayımları) | [03](03-mimari.md) |
| M7 | Ekranlar ve SQLite günlük | [03](03-mimari.md) |

İlgili çalışmalar [rapor 02](02-literatur.md)'de, mimari ve veri akışı [rapor 03](03-mimari.md)'te, cihaz ölçümleri
[rapor 09](09-degerlendirme.md)'da, bütün sistemi ilgilendiren sınırlar [rapor 10](10-sinirliliklar.md)'da, sonuçlar
[rapor 11](11-sonuc.md)'de, yeniden üretme komutları [ekte](12-ekler.md)'dir.

## Başlıca bulgular

Olumlu ve olumsuz sonuçlar birlikte raporlanır: tanıma, test setinde %96,2 top-1'e ulaşır. Buna karşılık tek fotoğraftan
alan geometrisi Food Portion Benchmark'ta porsiyonları şansın pek üstünde ayırt edemez, kişisel modelde geometri
katsayısı sıfırdır ve soru sorma bandit'i simülasyonda "hiç sorma" politikasıyla eşit çıkar.
