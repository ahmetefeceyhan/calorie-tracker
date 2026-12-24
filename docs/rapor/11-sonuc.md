# Sonuç

_Sahibi: Hep birlikte (taslak: Rol C)_

Tamamen cihazda çalışan bir akış kuruldu: tanıma, geometri, kişisel porsiyon modeli, soru politikası ve ajan tek
uygulamada birleşti ([rapor 03](03-mimari.md)). Başlangıç sorusuna ("az soruyla, kişiye uyum sağlayan porsiyon tahmini")
verilen cevap, her parça için aynı güçte değil.

## Neler işe yaradı

- **Tanıma.** Fine-tune edilmiş SigLIP2-base test setinde %96,2 top-1 verdi; cihaz biçimi (dyn8) aynı doğruluğu korudu
  ([rapor 04](04-m1-tanima.md)). iPhone'da M1 çıkarımı 20 ms, fotoğraftan sınıf olasılıklarına 502 ms; orta sınıf bir Android tablette 189 ms ve
  728 ms ([rapor 09](09-degerlendirme.md)). Bellek tepesi iki cihazda 1,0–1,4 GB.
- **Kullanıcıdan öğrenme.** Simülasyonda Bayes + k-NN modeli, sınıfta en az 10 etiketle log-MAE'yi alışkanlıklı
  grupta 0,341'den (sınıf medyanı) 0,173'e indirdi. Daha zor taban olan **kullanıcının kendi etiket medyanını** (0,186) da
  geçti: fark +0,0109 [+0,0035; +0,0184], kontrol grubunda +0,0120 [+0,0063; +0,0177]
  ([rapor 06](06-m3-kisisel-model.md)).

## Neler beklendiği gibi çıkmadı

- **Geometri.** Tek fotoğraftan alan oranı porsiyonu ayırt etmeye yetmedi; kişisel modelde katsayısı sıfır bırakıldı
  (β = 0). Derinlikli hacim sıralamayı iyileştirdi ama porsiyon tahmininde anlamlı kazanç vermedi
  ([rapor 05](05-m2-geometri.md), [rapor 06](06-m3-kisisel-model.md)).
- **Bayes tek başına.** Saf bir tabanı (etiket medyanı) geçmedi; üstünlüğü k-NN eklenince geldi. Bayes'in kendi katkısı
  o sınıftan hiç etiket yokken (alışkanlıklı grupta) ve bir güven aralığı verebilmesindedir.
- **Bandit.** Kural politikasını geçti (0,022 ödül farkı), ama **"hiç sorma" ile eşit çıktı** (+0,0003, güven aralığı 0'ı
  içerir) ve bağlam özelliklerinden anlamlı katkı görmedi. Bunun bir kısmı ortam varsayımından gelir: yanlış sınıfı
  kullanıcı hep fark edip düzeltiyor, böylece sınıfı sormanın faydası kalmıyor ([rapor 07](07-m4-bandit.md)).

## Çıkarım

Bu veriyle porsiyon tahmininde en güvenilir bilgi kaynağı **kullanıcının kendi düzeltmeleri** oldu; görüntü ise asıl
olarak "ne yemek" sorusunu çözdü. Soru politikasının değeri ancak gerçek kullanıcı davranışı ölçülünce anlaşılabilir.

## Sonraki adımlar

1. Gerçek telefonla, tartılmış porsiyonlardan küçük bir set toplamak; uçtan uca hatayı ölçmek ve geometri katsayılarını
   bu veriyle yeniden fit etmek.
2. Gerçek kullanıcıda soru maliyetini ve sessiz sınıf hatasını ölçmek; simülatörü buna göre kalibre etmek.
3. Dil modelinin fine-tune ve cihaz sonuçlarını tamamlamak; pil tüketimini ölçmek.
4. Ticari bir sürüm düşünülürse öncülü ticari kullanıma açık veriyle yeniden üretmek
   ([lisans envanteri](../LISANSLAR.md)).
