# M4 — Soru sorma politikası (bandit)

_Sahibi: Rol C_

Amaç: her fotoğrafta ajan kullanıcıya neyi sorsun? Her soru zaman ve dokunuş harcar, ama sınıf ya da gramaj hatasını
azaltabilir. Politika altı eylemden birini seçer: `auto_accept_top1` (sınıfı sorma, ilk tahmini kabul et), `show_topk`
(ilk 3 sınıfı göster), `ask_plate` (tabak için ek soru), `quick_log` (gramı tek dokunuşla kabul), `slider_narrow`,
`slider_wide` (gram slider'ı, dar/geniş aralık). Kod: `ml/src/kalori/m4_policy/` (Python) ve `app/lib/m4_policy/`
(Dart); LinTS eylem dizisi iki dilde aynı standart normallerle aynıdır (`m4_bandit_golden.json`, 1e-9).

## Yöntem

**Bağlam** (6 boyut): 1, top-1 olasılığı, top-1 ile top-2 farkı, tabak bulundu mu, M3'ün posterior `log_std`'i,
`past_corrections` (bu sınıfı top-1 gören son 20 öğünde kullanıcının düzeltme oranı, `(k + 5·0,2)/(n + 5)` ile yumuşatılmış).

**Ödül:** `r = −(0,05·dokunuş + 0,01·saniye + 1,0·|log hata| + 1,0·sınıf düzeltildi)`. `log hata = log(kaydedilen gram) −
log(modelin gösterdiği tahmin)`: gerçek gram cihazda bilinmediği için ödül GÖZLENEN hatayla verilir.

**Algoritma.** Eylem başına lineer Thompson sampling (θ ~ N(B⁻¹f, v²B⁻¹), v = 0,5, B başlangıcı λ·I, λ = 1). İlk 10 öğün
kural politikası (güvenli keşif): top-1 olasılığı < 0,85 ise `show_topk`; tabak yoksa `slider_wide`; `log_std` < 0,10 ise
`quick_log`; `log_std` > 0,35 ise `slider_wide`, değilse `slider_narrow`.

## Simülasyon ortamı

`ml/src/kalori/sim/policy_env.py`; varsayımlar dosyanın başında ve **gerçek kullanıcı süreleriyle kalibre edilmedi**:
- Sınıflandırıcı kalibre: top-1 olasılığı p ~ Beta(6; 1,6), doğru olma olasılığı p; yanlışsa doğru sınıf %80 ihtimalle ilk 3'te.
- Yanlış top-1 sınıfını kullanıcı HER ZAMAN fark edip düzeltir (iyimser; sabit ek maliyet, ödülde `sınıf düzeltildi`).
- Gramaj adımı doğru sınıfın M3 posterior'uyla sürer; etiketleme davranışı M3 simülatöründeki gibidir (anchoring α = 0,3,
  tartma %5, dokunmama %20). `quick_log`, tahmin gerçeğe |log| ≤ 0,2 yakınsa kabul edilir, değilse geniş slider açılır.
- Kullanıcı, öğün ve sınıflandırıcı çıktıları eylemden bağımsız çekilir: politikalar eşleşik karşılaştırılır.
- M3 modeli burada yalnız Bayes bileşenidir (k-NN yok); politika bağlamındaki `log_std` zaten Bayes'ten gelir.

**Ölçüt `true_reward`:** ödülle aynı formül ama GERÇEK gram hatasıyla; ödül tanımı farklı kollar böyle adil karşılaştırılır.
Güven aralıkları kullanıcı başına eşleşik farkların %95 normal aralığıdır.

**Parametreler.** 200 kullanıcı x 50 öğün, α = 0,3, seed 0:

    python -m kalori.sim.policy_run --users 200 --meals 50 --anchoring 0.3 --seed 0 --out ml/runs/bandit_policies.csv
    python -m kalori.sim.run_bandit_ablation --users 200 --meals 50      # ≈ 20 dk, ml/runs/bandit_ablation.csv
    python -m kalori.report.figures                                      # docs/rapor/fig/07-bandit-karsilastirma.png

## Sonuçlar

![Politika karşılaştırması](fig/07-bandit-karsilastirma.png)

Dört politika, öğün aralığına göre (`true_reward`, yüksek iyi; 200 kullanıcı):

| Politika | öğün 1-10 | 11-30 | 31-50 | dokunuş/öğün (31-50) | saniye (31-50) | gerçek gram hatası (31-50) |
|---|---|---|---|---|---|---|
| hep top-k | −0,682 | −0,638 | −0,627 | 3,91 | 10,6 | 0,111 |
| kural | −0,657 | −0,611 | −0,603 | 3,60 | 9,7 | 0,111 |
| hiç sorma | −0,639 | −0,590 | −0,581 | 3,32 | 8,8 | 0,112 |
| bandit | −0,657 | −0,594 | −0,581 | 3,33 | 8,5 | 0,115 |

Bandit'e göre eşleşik fark (31-50. öğünler): kural −0,0218 [−0,0258; −0,0178]; hep top-k −0,0460 [−0,0501; −0,0419];
**hiç sorma +0,0003 [−0,0032; +0,0038]**. İlk 10 öğünde (ısınma) bandit kuralla aynıdır ve hiç sormama +0,0185
[+0,0153; +0,0217] öndedir; 11-30'da +0,0035 [+0,0007; +0,0063].

**Bulgu 1 — bandit kuralı geçiyor ama hiç sormayı geçmiyor.** Bu ortamda yanlış sınıfı kullanıcının hep düzeltmesi sınıf
sormanın faydasını yok ediyor: sormak yalnız zaman maliyeti. Bandit zamanla `auto_accept_top1`'e ve hızlı gramaj
eylemlerine (`quick_log`, `slider_narrow`) kayıyor (ısınma sonrası eylem payları, `policy_run` konsol çıktısı: otomatik kabul %18, `quick_log` %23,
`slider_narrow` %21, `slider_wide` %16, `ask_plate` %15, `show_topk` %6) ve hiç sormaya yaklaşıyor.

**Bulgu 2 — ödül ile gerçek hata ayrışıyor.** Gözlenen ödül hesabına göre bandit hiç sormayı da geçer (eşleşik fark +0,0127
[+0,0082; +0,0172], öğün 31-50); gerçek hatayla ölçülünce fark +0,0003 ve anlamsız. Sebep: tahmini olduğu gibi kabul
eden etkileşim (`quick_log`, dokunulmayan slider) ödülde "hatasız" görünür; bandit hız kazanıp gerçek doğruluktan biraz
ödün verir (gerçek hata 0,115, kural 0,111).

**Bulgu 3 — sınıf düzeltmesi eylemden bağımsız.** `sınıf düzeltildi` ödül terimi `show_topk`'ta da 1 sayılır ve sessiz sınıf
hatası ödülde görünmez: sormanın faydası bu ortamda yalnız zaman tasarrufu ölçülür.

## Ablation

Öğün 31-50, bandit'e göre `true_reward` farkı (+ = kol daha iyi; GA 0'ı içeriyorsa fark yok):

| Kol | Fark [%95 GA] | Yorum |
|---|---|---|
| ödül: kabul edilen tahmini modelin beklenen hatasıyla cezalandır (G-008) | −0,0043 [−0,0064; −0,0021] | daha kötü; uygulanmadı |
| Thompson ölçeği v = 0,25 | +0,0051 [+0,0017; +0,0084] | küçük iyileşme; v = 1,0: −0,0045 [−0,0068; −0,0022] |
| ısınma 0 / 20 öğün | +0,0011 / +0,0020 (ikisi de anlamsız) | 31-50'de önemsiz; ısınma 0 ilk 10 öğünde +0,0096 [+0,0049; +0,0143] kazandırır, ısınma 20 öğün 11-30'da −0,0076 [−0,0108; −0,0044] kaybettirir |
| bağlamdan çıkarılan özellik: top-1 olasılığı | +0,0024 [−0,0001; +0,0048] | hiçbir özellik anlamlı katkı vermiyor |
| margin12 / tabak bulundu / `log_std` / `past_corrections` | +0,0016 / +0,0021 / +0,0001 / +0,0002 (hepsi anlamsız) | bandit bağlamı kullanmıyor |

G-008 kolunda `reward` ve `regret` sütunları o kolun kendi ödülüyle hesaplanır, diğer kollarla karşılaştırılamaz;
karşılaştırma yalnız `true_reward` iledir. Özellik ablation'ı bandit'in bağlama bakmadan eylem seçmeyi öğrendiğini gösterir:
bu ortamda "hep otomatik kabul" baskın strateji olduğu için bağlam ayrımı gereksiz.

**Kural eşikleri.** `log_std` eşikleri (0,10 ve 0,35) M3 aralıkları daralmadan önce seçilmişti; kontrol için kural
politikasında posterior `log_std` dağılımı ölçüldü: medyan öğün 1-10'da 0,42, 11-30'da 0,34, 31-50'de 0,32 (%10'luk dilim
bile 0,31). Aralık, sınıfın tabak-içi artık varyansının altına inmiyor (etiketle azalmaz). Sonuç: `quick_log` eşiği 0,10 (ve
0,30'a kadar her değer) kuralla hiç tetiklenmez; 0,33'te tetiklenir ama kural politikası ≈ 0,003 kötüleşir. `wide_log_std` =
0,35 öğün 1-10'un %95'inde, 31-50'nin %14'ünde geniş slider seçtirir; 0,6'ya çıkarmak +0,001 değiştirir. Eşikleri
değiştirmeyi önermiyorum (fark küçük); ama `quick_log` kural yolunda ölü koddur.

## M3 ile ilişki: "Bayes kazancı" neye karşı yazılmalı

Bu ortamda tahminin kalitesi `log_std`'i ve gramaj hatasını belirler (ayrıntı rapor 06). Kişisel modelin kazancı
**kullanıcının önceki etiketlerinin medyanı** tabanına karşı yazılmalıdır: sınıf medyanına karşı kazanç (10+ etiketle
+0,15) gerçektir ama onu etiket medyanı da verir; Bayes tek başına bu tabanı geçmez (10+ etiketle alışkanlıklı grupta
−0,0085 [−0,0144; −0,0025]). Tabanı geçen, Bayes + k-NN birleşimidir (10+ etiketle log-MAE 0,173; taban 0,186;
fark +0,0109 [+0,0035; +0,0184], kontrol grubunda +0,0120 [+0,0063; +0,0177]). Bayes'in avantajı 0 etikette ve aralık
kalibrasyonundadır (%90 aralık %94-98 kapsar).

## Sınırlar

- Maliyetler (süre, dokunuş) ve etiketleme davranışı gerçek kullanıcıyla kalibre değil; gerçek kullanıcıda sormanın değeri farklı
  olabilir (özellikle sınıf hatasını fark etmeme).
- Yanlış sınıfın hep düzeltilmesi iyimserdir ve sormayı olduğundan değersiz gösterir.
- Ödül gözlenen hatayla verilir (Bulgu 2); G-008'in düzeltmesi işe yaramadı, bu yanlılık açık kalan bir sınırdır.
- Tek ortam ve tek anchoring (α = 0,3); sonuçlar 10 sınıflı havuza aittir. Dart'ta `bootstrap.dart` hâlâ kural politikasını
  kullanıyor (LinTS'e geçiş A'nın kararıdır); bu rapordaki karşılaştırma bandit'in kuraldan ≈ 0,02 iyi, hiç sormakla eşit
  olduğunu söyler.
