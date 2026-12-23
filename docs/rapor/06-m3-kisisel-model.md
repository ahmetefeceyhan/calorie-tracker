# M3 — Kişisel porsiyon modeli

_Sahibi: Rol C_

Amaç: aynı yemeğin porsiyonu kişiden kişiye değişir; model kullanıcının geçmiş etiketlerinden "bu kişi bu yemeği
genelde kaç gram yer" bilgisini öğrenip tahmini ve %90 aralığı buna göre kaydırır. Kod: `ml/src/kalori/m3_personal/`
(Python) ve `app/lib/m3_personal/` (Dart); iki taraf aynı sayıları üretir (`m3_model_golden.json`, 1e-9).

## Model

Log-gram uzayında doğrusal-Gauss model:

    log ĝ = μ_c + βᵀx + δ_u + δ_{u,c}

μ_c sınıfın genel öncülü, δ_u kullanıcının tüm yemeklerdeki genel sapması, δ_{u,c} o sınıfa özel sapması. Öncül
varyansları δ_u için 0,09, δ_{u,c} için max(0,04, σ²_c − 0,18). Her etiket kapalı formda (Bayes lineer regresyon)
δ'ları günceller; tahmin aralığı `sqrt(artık varyans + δ belirsizliği)` ile verilir. Soğuk başlangıçta toplam
varyans sınıfın popülasyon varyansıdır (kullanıcı payı iki kez sayılmaz). Etiket gürültüsü türe göre:
`slider_moved` 0,04, `weighed` (tartıldı) 0,005, `slider_untouched` (dokunulmadı, gösterilen tahminin yankısı) 0,16.
Güncelleme gürültüsüne eklenen sınıf payı etiket sayısıyla `1/(1+n/3)` küçülür; bu pay tabak-içi artık varyanstır
(`update_noise="resid"`; eski "sınıfın tüm varyansı" seçeneği karşılaştırma için duruyor).

**k-NN belleği.** Kullanıcının aynı sınıftaki geçmiş öğünleri ham görüntü embedding'i (kosinüs) ve log alan oranıyla
eşleşir (k = 3, alan ağırlığı 2; alan düzeltmesi ±0,7 log ile sınırlı, çünkü sahte tabak tespiti alan oranını −11'e
indirebiliyor ve sınırsız düzeltme tek komşuyla 48 kg tahmin üretmişti). Posterior ortalaması Bayes ile k-NN'in
ters-varyans birleşimidir; aralık Bayes'ten gelir. Bir sınıfta bellekte en az 3 kayıt yoksa k-NN devreye girmez.
Belleğe yalnız `slider_moved` ve `weighed` girer; sınıf başına 20 kayıt tutulur ve embedding 5 ondalığa yuvarlanır
(durum JSON'u ≲1 MB, en kötü ≈3 MB).

**Özellik vektörü x** (14 boyut): tabak bulundu mu, log(yemek alanı / tabak alanı) − referans, kase mi, embedding'in
8 PCA bileşeni, derinlik/hacim özellikleri (hacim var mı, log hacim, derinlik alanı). Kayıtlı öncülde β = 0 (aşağıda).

## Genel öncül (veri ve lisans)

25 sınıfın 11'i yakın yemek eşlemesiyle Food Portion Benchmark (FPB) ve Nutrition5k metadata'sından türetildi
(yalnız yakın yemekler eşlendi; emin olunmayan eşleme genel öncülden daha zararlı). Eşleşmeyen 14 sınıfta μ tipik
porsiyondur (`ml/configs/portions.yaml`, çoğu varsayım) ve varyans geniş tutuldu (σ² ≈ 0,6). Öncül ve PCA, FPB
tabaklarının %30'u görülmeden fit edildi; simülasyon yalnız o tabakları kullanır.

| Kaynak | Lisans | Kullanım |
|---|---|---|
| Food Portion Benchmark (ISSAI) | CC BY-NC 4.0 | öncül, PCA, hacim özellikleri |
| Nutrition5k (Google) | CC BY 4.0 | yalnız metadata (simit); görüntü kullanılmadı |
| TurkishFoods-25 | Apache-2.0 | PCA ve tipik fotoğraflar |
| Depth-Anything-V2-Metric-Indoor-Small-hf | model kartında lisans alanı yok; yukarı akış "Small = Apache-2.0" diyor, Hypersim eğitim verisi lisansı doğrulanmadı | M3'te yalnız FPB'den hacim özelliği üretmek için; aynı modelin dyn8 türevi M2 için release'ten dağıtılıyor |

FPB lisansı ticari kullanıma kapalıdır: ders projesi akademik olduğu için kullanıldı; asset'lerde (`m3_priors.json`,
`m3_pca.json`) bu not var. Ticari dağıtım olursa öncül FPB'siz yeniden üretilmelidir. Dağıtılan derinlik modelinin
lisansı hâlâ kesinleştirilmelidir ([lisans envanteri](../LISANSLAR.md)).

## Geometrinin katkısı: β = 0

Porsiyon bazlı 5 kat çapraz doğrulama (log-gram RMSE): yalnız sınıf 0,634; + geometri 0,633; + hacim 0,632;
geometri + hacim 0,631; tüm özellikler (PCA dahil) 0,609. Hacim ve derinlik terimlerinin katsayıları ≈ 0
(log hacim −0,003, derinlik alanı 0,08); sınıf içi Spearman (≥ 8 satırlı 6 sınıf, medyan) log hacim 0,41, derinlik
alanı 0,44, alan oranı 0,43. Fark gürültü içinde, o yüzden **β = 0 bırakıldı**. PCA bileşeni FPB içinde RMSE'yi
0,634 → 0,612'ye indiriyor ama farklı tarzdaki fotoğraflarda tipik gramı %31-51'e düşürebildiği için kapalı.
Sonuç: şu an tahmin sınıf öncülü ve kullanıcının etiketlerinden gelir; geometri özellikleri x'te hazır bekler.
M2'nin tabak bulma ve çap doğruluğu (bkz. 05) iyileşirse ya da tartılı telefon fotoğrafları gelirse
`python -m kalori.m3_personal.prior_fit --features geometry` ile yeniden fit edilir. Önemli sınır: FPB'de aynı kap
farklı doluluklarda çekilmiş, çap tek başına doluluğu ayırt edemez; hacim özelliği bu yüzden eklendi ama bu
örneklemde alandan iyi çıkmadı.

## Anchoring: etiket güvenilirliği ve üç önlem

Kullanıcı slider'da gösterilen tahmine yaklaşır; model o etiketle öğrenirse kendi tahminini öğrenir. Önlemler:
(1) slider'ı model tahmini yerine sınıf öncülünden başlatmak, (2) dokunulmayan etiketi `slider_untouched` diye
işaretleyip zayıf saymak ve k-NN'e koymamak, (3) tartılan gramı `weighed` diye en güçlü etiket saymak.
Simülatörde (150 kullanıcı x 50 öğün, α = gösterilene yaklaşma payı, 10+ etiketle tahminin gerçek grama log-MAE'si):
anchoring şiddeti her önlemden daha etkili (önlemsiz 0,164 → 0,180 → 0,255; α = 0 / 0,3 / 0,8). Önlem 2 hatayı
azaltır (3+ etiketle α ≥ 0,15'te anlamlı; 10+ etiketle ≈ 0,002-0,003, güven aralığı 0'ı içerir); önlem 3'ün etkisi çok
küçük (tartma %5); **önlem 1 zarar verir**: kapatınca hata azalır (α = 0,3'te 0,0066, α = 0,6'da 0,0117; %95 GA 0'ı
dışlar), çünkü gösterilen sınıf öncülü kullanıcının alışkanlığından uzaktır ve etiketi popülasyona çeker. Bu yüzden
uygulama `slider_start`'ı hep `posterior` tutuyor. Sınırlar: yalnız tahmin doğruluğu ölçüldü (önlem 1'in
etiket-model bağımsızlığı amacı görünmez); kullanıcının sınıf öncülüne tahmin kadar yaklaşacağı bir varsayımdır;
6 α x 3 önlem için çoklu karşılaştırma düzeltmesi yok. Komut: `python -m kalori.sim.run_anchoring --users 150 --meals 50`.

## Değerlendirme: öğrenme eğrisi

**Simülatör** (`ml/src/kalori/sim/`): her sanal kullanıcı 5 favori sınıf, genel porsiyon sapması δ_u ~ N(0, 0,30²),
sınıfa özel sapma δ_{u,c} ~ N(0, 0,20²), anchoring α, slider gürültüsü 0,10, tartma olasılığı %5 ve slider'a dokunmama
olasılığı %20 ile etiketler. Öğünler gerçek tartılı FPB porsiyonlarından çekilir (öncülün görmediği 303 satır, 10 sınıf).
Aynı görüntü yalnız sınıfın görüntüleri tükenince tekrar eder; yine de 50 öğünde görüntülerin ≈ %15'i tekrarlar ve bu
tekrarlar k-NN sorgusundan dışlanır. **Kontrol grubunda** porsiyon alışkanlığı yoktur (`habit_scale = 0`): orada kazanç
kişiselleştirmeden değil, havuz ile öncül arasındaki farktan gelir; gerçek kişiselleştirme kazancı iki grup arasındaki
farktır. Sonuçlar "10 sınıf" havuzuna aittir.

**Yöntemler.** `class_median` (sınıfın genel öncül medyanı; öğrenmez), `running_median` ve `running_median_clean`
(kullanıcının önceki etiketlerinin medyanı; ikincisi yalnız gerçek, dokunulmamış olmayan etiketlerle), `personal`
(Bayes), `personal_class` (Bayes, eski güncelleme gürültüsüyle), `personal_knn` (Bayes + k-NN, gönderilen model) ve
`personal_knn_all` (k-NN eşiksiz). Ölçüt log-MAE = ortalama |log(tahmin / gerçek)|; kovalar sınıf başına önceki etiket
sayısı. Güven aralıkları kullanıcı başına eşleşik farkların %95 normal aralığıdır.

**Parametreler.** 200 kullanıcı x 50 öğün, α = 0,3, seed 0 (her yöntem aynı kullanıcılar ve etiket rastgeleliğiyle):

    python -m kalori.sim.run_learning_curve --users 200 --meals 50 --anchoring 0.3 --seed 0
    python -m kalori.report.figures        # docs/rapor/fig/06-ogrenme-egrisi.png ("report" extra'sı: matplotlib)

![Öğrenme eğrisi](fig/06-ogrenme-egrisi.png)

Alışkanlıklı grup, log-MAE (aralık: sınıfta önceki etiket sayısı):

| Yöntem | 0 | 1-2 | 3-4 | 5-9 | 10+ |
|---|---|---|---|---|---|
| sınıf medyanı | 0,332 | 0,337 | 0,329 | 0,332 | 0,341 |
| etiket medyanı (yalnız gerçek etiket) | 0,332 | 0,246 | 0,201 | 0,184 | 0,186 |
| Bayes (`personal`) | 0,316 | 0,255 | 0,213 | 0,194 | 0,195 |
| Bayes + k-NN (`personal_knn`) | 0,316 | 0,255 | 0,204 | 0,176 | 0,173 |

Kontrol grubu (alışkanlık yok):

| Yöntem | 0 | 1-2 | 3-4 | 5-9 | 10+ |
|---|---|---|---|---|---|
| sınıf medyanı | 0,235 | 0,240 | 0,238 | 0,233 | 0,231 |
| etiket medyanı (yalnız gerçek etiket) | 0,235 | 0,234 | 0,211 | 0,200 | 0,190 |
| Bayes (`personal`) | 0,243 | 0,229 | 0,208 | 0,197 | 0,190 |
| Bayes + k-NN (`personal_knn`) | 0,243 | 0,229 | 0,205 | 0,186 | 0,175 |

**Bulgular.**
1. **Bayes tek başına, kullanıcının etiket medyanı gibi saf bir tabanı geçmiyor.** 10+ etiketle `personal`
   ile `running_median_clean` arasındaki eşleşik fark: alışkanlıklı −0,0085 [−0,0144; −0,0025] (Bayes daha kötü),
   kontrol −0,0021 [−0,0071; +0,0029] (fark yok). Sınıf medyanına karşı kazanç (alışkanlıklı +0,152 [0,126; 0,178])
   gerçek ama bu kazancın neredeyse tamamını etiketlerin medyanını almak da veriyor; "Bayes kazancı" iddiası bu tabana
   karşı yazılmalıdır, sınıf medyanına karşı değil. Bayes'in tabana karşı avantajı 0 etikette (başka sınıflardan öğrenilen
   kullanıcı sapması: 0,316 vs 0,332 alışkanlıklı grupta) ve aralık kalibrasyonunda: tabanın kendi aralığı yok, Bayes'in
   %90 aralığı %94-98 kapsar (muhafazakâr; hedef 0,90).
2. **Bayes + k-NN tabanı geçiyor (ana sonuç).** 10+ etiketle `personal_knn` − `running_median_clean`: alışkanlıklı
   +0,0109 [+0,0035; +0,0184], kontrol +0,0120 [+0,0063; +0,0177] (3+ etiketle alışkanlıklı +0,0055
   [+0,0022; +0,0088], kontrol +0,0116 [+0,0088; +0,0144]). Sınıf medyanına kazanç 10+ etiketle: alışkanlıklı +0,171 [0,146; 0,197], kontrol
   +0,054 [0,041; 0,066]. Yani k-NN (aynı yemeğin geçmiş fotoğraflarının embedding ve alan benzerliği) yalnız gram
   alışkanlığını değil porsiyonun görsel ipuçlarını da kullandığı için medyandan iyidir.
3. **Güncelleme gürültüsü (G-007).** Tabak-içi artık varyansı kullanmak eski seçeneğe göre log-MAE'yi 3+ etiketle
   alışkanlıklı +0,0109 [0,0092; 0,0126], kontrol +0,0024 [0,0014; 0,0035] iyileştirir; varsayılan oldu.
4. **k-NN eşiği (G-011).** Eşiksiz k-NN kontrol grubunda 1-2 etiketle zarar veriyordu (log-MAE 0,240 vs Bayes 0,229); ≥ 3 kayıt
   şartı bunu giderir (+0,0130 [0,0068; 0,0192]) ve 10+ etiketi bozmaz (+0,0006 [−0,0001; +0,0013]). Bedeli
   alışkanlıklı grupta 1-2 etiketle ödenir: 0,245 → 0,255 (−0,0077 [−0,0141; −0,0014]).

## Sınırlar

- Kullanıcılar sanaldır; alışkanlık büyüklüğü, anchoring ve tartma oranları varsayımdır. Havuz yalnız 10 sınıf, 303 satır;
  aynı gram değerleri tekrar eder (sınıf başına 3-6 tartılmış porsiyon), bu da medyan tabanına hafif yarar sağlayabilir.
- Kontrol grubunda 0 etikette Bayes sınıf medyanından biraz kötü (−0,008): başka sınıflardan öğrenilen kullanıcı sapması,
  sapması olmayan kullanıcıda gürültü katar.
- Her yöntem kendi tahminine çapalanan etiketlerle öğrenir; yöntemler birbirine bağımsız etiket üretmiyor.
- k-NN'in k, ağırlık ve birleşim sabitleri ayarlanmadı (küçük taramada fark görülmedi); Bayes bileşeni aynı görüntü
  tekrarını dışlamaz (doğrusal modelde etkisi küçük).
- β = 0: şu an tahminde geometri, hacim ya da PCA yok; gerçek telefon fotoğraflarıyla doğrulanmadı.
